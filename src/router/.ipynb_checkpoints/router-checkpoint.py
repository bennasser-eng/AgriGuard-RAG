"""
Script for routing of intents to determine if a query is SIMPLE or COMPLEX or HORS_CONTEXT.
- Simple queries are handled by direct Hybrid RAG (BM25 + Dense).
- Complex queries are handled by a Reasoning Agent (which divide query into sub-queries and execute them sequentially using RAG).
- Hors_context queries are handled by LLM without context augmentation
Routing is based on a combination of heuristic rules and an LLM classifier (Groq).
"""

import re
import os
import joblib  # kept in archive: ML router removed to fit the Render free tier (512 MB)
from groq import Groq
from typing import Optional
from .schemas import QueryComplexity, RouterDecision

from pathlib import Path
import configparser

# --- Config ----
config_path = Path(".config")
if config_path.exists():
    cfg = configparser.ConfigParser()
    cfg.read(config_path)
    if cfg.has_section("groq"):
        os.environ["GROQ_API_KEY"] = cfg.get("groq", "GROQ_API_KEY")
    

class IntentRouter:

    COMPLEX_KEYWORDS = [
        # Verbes et variantes de comparaison
        "comparer", "compare", "comparatif", "comparaison", "différence", "différent", "différentes",
        "la même", "le même", "les mêmes", "identique", "versus", "vs", "choisir entre",
        
        # Notions agronomiques complexes
        "programme", "mélange", "compatibilité", "alterner", "alternance", "sans", "alternative", "compromis", "efficacité relative"
    ]

    HORS_CONTEXT_KEYWORDS = ["finance", "meteo", "politique", "sport", "football", "basketball", "hockey", "handball", "cinema", "musique", "voyage", "tourisme", "économie", "cours du marché", "pluie", "temps"]

    # Regex couvrant les symboles (<, >) ET les formulations textuelles (inférieur à, moins de...)
    CONSTRAINT_REGEX = r'(?:<|>|<=|>=|=|inférieur à|supérieur à|moins de|plus de|strictement inférieur|strictement supérieur)\s*\d+(?:[\.,]\d+)?\s*(?:j|jours|m|mètres|l/ha|kg/ha|g/ha)?'
    

    # ML router ou LLM
    def __init__(self, model_path: Optional[str] = "models/router_model.joblib"):
         self.model_path = model_path
         self.classifier_pipeline = None
         
         # Groq client for the LLM routing fallback.
         self.groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

         if self.model_path and os.path.exists(self.model_path):
             try:
                 self.classifier_pipeline = joblib.load(self.model_path)
             except Exception as e:
                 print(f"[WARN] Not possible to load the routing model ({e}). Only heuristic mode activated.")


    
    def _check_heuristics(self, query: str) -> Optional[RouterDecision]:
        """Fast check by logical rules (< 1 ms)."""
        query_lower = query.lower()

        # Check if the query contains any hors-context keywords
        if any(kw in query_lower for kw in self.HORS_CONTEXT_KEYWORDS):
            return RouterDecision(query=query, complexity=QueryComplexity.HORS_CONTEXT,
                confidence=1.0, decision_source="HEURISTIC",
                detected_keywords=[kw for kw in self.HORS_CONTEXT_KEYWORDS if kw in query_lower],
                reasoning="Routing reason is: Query contains hors-context keywords."
            )

        # Determine if the query contains some complex keywords
        matched_keywords = [kw for kw in self.COMPLEX_KEYWORDS if kw in query_lower]

        # Determine if the query contains any inequality constraints (e.g., DAR < 30j, ZNT <= 5m, dose > 1.5 L/ha)
        matched_constraints = re.findall(self.CONSTRAINT_REGEX, query_lower)

        # If the query contains complex keywords or multiple inequality constraints -> COMPLEX
        if matched_keywords or len(matched_constraints) >= 1:
            reason = []
            if matched_keywords:
                reason.append(f"Key words found: {matched_keywords}")
            if len(matched_constraints) >= 2:
                reason.append(f"{len(matched_constraints)} numerical constraints detected: {matched_constraints}")

            return RouterDecision(query=query, complexity=QueryComplexity.COMPLEX, confidence=1.0,
                                  decision_source="HEURISTIC", detected_keywords=matched_keywords,
                                  reasoning="Routing reason is: (" + " et ".join(reason) + ")."
            )

        return None
        

    def _llm_route(self, query: str) -> RouterDecision:
        """LLM routing fallback, only for queries no heuristic matched."""
        try:
            completion = self.groq_client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "system", "content": "Classe la question en un seul mot : SIMPLE, COMPLEX ou HORS_CONTEXT. SIMPLE = dose, produit, AMM sur une culture. COMPLEX = comparaison, mélange, plusieurs contraintes. HORS_CONTEXT = hors agriculture."},
                           {"role": "user", "content": query}],
                temperature=0,
                max_tokens=10,
            )
            label = completion.choices[0].message.content.strip().upper()
        except Exception as e:
            print(f"[WARN] LLM routing failed ({e}). Fallback to SIMPLE.")
            label = "SIMPLE"

        if label not in ("SIMPLE", "COMPLEX", "HORS_CONTEXT"):
            label = "HORS_CONTEXT"
        return RouterDecision(query=query, complexity=QueryComplexity[label],
            confidence=0.8, decision_source="LLM_ROUTER", reasoning="Classé par LLM Groq.")


    
    def route(self, query):
        # Phase 1: Filter heuristically first (fast, < 1 ms)
        heuristic = self._check_heuristics(query)
        if heuristic is not None:
            return heuristic
        
        # Phase 2: LLM routing for ambiguous queries
        #return self._llm_route(query)

        if self.classifier_pipeline is not None:
            pred = int(self.classifier_pipeline.predict([query])[0])
            mapping = {0: QueryComplexity.SIMPLE,
                       1: QueryComplexity.COMPLEX,
                       2: QueryComplexity.HORS_CONTEXT}
            return RouterDecision(query=query, complexity=mapping.get(pred, QueryComplexity.SIMPLE),
                confidence=0.9, decision_source="ML_ROUTER", reasoning=f"Classé par le modèle entraîné.")
        
        return RouterDecision(query=query, complexity=QueryComplexity.SIMPLE, confidence=0.5, decision_source="FALLBACK", reasoning=f"Classé par le modèle entraîné.")
