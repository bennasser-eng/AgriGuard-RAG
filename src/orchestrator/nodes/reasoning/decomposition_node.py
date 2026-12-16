"""
Questions --> Sub questions
"""
import json
from src.orchestrator.state import AgentState


DECOMPOSITION_PROMPT = """Tu es un planificateur d'extraction d'information pour la réglementation phytosanitaire (E-Phy).
Ta tâche est de décomposer une question complexe en un ensemble de 2 à 3 sous-questions simples et indépendantes qui permettront de chercher dans une base vectorielle.

Règles impératives :
1. "thought" : 1 à 2 phrases directes résumant la vérification réglementaire ciblée (produits, cultures, contraintes).
2. "sub_queries" : 2 à 3 sous-requêtes techniques précises (cherchant AMM, usages, doses, DAR ou ZNT).
3. Réponds UNIQUEMENT via un objet JSON strict respectant ce schéma exact :

{
  "thought": "Vérification des autorisations et comparaison des doses/DAR pour les spécialités mentionnées sur blé.",
  "sub_queries": [
    "usages et dose autorisée produit A sur blé",
    "usages et dose autorisée produit B sur blé"
  ]
}
"""



def make_decomposition_node(groq_client, model_reasoning: str):
    def decomposition_node(state: AgentState) -> AgentState:
        query = state.get("query") or ""
        try:
            response = groq_client.chat.completions.create(
                model=model_reasoning, 
                messages=[{"role": "system", "content": DECOMPOSITION_PROMPT}, 
                          {"role": "user", "content": f"Question complexe : {query}"}], 
                response_format={"type": "json_object"}, temperature=0.0
            )
            
            data = json.loads(response.choices[0].message.content)
            sub_queries = [q.strip() for q in data.get("sub_queries", []) if isinstance(q, str) and q.strip()][:3]

            thought = data.get("thought") or ""
            if isinstance(thought, list):
                thought = " ".join(str(t) for t in thought)
            
            if not sub_queries:
                raise ValueError("sub_queries vide")
            
            return {"sub_queries": sub_queries, "thought": thought}
        
        except Exception as e:
            print(f"[ReasoningAgent Warning] Échec de décomposition : {e}. Utilisation de la question brute.")
            return {"sub_queries": [query], "thought": "Analyse directe de la question sans décomposition."}
    
    return decomposition_node