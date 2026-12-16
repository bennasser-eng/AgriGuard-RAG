"""
Orchestrator facade wrapping the LangGraph StateGraph workflow.
Exposes answer() and close() with the same contract for the FastAPI routes.
"""

import os
from typing import Any, Dict, List, Optional

from groq import Groq

from src.orchestrator.graph import build_orchestrator_graph
from src.orchestrator.nodes.synthesis_node import SYSTEM_PROMPT, format_context
from src.agent.reasoning_agent import ReasoningAgent
from src.retrieval.hybrid_search import HybridRetriever
from src.router.router import IntentRouter


class Orchestrator:
    def __init__(self, cache=None, retriever=None, router=None, model_simple: str = "openai/gpt-oss-20b", model_reasoning: str = "openai/gpt-oss-120b"):
        
        self.retriever = retriever or HybridRetriever()
        self.router = router or IntentRouter()
        self.model_simple = model_simple
        self.model_reasoning = model_reasoning

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            try:
                import streamlit as st

                api_key = st.secrets.get("GROQ_API_KEY")
            except Exception:
                pass

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY introuvable. Définissez-la dans les variables "
                "d'environnement ou les secrets Streamlit."
            )

        self.client = Groq(api_key=api_key)
        self.reasoning_agent = ReasoningAgent(
            retriever=self.retriever,
            model_name=self.model_reasoning,
        )
        self.graph = build_orchestrator_graph(
            router=self.router,
            retriever=self.retriever,
            reasoning_agent=self.reasoning_agent,
            groq_client=self.client,
            model_simple=self.model_simple,
        )


    def _format_context(self, docs: List[Dict[str, Any]]) -> str:
        """Formate le contexte documentaire avec des identifiants explicites."""
        return format_context(docs)


    def answer(self, query: str, top_k: int = 3, culture: Optional[str] = None, numero_amm=None, type_usage=None,) -> Dict[str, Any]:
        """Execute the LangGraph workflow and format the response payload."""
        result = self.graph.invoke(
            {
                "query": query,
                "top_k": top_k,
                "culture": culture,
                "numero_amm": numero_amm,
                "type_usage": type_usage,
            }
        )

        
        return {
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "query_complexity": result.get("complexity", "SIMPLE"),
            "thought": result.get("thought") or "",
            "sub_queries": result.get("sub_queries", []),
            }
       


    def close(self):
        """Ferme les connexions actives sans lever d'exception si non implémenté."""
        if hasattr(self, "retriever") and self.retriever and hasattr(self.retriever, "close"):
            self.retriever.close()
        if hasattr(self, "reasoning_agent") and self.reasoning_agent and hasattr(self.reasoning_agent, "close"):
            self.reasoning_agent.close()
