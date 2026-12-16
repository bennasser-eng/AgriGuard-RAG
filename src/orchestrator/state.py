"""Shared state definition for the Orchestrator LangGraph workflow."""

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    top_k: int
    culture: Optional[str]
    numero_amm: Optional[str]
    type_usage: Optional[str]

    complexity: str
    sources: List[Dict[str, Any]]
    sub_queries: List[str]
    thought: str
    answer: str
