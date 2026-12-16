"""
RAG subgraph: RAG over query --> synthesis.
"""

from langgraph.graph import END, START, StateGraph
from src.orchestrator.state import AgentState
from src.orchestrator.nodes.rag.rag_node import make_rag_node
from src.orchestrator.nodes.rag.synthesis_node import make_rag_synthesis_node


def build_rag_subgraph(*, groq_client, retriever, model_rag: str = "openai/gpt-oss-20b"):
    workflow = StateGraph(AgentState)
    workflow.add_node("rag", make_rag_node(retriever))
    workflow.add_node("synthesis", make_rag_synthesis_node(groq_client, model_rag))
    
    workflow.add_edge(START, "rag")
    workflow.add_edge("rag", "synthesis")
    workflow.add_edge("synthesis", END)
    
    return workflow.compile()