"""
Reasoning subgraph: decomposition --> RAG per sub-question --> synthesis.
"""

from langgraph.graph import END, START, StateGraph
from src.orchestrator.state import AgentState
from src.orchestrator.nodes.reasoning.decomposition_node import make_decomposition_node
from src.orchestrator.nodes.reasoning.rag_node import make_rag_node
from src.orchestrator.nodes.reasoning.synthesis_node import make_reasoning_synthesis_node


def build_reasoning_subgraph(*, groq_client, retriever, model_reasoning: str = "openai/gpt-oss-120b"):
    workflow = StateGraph(AgentState)
    workflow.add_node("decomposition", make_decomposition_node(groq_client, model_reasoning))
    workflow.add_node("rag", make_rag_node(retriever))
    workflow.add_node("synthesis", make_reasoning_synthesis_node(groq_client, model_reasoning))
    
    workflow.add_edge(START, "decomposition")
    workflow.add_edge("decomposition", "rag")
    workflow.add_edge("rag", "synthesis")
    workflow.add_edge("synthesis", END)
    
    return workflow.compile()