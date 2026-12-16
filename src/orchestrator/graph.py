"""LangGraph StateGraph wiring the AgriGuard orchestration pipeline."""

from langgraph.graph import END, START, StateGraph

from src.orchestrator.nodes import make_hors_context_node, make_router_node, make_guardrail_node
from src.orchestrator.nodes.rag.subgraph_node import build_rag_subgraph
from src.orchestrator.nodes.reasoning.subgraph_node import build_reasoning_subgraph
from src.orchestrator.state import AgentState


def _route_by_complexity(state: AgentState) -> str:
    """Conditional edge selecting the branch from router complexity."""
    return state.get("complexity", "SIMPLE")


def build_orchestrator_graph(*, router, retriever, groq_client, model_reasoning: str = "openai/gpt-oss-120b", model_rag: str = "openai/gpt-oss-20b"):
    """Build and compile the LangGraph StateGraph for query orchestration."""
    workflow = StateGraph(AgentState)

    workflow.add_node("router", make_router_node(router))
    workflow.add_node("hors_context", make_hors_context_node(groq_client))
    #workflow.add_node("retrieval", make_retrieval_node(retriever))
    #workflow.add_node("reasoning", make_reasoning_node(reasoning_agent))
    workflow.add_node("guardrail", make_guardrail_node())
    workflow.add_node("rag", build_rag_subgraph(groq_client=groq_client, retriever=retriever, model_rag=model_rag))
    workflow.add_node("reasoning", build_reasoning_subgraph(groq_client=groq_client, retriever=retriever, model_reasoning=model_reasoning))
    workflow.add_edge(START, "router")
    workflow.add_conditional_edges(
        "router",
        _route_by_complexity,
        {
            "HORS_CONTEXT": "hors_context",
            "COMPLEX": "reasoning",
            "SIMPLE": "rag",
        },
    )
    # Hors Context Case
    workflow.add_edge("hors_context", END)
    # Reasoning Case
    workflow.add_edge("reasoning", "guardrail")
    # Simple Case
    workflow.add_edge("rag", "guardrail")

    # Final guardrail
    workflow.add_edge("guardrail", END)

    return workflow.compile()
