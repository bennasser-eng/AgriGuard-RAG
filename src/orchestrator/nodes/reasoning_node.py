"""Reasoning node delegating COMPLEX queries to ReasoningAgent."""

from src.orchestrator.state import AgentState


def make_reasoning_node(reasoning_agent):
    """Build the LangGraph node that executes multi-step reasoning for COMPLEX queries."""

    def reasoning_node(state: AgentState) -> dict:
        print(
            f"[RAG-Enhanced-Agent] Passage via ReasoningAgent "
            f"({reasoning_agent.model_name})..."
        )
        result = reasoning_agent.run(
            query=state["query"],
            top_k_per_subquery=state.get("top_k", 3),
        )
        return {
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "sub_queries": result.get("sub_queries", []),
            "thought": result.get("thought", ""),
        }

    return reasoning_node
