"""Retrieval node querying HybridRetriever for SIMPLE queries."""

from src.orchestrator.state import AgentState


def make_retrieval_node(retriever):
    """Build the LangGraph node that fetches E-Phy documents from Qdrant."""

    def retrieval_node(state: AgentState) -> dict:
        try:
            retrieved_docs = retriever.search(
                query=state["query"],
                top_k=state.get("top_k", 3),
                culture=state.get("culture"),
                numero_amm=state.get("numero_amm"),
                type_usage=state.get("type_usage"),
            )
        except Exception as exc:
            print(f"[RAGAgent Warning] Échec recherche retriever : {exc}")
            retrieved_docs = []

        return {"sources": retrieved_docs}

    return retrieval_node
