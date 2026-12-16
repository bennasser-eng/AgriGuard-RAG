"""
Sub-questions --> Sources
"""
from src.orchestrator.state import AgentState


def make_rag_node(retriever):
    def rag_node(state: AgentState) -> AgentState:
        sub_queries = state.get("sub_queries") or [state.get("query") or ""]
        top_k = state.get("top_k") or 3
        sources = []
        seen = set()
        for sub_query in sub_queries:
            try:
                docs = retriever.search(query=sub_query, top_k=top_k, culture=state.get("culture"), numero_amm=state.get("numero_amm"), type_usage=state.get("type_usage"))
            except Exception as e:
                print(f"[ReasoningAgent Warning] Échec recherche retriever : {e}")
                continue
            for doc in docs or []:
                key = (doc.get("numero_amm"), doc.get("culture"), doc.get("type_usage"))
                if key in seen:
                    continue
                seen.add(key)
                sources.append(doc)
        return {"sources": sources}
    return rag_node