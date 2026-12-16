"""Hors-context node handling greetings and out-of-scope queries without RAG."""

from src.orchestrator.state import AgentState

HORS_CONTEXT_SYSTEM_PROMPT = (
    "Tu es l'assistant AgriGuard. Réponds en 1 phrase maximum, en français, "
    "de façon polie et brève. Ne parle jamais de produits phytosanitaires, "
    "de doses ou d'AMM. Si la question sort du périmètre agricole, dis-le en 1 phrase."
)


def make_hors_context_node(client, model_name: str = "gpt-oss-20b"):
    """Build the LangGraph node for HORS_CONTEXT queries."""

    def hors_context_node(state: AgentState) -> dict:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": HORS_CONTEXT_SYSTEM_PROMPT},
                    {"role": "user", "content": state["query"]},
                ],
                temperature=0.2,
                max_tokens=100,
            )
            answer_text = completion.choices[0].message.content
        except Exception:
            answer_text = "Bonjour, je suis AgriGuard, assistant phytosanitaire E-Phy. Comment puis-je vous aider ?"

        return {"answer": answer_text, "sources": []}

    return hors_context_node
