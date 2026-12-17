"""Hors-context node handling greetings and out-of-scope queries without RAG."""

from src.orchestrator.state import AgentState
from src.tools.registry import run_tools

"""HORS_CONTEXT_SYSTEM_PROMPT = (
    "Tu es l'assistant AgriGuard. Réponds en 1 phrase maximum, en français, "
    "de façon polie et brève. Ne parle jamais de produits phytosanitaires, "
    "de doses ou d'AMM. Si la question sort du périmètre agricole, dis-le en 1 phrase."
)
"""
HORS_CONTEXT_SYSTEM_PROMPT = (
    "Tu es l'assistant AgriGuard. Réponds en français, de façon brève et utile, "
    "à la question posée, même hors agriculture. "
    "Si un résultat d'outil est fourni, utilise-le tel quel, sans recalculer ni inventer de chiffres. "
    "Ne parle jamais de produits phytosanitaires, de doses ou d'AMM : "
    "pour ces sujets, invite à poser la question dans le périmètre E-Phy."
)


def make_hors_context_node(client, model_name:str):
    """Build the LangGraph node for HORS_CONTEXT queries."""

    def hors_context_node(state: AgentState) -> dict:
        query = state.get("query") or ""
        user_prompt = query
        
        tool_results = run_tools(query, "hors_context")
        if tool_results:
            user_prompt += "\n\nRésultats d'outils (à utiliser tels quels) :\n" + "\n".join(tool_results)

        tool_results = run_tools(query, "hors_context")
        if tool_results:
            return {"answer": "\n".join(tool_results), "sources": [], "thought": "", "sub_queries": []}
    
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": HORS_CONTEXT_SYSTEM_PROMPT},
                    {"role": "user", "content": state["query"]},
                ],
                temperature=0.2,
                max_tokens=800,
            )
            answer_text = completion.choices[0].message.content
        except Exception:
            answer_text = "Bonjour, je suis AgriGuard, assistant phytosanitaire E-Phy. Comment puis-je vous aider ?"

        return {"answer": answer_text, "sources": []}

    return hors_context_node
