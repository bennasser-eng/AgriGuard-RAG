"""Synthesis node generating the final grounded answer via Groq."""

from typing import Any, Dict, List

from src.orchestrator.state import AgentState
from src.tools.registry import run_tools

SYSTEM_PROMPT = """Tu es un assistant expert de la réglementation phytosanitaire française (données E-Phy).
Ton rôle est de répondre aux questions des utilisateurs en t'appuyant STRICTEMENT sur les documents fournis en contexte.

Règles génerales:
1. Si l'information exacte n'est pas présente dans les documents fournis, réponds explicitement : "Je ne dispose pas de cette information."
2. Ne suppose jamais de valeurs et n'invente aucun délai, dosage ou numéro d'AMM.
3. Cite le nom du produit et son numéro d'AMM dans ta réponse lorsque c'est pertinent.
4. Reste direct, précis et factuel.

Règles impératives de traçabilité et de rigueur :
1. Chaque affirmation, chiffre, dose ou statut d'autorisation doit obligatoirement citer sa source entre crochets à la fin de la phrase ou dans le tableau (ex. [SOURCE 1], [SOURCE 2]).
2. Pour chaque étape de raisonnement ou point de comparaison, mentionne explicitement le produit, l'AMM et la source documentaire utilisée.
4. Conclus systématiquement par une section récapitulative listant la correspondance exacte entre chaque [SOURCE X] et la fiche E-Phy associée (Nom, AMM, Culture).


Format de réponse obligatoire, en Markdown :
1. Commence par 2 à 3 phrases qui montrent le resultat, en langage simple.
2. Utilise des titres ## pour chaque partie : ## Ce que j'ai trouvé, ## Produit A, ## Produit B, ## Comparaison, ## Conclusion.
3. Explique chaque point en phrases complètes, pas seulement en tableau.
4. Termine par une conclusion en 2 phrases, et dis ce qui manque si une information n'est pas dans les sources.
"""


def format_context(docs: List[Dict[str, Any]]) -> str:
    """Formate le contexte documentaire avec des identifiants explicites."""
    if not docs:
        return "Aucun document trouvé."

    formatted_chunks = []
    for idx, doc in enumerate(docs, start=1):
        formatted_chunks.append(
            f"--- [SOURCE {idx}] ---\n"
            f"Produit : {doc.get('nom_produit', 'Inconnu')}\n"
            f"AMM : {doc.get('numero_amm', 'N/A')}\n"
            f"Culture : {doc.get('culture', 'N/A')}\n"
            f"Type d'usage : {doc.get('type_usage', 'N/A')}\n"
            f"Contenu réglementaire :\n{doc.get('content', '')}\n"
        )
    return "\n".join(formatted_chunks)


def make_rag_synthesis_node(client, model_rag: str):
    """Build the LangGraph node that generates an answer from retrieved sources."""

    def synthesis_rag_node(state: AgentState) -> dict:
        print(f"[RAGAgent] Aiguillage RAG Simple ({model_rag})...")
        query = state.get("query") or ""
        context_str = format_context(state.get("sources", []))
        user_prompt = f"CONTEXTE:\n{context_str}\n\nQUESTION:\n{query}"

        tool_results = run_tools(query, "rag_synthesis")
        if tool_results:
            user_prompt += "\n\nRésultats d'outils (à utiliser tels quels) :\n" + "\n".join(tool_results)

        try:
            chat_completion = client.chat.completions.create(
                model=model_rag,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=1024,
            )
            response_text = chat_completion.choices[0].message.content

        except Exception as exc:
            print(f"[RAGAgent Warning] Échec Groq : {exc}")
            response_text = ""


        return {"answer": response_text or "", "thought": ""}

    return synthesis_rag_node
