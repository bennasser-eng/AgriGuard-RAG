"""
Sources --> Synthesis
"""
from src.orchestrator.state import AgentState
from src.orchestrator.nodes.rag.synthesis_node import format_context
from src.tools.registry import run_tools

SYNTHESIS_PROMPT = """Tu es un assistant expert de la réglementation phytosanitaire française (données E-Phy).
Ton rôle est de répondre à une question complexe en analysant et combinant l'ensemble des documents fournis en contexte.


Règles de conduite :
1. Si l'information exacte pour répondre à la question globale ou à une des parties n'est pas présente dans les documents fournis, réponds explicitement ce qui manque.
2. Ne suppose jamais de valeurs et n'invente aucun délai, dosage ou numéro d'AMM.
3. Cite systématiquement le nom des produits et leurs numéros d'AMM.
4. Chaque affirmation chiffrée (dose, délai avant récolte, numéro d'AMM) se termine par la citation de sa source, au format [SOURCE X], où X est le numéro du document dans le contexte fourni.
5. N'utilise que les numéros de source présents dans le contexte. N'invente jamais un numéro de source.
6. Explique clairement ton raisonnement étape par étape dans la réponse finale.

Format de réponse obligatoire, en Markdown :
1. Commence par 2 à 3 phrases qui expliquent ce que tu as trouvé, en langage simple.
2. Utilise des titres ## pour chaque partie : ## Ce que j'ai trouvé, ## Produit A, ## Produit B, ## Comparaison, ## Conclusion.
3. Explique chaque point en phrases complètes, pas seulement en tableau.
4. Le tableau ne sert qu'en résumé, à la fin de la comparaison, pas comme seule réponse.
5. Termine par une conclusion en 2 phrases, et dis ce qui manque si une information n'est pas dans les sources.
"""

def make_reasoning_synthesis_node(groq_client, model_reasoning: str):
    def synthesis_node(state: AgentState) -> AgentState:
        query = state.get("query") or ""
        sources = state.get("sources") or []

        if not sources:
            return {"answer": "Je ne dispose pas de cette information dans les fiches E-Phy consultées."}
        
        user_prompt = f"Question : {query}\n\nDocuments :\n{format_context(sources)}"
        
        tool_results = run_tools(query, "reasoning_synthesis")
        if tool_results:
            user_prompt += "\n\nRésultats d'outils (à utiliser tels quels) :\n" + "\n".join(tool_results)


        try:
            response = groq_client.chat.completions.create(
                model=model_reasoning, 
                messages=[
                    {"role": "system", "content": SYNTHESIS_PROMPT}, 
                    {"role": "user", "content": f"Question : {query}\n\nDocuments :\n{format_context(sources)}"}
                ], temperature=0.0
            )
            return {"answer": response.choices[0].message.content or ""}
        
        except Exception as e:
            print(f"[ReasoningAgent Warning] Échec de synthèse : {e}")
            return {"answer": ""}
            
    return synthesis_node