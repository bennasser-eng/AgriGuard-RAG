"""
Guardrail node: verify citations in the synthesized answer against retrieved sources.
"""

import re
from src.orchestrator.state import AgentState

BLOCKED_ANSWER = "Je ne dispose pas de cette information dans les fiches E-Phy consultées."

def make_guardrail_node():
    """Build the LangGraph node for Guardrail node."""
    
    def guardrail_node(state: AgentState) -> AgentState:
        answer = state.get("answer") or ""
        sources = state.get("sources") or []
        if not answer: # No answer
            return {"answer": BLOCKED_ANSWER}
        
        if not sources: # No sources
            return {"answer": BLOCKED_ANSWER}

        cited = [int(n) for n in re.findall(r"\[SOURCE\s+(\d+)\]", answer, flags=re.IGNORECASE)]

        # If there is no source
        if any(n < 1 or n > len(sources) for n in cited):
            return {"answer": BLOCKED_ANSWER}
            
        amms_in_answer = set(re.findall(r"\bAMM\s*:?\s*(\d{6,9})\b", answer, flags=re.IGNORECASE))
        amms_in_sources = {str(s.get("numero_amm")) for s in sources if s.get("numero_amm") is not None}

        # If there is a AMM in answer and no source to justify it
        if amms_in_answer and not amms_in_answer.issubset(amms_in_sources):
            return {"answer": BLOCKED_ANSWER}

        # If there is a dose and no source justify it
        has_dose = bool(re.search(r"\b\d+(?:[.,]\d+)?\s*(?:L/ha|kg/ha|g/ha|ml/ha)\b", answer, flags=re.IGNORECASE))
        if (has_dose or amms_in_answer) and not cited:
            return {"answer": BLOCKED_ANSWER}
        
        return {"answer": answer}
    
    return guardrail_node
