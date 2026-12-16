"""Router node calling IntentRouter to classify query complexity."""

from src.orchestrator.state import AgentState
from src.router.schemas import QueryComplexity


def make_router_node(router):
    """Build the LangGraph node that routes the incoming query."""

    def router_node(state: AgentState) -> dict:
        decision = router.route(query=state["query"])
        complexity_enum = getattr(decision, "complexity", None)

        if complexity_enum == QueryComplexity.HORS_CONTEXT:
            complexity = "HORS_CONTEXT"
        elif complexity_enum == QueryComplexity.COMPLEX:
            complexity = "COMPLEX"
        else:
            complexity = "SIMPLE"

        return {"complexity": complexity}

    return router_node
