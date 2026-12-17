from src.tools.calculator import CalculatorTool
from src.tools.weather import WeatherTool

# tool -> nœuds autorisés à l'appeler

TOOLS = {
    "calculator": (CalculatorTool(), {"rag_synthesis", "reasoning_synthesis", "hors_context"}),
    "weather": (WeatherTool(), {"reasoning_synthesis", "hors_context"}),
}

def run_tools(query: str, node: str) -> list[str]:
    results = []
    for tool, allowed_nodes in TOOLS.values():
        if node in allowed_nodes and tool.matches(query):
            try:
                results.append(tool.run(query))
            except Exception:
                pass  # un tool qui échoue ne casse jamais la réponse
    return results