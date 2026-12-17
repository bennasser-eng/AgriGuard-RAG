"""Tests unitaires pour le tool calculatrice et le registre de tools.
Exécution : pytest tests/test_tools_calculator.py -v
"""

import pytest

from src.tools.calculator import CalculatorTool
from src.tools.registry import run_tools


def test_calculator_computes_simple_product():
    assert CalculatorTool().run("0,1 * 12 hectares") == "Calcul : 0.1 * 12 = 1.2"


def test_calculator_handles_parentheses_and_division():
    assert CalculatorTool().run("(10 + 5) / 3") == "Calcul : (10 + 5) / 3 = 5"


def test_calculator_matches_only_real_calculations():
    tool = CalculatorTool()
    assert tool.matches("combien font 15 * 240 ?")
    assert not tool.matches("Quelle est la dose de SARACEN DELTA ?")
    assert not tool.matches("dose de 0,1 L/ha sur orge")


def test_calculator_rejects_code_injection():
    with pytest.raises(Exception):
        CalculatorTool().run("__import__('os').system('ls') * 2")


def test_registry_respects_allowed_nodes():
    assert run_tools("2 * 3", "decomposition") == []
    assert run_tools("2 * 3", "rag_synthesis") == ["Calcul : 2 * 3 = 6"]
    assert run_tools("2 * 3", "hors_context") == ["Calcul : 2 * 3 = 6"]


def test_registry_returns_empty_without_calculation():
    assert run_tools("Bonjour, comment ça va ?", "hors_context") == []