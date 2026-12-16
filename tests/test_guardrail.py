"""
Tests unitaires pytest pour le nœud guardrail.
Exécution : pytest tests/test_guardrail.py -v
"""

import pytest

from src.orchestrator.nodes.guardrail_node import BLOCKED_ANSWER, make_guardrail_node


@pytest.fixture
def guardrail_deps():
    return {
        "guardrail": make_guardrail_node(),
        "sources": [
            {"nom_produit": "SARACEN DELTA", "numero_amm": "2190312", "culture": "ORGE", "type_usage": "Désherbage", "content": "Dose max 0.1 L/ha"},
            {"nom_produit": "SARACEN", "numero_amm": "2140002", "culture": "BLÉ", "type_usage": "Désherbage", "content": "Dose max 0.1 L/ha"},
        ],
    }


def test_guardrail_blocks_empty_answer(guardrail_deps):
    res = guardrail_deps["guardrail"]({"answer": "", "sources": guardrail_deps["sources"]})

    assert res == {"answer": BLOCKED_ANSWER}


def test_guardrail_blocks_answer_without_sources(guardrail_deps):
    res = guardrail_deps["guardrail"]({"answer": "Applique le produit au printemps.", "sources": []})

    assert res == {"answer": BLOCKED_ANSWER}


def test_guardrail_blocks_dose_without_citation(guardrail_deps):
    res = guardrail_deps["guardrail"]({"answer": "Dose 9,9 L/ha.", "sources": guardrail_deps["sources"]})

    assert res == {"answer": BLOCKED_ANSWER}


def test_guardrail_blocks_citation_out_of_range(guardrail_deps):
    res = guardrail_deps["guardrail"]({"answer": "Dose 0,1 L/ha [SOURCE 9].", "sources": guardrail_deps["sources"]})

    assert res == {"answer": BLOCKED_ANSWER}


def test_guardrail_blocks_invented_amm(guardrail_deps):
    res = guardrail_deps["guardrail"]({"answer": "Produit AMM 9999999 [SOURCE 1].", "sources": guardrail_deps["sources"]})

    assert res == {"answer": BLOCKED_ANSWER}


def test_guardrail_passes_valid_answer(guardrail_deps):
    answer = "SARACEN DELTA, AMM 2190312, dose 0,1 L/ha [SOURCE 1]."

    res = guardrail_deps["guardrail"]({"answer": answer, "sources": guardrail_deps["sources"]})

    assert res == {"answer": answer}


@pytest.mark.xfail(reason="dose inventée avec citation valide : guardrail suivant")
def test_guardrail_blocks_invented_dose_with_valid_citation(guardrail_deps):
    res = guardrail_deps["guardrail"]({"answer": "Dose 9,9 L/ha [SOURCE 1].", "sources": guardrail_deps["sources"]})

    assert res == {"answer": BLOCKED_ANSWER}