"""
Tests unitaires pytest pour l'Orchestrator.
Exécution : pytest tests/test_orchestor.py -v
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.orchestrator.orchestrator import Orchestrator
from src.router.schemas import QueryComplexity, RouterDecision

orchestrator_module = sys.modules["src.orchestrator.orchestrator"]


def _make_completion(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _decision(complexity: QueryComplexity, query: str = "test") -> RouterDecision:
    return RouterDecision(
        query=query,
        complexity=complexity,
        confidence=1.0,
        decision_source="HEURISTIC",
        reasoning="mocked",
    )



@pytest.fixture
def orch_deps(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    
    fake_groq_client = MagicMock()
    fake_retriever = MagicMock()
    fake_router = MagicMock()
    
    monkeypatch.setattr(orchestrator_module, "Groq", lambda api_key: fake_groq_client)
    orch = Orchestrator(retriever=fake_retriever, router=fake_router)
    
    return {
        "orch": orch, 
        "groq": fake_groq_client, 
        "retriever": fake_retriever,    
        "router": fake_router
    }



    

def test_init_raises_without_groq_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(orchestrator_module, "Groq", MagicMock())

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        Orchestrator(retriever=MagicMock(), router=MagicMock())


def test_format_context_empty_and_populated(orch_deps):
    orch = orch_deps["orch"]

    assert orch._format_context([]) == "Aucun document trouvé."

    formatted = orch._format_context(
        [
            {
                "nom_produit": "NEMO",
                "numero_amm": "2160305",
                "culture": "BLÉ",
                "type_usage": "Fongicide",
                "content": "Dose max 1.0 L/ha",
            }
        ]
    )
    assert "--- [SOURCE 1] ---" in formatted
    assert "Produit : NEMO" in formatted
    assert "AMM : 2160305" in formatted
    assert "Culture : BLÉ" in formatted
    assert "Type d'usage : Fongicide" in formatted
    assert "Dose max 1.0 L/ha" in formatted


def test_answer_hors_context_skips_rag_and_uses_small_llm(orch_deps):
    orch_deps["router"].route.return_value = _decision(QueryComplexity.HORS_CONTEXT)
    orch_deps["groq"].chat.completions.create.return_value = _make_completion(
        "Bonjour, je peux vous aider sur les produits E-Phy."
    )

    res = orch_deps["orch"].answer("Salut, comment ca-va ?")

    assert res == {
        "answer": "Bonjour, je peux vous aider sur les produits E-Phy.",
        "sources": [],
        "query_complexity": "HORS_CONTEXT",
        "thought": "",
        "sub_queries": [],    
    }
    orch_deps["retriever"].search.assert_not_called()


def test_answer_hors_context_tool_bypasses_llm(orch_deps):
    orch_deps["router"].route.return_value = _decision(QueryComplexity.HORS_CONTEXT)
    res = orch_deps["orch"].answer("combien font 0,1 * 12 ?")
    assert res["answer"] == "Calcul : 0.1 * 12 = 1.2"
    orch_deps["groq"].chat.completions.create.assert_not_called()


    

def test_answer_hors_context_fallback_on_groq_error(orch_deps):
    orch_deps["router"].route.return_value = _decision(QueryComplexity.HORS_CONTEXT)
    orch_deps["groq"].chat.completions.create.side_effect = RuntimeError("API down")

    res = orch_deps["orch"].answer("Bonjour")

    assert res == {
        "answer": "Bonjour, je suis AgriGuard, assistant phytosanitaire E-Phy. Comment puis-je vous aider ?",
        "sources": [],
        "query_complexity": "HORS_CONTEXT",
        "thought": "",
        "sub_queries": [],    
    }


def test_answer_complex_routes_to_reasoning_subgraph(orch_deps):
    orch_deps["router"].route.return_value = _decision(QueryComplexity.COMPLEX)
    
    orch_deps["retriever"].search.return_value = [{"nom_produit": "NEMO", "numero_amm": "2160305", 
                                                   "culture": "BLÉ", "type_usage": "Fongicide", 
                                                   "content": "Dose max 1.0 L/ha"}]
    
    orch_deps["groq"].chat.completions.create.side_effect = [
        _make_completion('{"thought": "Comparaison des deux spécialités.", "sub_queries": ["dose NEMO blé", "dose CUTER blé"]}'), _make_completion("Comparaison complète, AMM 2160305 [SOURCE 1].")
    ]

    res = orch_deps["orch"].answer("Compare NEMO et CUTER sur blé", top_k=4)

    assert orch_deps["retriever"].search.call_count == 2
    assert res["query_complexity"] == "COMPLEX"
    assert res["answer"] == "Comparaison complète, AMM 2160305 [SOURCE 1]."
    assert res["sub_queries"] == ["dose NEMO blé", "dose CUTER blé"]
    assert res["thought"] == "Comparaison des deux spécialités."
    assert len(res["sources"]) == 1


    
def test_answer_simple_calls_retriever_with_filters_and_groq(orch_deps):
    docs = [
        {
            "nom_produit": "NEMO",
            "numero_amm": "2160305",
            "culture": "BLÉ",
            "type_usage": "Fongicide",
            "content": "Dose 1.0 L/ha",
        }
    ]
    orch_deps["router"].route.return_value = _decision(QueryComplexity.SIMPLE)
    orch_deps["retriever"].search.return_value = docs
    orch_deps["groq"].chat.completions.create.return_value = _make_completion(
        "La dose de NEMO est 1.0 L/ha [SOURCE 1]."
    )

    res = orch_deps["orch"].answer(
        "Quelle est la dose de NEMO ?",
        top_k=3,
        culture="blé",
        numero_amm="2160305",
        type_usage="Fongicide",
    )

    orch_deps["retriever"].search.assert_called_once_with(
        query="Quelle est la dose de NEMO ?",
        top_k=3,
        culture="blé",
        numero_amm="2160305",
        type_usage="Fongicide",
    )
    call_kwargs = orch_deps["groq"].chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "openai/gpt-oss-20b"
    assert call_kwargs["temperature"] == 0.0
    assert "NEMO" in call_kwargs["messages"][1]["content"]

    assert res == {
        "answer": "La dose de NEMO est 1.0 L/ha [SOURCE 1].",
        "sources": docs,
        "query_complexity": "SIMPLE",
        "thought": "",
        "sub_queries": [],    
    }


def test_answer_simple_handles_retriever_and_groq_errors(orch_deps):
    orch_deps["router"].route.return_value = _decision(QueryComplexity.SIMPLE)
    orch_deps["retriever"].search.side_effect = RuntimeError("Qdrant timeout")
    orch_deps["groq"].chat.completions.create.side_effect = RuntimeError("Groq timeout")

    res = orch_deps["orch"].answer("Dose NEMO ?")

    assert res["query_complexity"] == "SIMPLE"
    assert res["sources"] == []
    assert res["answer"] == "Je ne dispose pas de cette information dans les fiches E-Phy consultées."
    assert res["thought"] == ""
    assert res["sub_queries"] == []


def test_close_closes_retriever_and_reasoning_agent(orch_deps):
    orch_deps["orch"].close()

    orch_deps["retriever"].close.assert_called_once()
