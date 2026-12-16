"""
Tests unitaires pytest pour HybridRetriever.
Exécution : pytest tests/test_retrieval.py -v
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client.http import models

import src.retrieval.hybrid_search as hybrid_module
from src.indexing.qdrant_setup import COLLECTION_NAME
from src.retrieval.hybrid_search import HybridRetriever


def _make_dense_vec(values):
    return SimpleNamespace(tolist=lambda: list(values))


def _make_sparse_vec(indices, values):
    return SimpleNamespace(
        indices=SimpleNamespace(tolist=lambda: list(indices)),
        values=SimpleNamespace(tolist=lambda: list(values)),
    )


def _make_point(point_id, score, payload):
    return SimpleNamespace(id=point_id, score=score, payload=payload)


@pytest.fixture
def mocked_deps(monkeypatch):
    fake_client = MagicMock()
    fake_client.query_points.return_value = SimpleNamespace(points=[])

    dense_calls = []
    sparse_calls = []

    class FakeDenseModel:
        def __init__(self, model_name):
            self.model_name = model_name

        def embed(self, texts):
            dense_calls.append(list(texts))
            return [_make_dense_vec([0.1, 0.2, 0.3])]

    class FakeSparseModel:
        def __init__(self, model_name):
            self.model_name = model_name

        def embed(self, texts):
            sparse_calls.append(list(texts))
            return [_make_sparse_vec([1, 42], [0.9, 0.5])]

    monkeypatch.setattr(hybrid_module, "get_qdrant_client", lambda: fake_client)
    monkeypatch.setattr(hybrid_module, "TextEmbedding", FakeDenseModel)
    monkeypatch.setattr(hybrid_module, "SparseTextEmbedding", FakeSparseModel)

    return {
        "client": fake_client,
        "dense_calls": dense_calls,
        "sparse_calls": sparse_calls,
    }


def test_init_sets_collection_and_embedding_models(mocked_deps):
    retriever = HybridRetriever()
    assert retriever.collection_name == COLLECTION_NAME
    assert retriever.dense_model.model_name == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert retriever.sparse_model.model_name == "Qdrant/bm25"

    custom = HybridRetriever(collection_name="custom_collection")
    assert custom.collection_name == "custom_collection"


def test_build_filter_returns_none_when_no_filters(mocked_deps):
    retriever = HybridRetriever()
    assert retriever._build_filter() is None
    assert retriever._build_filter(culture="", numero_amm=None, type_usage="") is None


def test_build_filter_normalizes_and_builds_must_conditions(mocked_deps):
    retriever = HybridRetriever()
    flt = retriever._build_filter(
        culture="  blé ",
        numero_amm=2160305,
        type_usage=" Désherbage ",
    )

    assert isinstance(flt, models.Filter)
    assert flt.must is not None
    assert len(flt.must) == 3

    conditions = {cond.key: cond.match.value for cond in flt.must}
    assert conditions == {
        "culture": "BLÉ",
        "numero_amm": "2160305",
        "type_usage": "Désherbage",
    }


@pytest.mark.parametrize("top_k,expected_fetch_limit", [(2, 10), (5, 15)])
def test_search_sends_dense_and_sparse_rrf_query(mocked_deps, top_k, expected_fetch_limit):
    retriever = HybridRetriever()
    results = retriever.search(query="dose du produit NEMO", top_k=top_k, culture="blé")

    assert results == []
    assert mocked_deps["dense_calls"] == [["query: dose du produit NEMO"]]
    assert mocked_deps["sparse_calls"] == [["dose du produit NEMO"]]

    mocked_deps["client"].query_points.assert_called_once()
    kwargs = mocked_deps["client"].query_points.call_args.kwargs
    assert kwargs["collection_name"] == COLLECTION_NAME
    assert kwargs["limit"] == expected_fetch_limit
    assert isinstance(kwargs["query"], models.FusionQuery)
    assert kwargs["query"].fusion == models.Fusion.RRF

    prefetch = kwargs["prefetch"]
    assert len(prefetch) == 2
    assert prefetch[0].using == "dense"
    assert prefetch[0].query == [0.1, 0.2, 0.3]
    assert prefetch[0].limit == top_k * 2
    assert prefetch[1].using == "sparse"
    assert isinstance(prefetch[1].query, models.SparseVector)
    assert prefetch[1].query.indices == [1, 42]
    assert prefetch[1].query.values == [0.9, 0.5]
    assert prefetch[1].limit == top_k * 2
    assert prefetch[0].filter == prefetch[1].filter


def test_search_maps_payload_and_handles_missing_payload(mocked_deps):
    mocked_deps["client"].query_points.return_value = SimpleNamespace(
        points=[
            _make_point(
                "doc-1",
                0.87,
                {
                    "nom_produit": "NEMO",
                    "numero_amm": "2160305",
                    "culture": "BLÉ",
                    "type_usage": "Fongicide",
                    "content": "Dose max 1.0 L/ha",
                    "metadata": {"dar_jours": 35},
                },
            ),
            _make_point("doc-2", 0.42, None),
        ]
    )

    retriever = HybridRetriever()
    docs = retriever.search("dose NEMO", top_k=5)

    assert len(docs) == 2
    assert docs[0] == {
        "id": "doc-1",
        "score": 0.87,
        "nom_produit": "NEMO",
        "numero_amm": "2160305",
        "culture": "BLÉ",
        "type_usage": "Fongicide",
        "content": "Dose max 1.0 L/ha",
        "metadata": {"dar_jours": 35},
    }
    assert docs[1] == {
        "id": "doc-2",
        "score": 0.42,
        "nom_produit": None,
        "numero_amm": None,
        "culture": None,
        "type_usage": None,
        "content": None,
        "metadata": {},
    }


def test_search_deduplicates_by_triplet_and_respects_top_k(mocked_deps):
    mocked_deps["client"].query_points.return_value = SimpleNamespace(
        points=[
            _make_point("1", 0.95, {"nom_produit": "NEMO", "numero_amm": "111", "culture": "BLÉ", "type_usage": "Fongicide", "content": "A1"}),
            # Doublon exact sur (numero_amm, culture, type_usage) -> doit être ignoré
            _make_point("2", 0.90, {"nom_produit": "NEMO", "numero_amm": "111", "culture": "BLÉ", "type_usage": "Fongicide", "content": "A2"}),
            # Même AMM mais usage différent -> doit être conservé
            _make_point("3", 0.85, {"nom_produit": "NEMO", "numero_amm": "111", "culture": "BLÉ", "type_usage": "Herbicide", "content": "B1"}),
            # Même AMM mais culture différente -> doit être tronqué par top_k=2
            _make_point("4", 0.80, {"nom_produit": "NEMO", "numero_amm": "111", "culture": "ORGE", "type_usage": "Fongicide", "content": "C1"}),
        ]
    )

    retriever = HybridRetriever()
    docs = retriever.search("NEMO", top_k=2)

    assert [d["id"] for d in docs] == ["1", "3"]


def test_close_closes_client_safely(mocked_deps):
    retriever = HybridRetriever()
    retriever.close()
    mocked_deps["client"].close.assert_called_once()

    retriever.client = None
    retriever.close()
