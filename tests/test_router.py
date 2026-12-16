"""
Test unitaire de routeur via pytest.
pytest tests/test_router.py -v
"""


import pytest
from src.router.schemas import QueryComplexity
from src.router.router import IntentRouter

@pytest.mark.parametrize("query,expected", [
    ("Qui a gagne le dernier match de football ?", QueryComplexity.HORS_CONTEXT),
    ("Quelle est la dose du produit NEMO ?", QueryComplexity.SIMPLE),
    ("Pouvez-vous me redonner les conditions d'application et la quantité par hectare pour le produit NEMO ?", QueryComplexity.SIMPLE),
    ("Bonjour, pouvez-vous m'aider avec un problème de septoriose ?", QueryComplexity.COMPLEX),
    ("salut, j'aime le basket", QueryComplexity.HORS_CONTEXT),
    ("Quel est le délai de rentrée du SARACEN DELTA ?", QueryComplexity.SIMPLE),
    ("Donne-moi un herbicide maïs sans nicosulfuron.", QueryComplexity.COMPLEX),
    ("Propose un programme contre la septoriose avec DAR < 30j et dose < 1.5 L/ha.", QueryComplexity.COMPLEX),
    ("Puis-je mélanger le CUTER et le NEMO ?", QueryComplexity.COMPLEX),
    ("J'ai un problème de septoriose mais je dois récolter dans 3 semaines, il me faut un truc adapté.", QueryComplexity.COMPLEX),
    ("Quel est le prix du pétrole aujourd'hui ?", QueryComplexity.HORS_CONTEXT),
])


def test_router(query, expected):
    router = IntentRouter(model_path="models/router_model.joblib")
    assert router.route(query).complexity == expected