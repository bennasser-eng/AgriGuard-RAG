"""
Tests unitaires pytest pour les endpoints FastAPI (backend/main.py et backend/routes/*).
Exécution : pytest tests/test_api.py -v

Objectifs des tests :
- test_health_ok_and_degraded : vérifie GET /health (200 si Qdrant répond, 503 sinon).
- test_search_success_blank_query_and_error : vérifie POST /api/search (résultats retournés, 400 sur requête vide, 503 si erreur retriever).
- test_ask_guest_flow_and_daily_limit : vérifie POST /api/ask pour un invité (sans sauvegarde d'historique et blocage 429 après 5 requêtes).
- test_ask_authenticated_saves_conversation_and_checks_limit : vérifie POST /api/ask connecté (création/suite de conversation en base et limite à 30/jour).
- test_ask_internal_error_returns_500 : vérifie le statut 500 si l'orchestrateur lève une exception inattendue.
- test_ask_stream_emits_sse_chunks_and_done : vérifie POST /api/ask/stream (flux SSE par morceaux, événement done final et sauvegarde).
- test_conversations_crud_and_isolation : vérifie GET/DELETE /api/conversations (anonyme, accès autorisé, isolation entre utilisateurs, 404).
"""

import json
import os
from datetime import date
from unittest.mock import MagicMock

# Garantit l'import de backend/* même sans fichier .env
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("SECRET_KEY", "test-secret-key")

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.auth as auth_module
from backend.database import Base, get_db
from backend.main import health_check
from backend.models import Conversation, DailyUsage, Message, User
from backend.routes.ask import router as ask_router
from backend.routes.conversations import router as conversations_router
from backend.routes.search import router as search_router
from backend.routes.stream import router as stream_router


@pytest.fixture(autouse=True)
def set_test_secret(monkeypatch):
    monkeypatch.setattr(auth_module, "SECRET_KEY", "test-secret-key")


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def api_client(db_session):
    fake_orchestrator = MagicMock()
    fake_orchestrator.retriever = MagicMock()
    fake_orchestrator.retriever.client = MagicMock()
    fake_orchestrator.retriever.client.get_collections.return_value = []
    fake_orchestrator.retriever.search.return_value = []
    fake_orchestrator.answer.return_value = {
        "answer": "Réponse de test [SOURCE 1].",
        "sources": [{"nom_produit": "NEMO", "numero_amm": "2160305"}],
        "query_complexity": "SIMPLE",
    }

    app = FastAPI()
    app.state.orchestrator = fake_orchestrator
    app.add_api_route("/health", health_check, methods=["GET"])
    app.include_router(ask_router, prefix="/api")
    app.include_router(search_router, prefix="/api")
    app.include_router(conversations_router, prefix="/api")
    app.include_router(stream_router, prefix="/api")

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client, fake_orchestrator, db_session


def _create_user_and_headers(db_session, email: str) -> tuple[User, dict[str, str]]:
    user = User(email=email, password_hash="hashed")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    token = auth_module.create_token(user.id)
    return user, {"Authorization": f"Bearer {token}"}


def test_health_ok_and_degraded(api_client):
    client, orch, _ = api_client

    ok = client.get("/health")
    assert ok.status_code == 200
    assert ok.json() == {"status": "ok", "qdrant": "up"}

    orch.retriever.client.get_collections.side_effect = RuntimeError("Qdrant down")
    degraded = client.get("/health")
    assert degraded.status_code == 503
    assert degraded.json() == {"status": "degraded", "qdrant": "down"}


def test_search_success_blank_query_and_error(api_client):
    client, orch, _ = api_client
    orch.retriever.search.return_value = [{"nom_produit": "NEMO", "numero_amm": "2160305"}]

    res = client.post(
        "/api/search",
        json={"query": "  NEMO ", "top_k": 3, "culture": "blé"},
    )
    assert res.status_code == 200
    assert res.json() == {
        "query": "NEMO",
        "results": [{"nom_produit": "NEMO", "numero_amm": "2160305"}],
        "count": 1,
    }
    orch.retriever.search.assert_called_once_with(
        "NEMO", top_k=3, culture="blé", numero_amm=None, type_usage=None
    )

    blank = client.post("/api/search", json={"query": "   "})
    assert blank.status_code == 400

    orch.retriever.search.side_effect = RuntimeError("Qdrant error")
    err = client.post("/api/search", json={"query": "NEMO"})
    assert err.status_code == 503


def test_ask_guest_flow_and_daily_limit(api_client):
    client, orch, db_session = api_client

    blank = client.post("/api/ask", json={"question": "   "})
    assert blank.status_code == 400

    for _ in range(5):
        res = client.post("/api/ask", json={"question": "Dose de NEMO ?"})
        assert res.status_code == 200
        body = res.json()
        assert body["answer"] == "Réponse de test [SOURCE 1]."
        assert body["conversation_id"] is None

    assert db_session.query(Conversation).count() == 0

    blocked = client.post("/api/chat", json={"question": "6e question"})
    assert blocked.status_code == 429
    assert orch.answer.call_count == 5


def test_ask_authenticated_saves_conversation_and_checks_limit(api_client):
    client, orch, db_session = api_client
    user, headers = _create_user_and_headers(db_session, "user@example.com")

    first = client.post(
        "/api/ask",
        json={"question": "Dose NEMO sur blé ?", "filters": {"culture": "blé"}, "top_k": 4},
        headers=headers,
    )
    assert first.status_code == 200
    conv_id = first.json()["conversation_id"]
    assert conv_id is not None

    second = client.post(
        "/api/ask",
        json={"question": "Et son DAR ?", "conversation_id": conv_id},
        headers=headers,
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conv_id

    msgs = db_session.query(Message).filter_by(conversation_id=conv_id).all()
    assert len(msgs) == 4

    usage = db_session.query(DailyUsage).filter_by(user_id=user.id, date=str(date.today())).first()
    usage.count = 30
    db_session.commit()

    calls_before = orch.answer.call_count
    blocked = client.post("/api/ask", json={"question": "Trop de requêtes"}, headers=headers)
    assert blocked.status_code == 429
    assert orch.answer.call_count == calls_before


def test_ask_internal_error_returns_500(api_client):
    client, orch, _ = api_client
    orch.answer.side_effect = RuntimeError("Unexpected crash")

    res = client.post("/api/ask", json={"question": "Dose NEMO ?"})
    assert res.status_code == 500


def test_ask_stream_emits_sse_chunks_and_done(api_client):
    client, orch, db_session = api_client
    _, headers = _create_user_and_headers(db_session, "stream@example.com")
    long_answer = "A" * 65
    orch.answer.return_value = {
        "answer": long_answer,
        "sources": [{"nom_produit": "NEMO", "numero_amm": "2160305"}],
        "query_complexity": "COMPLEX",
    }

    res = client.post(
        "/api/ask/stream",
        json={"question": "Compare NEMO et CUTER"},
        headers=headers,
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")

    events = [
        json.loads(line[6:])
        for line in res.text.splitlines()
        if line.startswith("data: ")
    ]
    chunks = [e["chunk"] for e in events if "chunk" in e]
    assert chunks == ["A" * 50, "A" * 15]
    assert events[-1]["done"] is True
    assert events[-1]["query_complexity"] == "COMPLEX"
    assert events[-1]["conversation_id"] is not None
    assert db_session.query(Message).filter_by(conversation_id=events[-1]["conversation_id"]).count() == 2


def test_conversations_crud_and_isolation(api_client):
    client, _, db_session = api_client
    user1, headers1 = _create_user_and_headers(db_session, "u1@example.com")
    user2, headers2 = _create_user_and_headers(db_session, "u2@example.com")

    # Anonyme
    assert client.get("/api/conversations").json() == []
    assert client.get("/api/conversations/1").status_code == 401
    assert client.delete("/api/conversations/1").status_code == 401

    conv = Conversation(user_id=user1.id, title="Question blé")
    db_session.add(conv)
    db_session.commit()
    db_session.refresh(conv)
    db_session.add(Message(conversation_id=conv.id, role="user", content="Dose NEMO ?"))
    db_session.commit()

    listed = client.get("/api/conversations", headers=headers1)
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["title"] == "Question blé"

    detail = client.get(f"/api/conversations/{conv.id}", headers=headers1)
    assert detail.status_code == 200
    assert detail.json()["messages"] == [{"role": "user", "content": "Dose NEMO ?"}]

    # Isolation : user2 ne peut ni lire ni supprimer la conversation de user1
    assert client.get(f"/api/conversations/{conv.id}", headers=headers2).status_code == 404
    assert client.delete(f"/api/conversations/{conv.id}", headers=headers2).status_code == 404

    deleted = client.delete(f"/api/conversations/{conv.id}", headers=headers1)
    assert deleted.status_code == 200
    assert deleted.json() == {"ok": True}
    assert db_session.query(Message).filter_by(conversation_id=conv.id).count() == 0
