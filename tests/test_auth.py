"""
Tests unitaires pytest pour l'authentification (backend/auth.py et backend/routes/auth.py).
Exécution : pytest tests/test_auth.py -v

Objectifs des tests :
- test_hash_and_verify_password : vérifie le hachage bcrypt et la validation d'un mot de passe correct ou erroné.
- test_create_and_decode_token : vérifie la création d'un JWT contenant l'ID utilisateur et le rejet d'un token invalide.
- test_decode_token_expired_returns_none : vérifie qu'un JWT expiré est rejeté (retourne None).
- test_get_optional_user_id_from_header : vérifie l'extraction de l'ID utilisateur depuis l'en-tête Authorization (valide, absent, malformé).
- test_register_success_and_duplicate_email : vérifie l'inscription (/api/auth/register), le stockage hashé en base et l'erreur 400 sur email déjà utilisé.
- test_register_rejects_invalid_payload : vérifie le rejet (422) d'un email invalide ou d'un mot de passe trop court (< 8 caractères).
- test_login_success_and_invalid_credentials : vérifie la connexion (/api/auth/login) avec JWT retourné et l'erreur 401 sur identifiants incorrects.
"""

import os
from datetime import datetime, timedelta, timezone

# Garantit que backend/database.py et backend/auth.py peuvent s'importer sans .env
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("SECRET_KEY", "test-secret-key")

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.requests import Request

import backend.auth as auth_module
from backend.database import Base, get_db
from backend.models import User
from backend.routes.auth import router as auth_router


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
def client(db_session):
    app = FastAPI()
    app.include_router(auth_router, prefix="/api/auth")

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client


def _make_request(auth_header: str | None = None) -> Request:
    headers = []
    if auth_header is not None:
        headers.append((b"authorization", auth_header.encode("latin-1")))
    return Request({"type": "http", "headers": headers})


def test_hash_and_verify_password():
    hashed = auth_module.hash_password("MonSuperMotDePasse123")

    assert hashed != "MonSuperMotDePasse123"
    assert auth_module.verify_password("MonSuperMotDePasse123", hashed) is True
    assert auth_module.verify_password("MauvaisMotDePasse", hashed) is False


def test_create_and_decode_token():
    token = auth_module.create_token(user_id=42)

    assert isinstance(token, str)
    assert auth_module.decode_token(token) == 42
    assert auth_module.decode_token("token.invalide.ici") is None


def test_decode_token_expired_returns_none():
    expired_payload = {
        "sub": "7",
        "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
    }
    expired_token = jwt.encode(
        expired_payload,
        auth_module.SECRET_KEY,
        algorithm=auth_module.ALGORITHM,
    )

    assert auth_module.decode_token(expired_token) is None


def test_get_optional_user_id_from_header():
    valid_token = auth_module.create_token(user_id=99)

    assert auth_module.get_optional_user_id(_make_request(f"Bearer {valid_token}")) == 99
    assert auth_module.get_optional_user_id(_make_request(None)) is None
    assert auth_module.get_optional_user_id(_make_request(f"Basic {valid_token}")) is None
    assert auth_module.get_optional_user_id(_make_request("Bearer invalide")) is None


def test_register_success_and_duplicate_email(client, db_session):
    res = client.post(
        "/api/auth/register",
        json={"email": "agri@example.com", "password": "password123"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["token_type"] == "bearer"
    user_id = auth_module.decode_token(body["access_token"])
    assert user_id is not None

    user_in_db = db_session.query(User).filter(User.email == "agri@example.com").first()
    assert user_in_db is not None
    assert user_in_db.id == user_id
    assert user_in_db.password_hash != "password123"

    dup = client.post(
        "/api/auth/register",
        json={"email": "agri@example.com", "password": "password123"},
    )
    assert dup.status_code == 400
    assert "déjà utilisé" in dup.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {"email": "pas-un-email", "password": "password123"},
        {"email": "agri@example.com", "password": "court"},
    ],
)
def test_register_rejects_invalid_payload(client, payload):
    res = client.post("/api/auth/register", json=payload)
    assert res.status_code == 422


def test_login_success_and_invalid_credentials(client):
    client.post(
        "/api/auth/register",
        json={"email": "farmer@example.com", "password": "password123"},
    )

    ok = client.post(
        "/api/auth/login",
        json={"email": "farmer@example.com", "password": "password123"},
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["token_type"] == "bearer"
    assert auth_module.decode_token(data["access_token"]) is not None

    wrong_pw = client.post(
        "/api/auth/login",
        json={"email": "farmer@example.com", "password": "wrongpassword"},
    )
    assert wrong_pw.status_code == 401

    unknown_user = client.post(
        "/api/auth/login",
        json={"email": "inconnu@example.com", "password": "password123"},
    )
    assert unknown_user.status_code == 401
