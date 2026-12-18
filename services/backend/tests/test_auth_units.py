"""Unit tests that need no database: hashing, session tokens, claim extraction, 500 handling."""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
from fastapi.testclient import TestClient

from app.auth.oauth import extract_claims
from app.auth.passwords import hash_password, verify_password
from app.auth.tokens import InvalidSessionError, create_session_token, decode_session_token
from app.config import get_api_settings
from app.main import create_app


def test_password_hash_roundtrip() -> None:
    hashed = hash_password("a good password")
    assert hashed.startswith("$argon2")
    assert verify_password(hashed, "a good password")
    assert not verify_password(hashed, "another password")
    assert not verify_password(None, "anything")  # SSO-only user
    assert not verify_password("not-a-hash", "anything")


def test_session_token_roundtrip_and_rejections() -> None:
    settings = get_api_settings()
    user_id = uuid.uuid4()
    assert decode_session_token(create_session_token(user_id, settings), settings) == user_id

    secret = settings.jwt_secret.get_secret_value()
    past = datetime.now(UTC) - timedelta(hours=25)
    expired = jwt.encode(
        {"sub": str(user_id), "iat": past, "exp": past + timedelta(hours=24)}, secret, "HS256"
    )
    wrong_key = jwt.encode(
        {"sub": str(user_id), "iat": datetime.now(UTC), "exp": datetime.now(UTC) + timedelta(1)},
        "another-secret-that-is-long-enough-1234",
        "HS256",
    )
    none_alg = jwt.encode({"sub": str(user_id)}, None, "none")
    for bad in (expired, wrong_key, none_alg, "garbage"):
        try:
            decode_session_token(bad, settings)
        except InvalidSessionError:
            continue
        raise AssertionError(f"token accepted: {bad[:20]}")


def test_extract_claims_never_trusts_microsoft_email() -> None:
    claims = extract_claims(
        "microsoft",
        {"sub": "s", "tid": "t", "email": "X@Example.org", "email_verified": True},
    )
    assert claims.email == "x@example.org"
    assert claims.email_verified is False
    assert claims.tenant_id == "t"

    google = extract_claims("google", {"sub": "g", "email": "a@b.org", "email_verified": True})
    assert google.email_verified is True
    assert google.tenant_id is None


def test_unhandled_error_returns_standard_500_without_traceback() -> None:
    app = create_app()

    @app.get("/api/boom")
    async def boom() -> None:
        raise RuntimeError("secret internals")

    response = TestClient(app).get("/api/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "internal_server_error"
    assert body["request_id"] == response.headers["x-request-id"]
    assert "secret internals" not in response.text
    assert "Traceback" not in response.text
