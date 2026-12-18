"""Password auth, session cookie, rate limit, request id, error bodies (Postgres + Redis)."""

from fastapi.testclient import TestClient

from app.auth.tokens import SESSION_COOKIE

PASSWORD = "correct horse battery"


def register(client: TestClient, email: str = "carol@example.org", password: str = PASSWORD):
    return client.post("/api/auth/register", json={"email": email, "password": password})


def login(client: TestClient, email: str = "carol@example.org", password: str = PASSWORD):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def test_register_login_me_logout(client: TestClient) -> None:
    created = register(client, email="Carol@Example.org")
    assert created.status_code == 201
    assert created.json()["email"] == "carol@example.org"  # normalized to lowercase
    assert SESSION_COOKIE not in client.cookies  # registering does not sign in

    response = login(client, email="CAROL@example.org")
    assert response.status_code == 200
    cookie_header = response.headers["set-cookie"]
    assert "HttpOnly" in cookie_header
    assert "SameSite=lax" in cookie_header
    assert "Path=/" in cookie_header
    assert "Secure" not in cookie_header  # APP_ENV=development

    me = client.get("/api/auth/me")
    assert me.status_code == 200
    body = me.json()
    assert body["email"] == "carol@example.org"
    assert body["has_password"] is True
    assert body["providers"] == []
    assert "password_hash" not in body

    assert client.post("/api/auth/logout").status_code == 204
    assert SESSION_COOKIE not in client.cookies
    assert client.get("/api/auth/me").status_code == 401


def test_register_duplicate_email_is_409(client: TestClient) -> None:
    assert register(client).status_code == 201
    response = register(client, email="CAROL@example.org")
    assert response.status_code == 409
    assert response.json()["code"] == "conflict"


def test_register_rejects_short_password_with_standard_error_body(client: TestClient) -> None:
    response = register(client, password="short")
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "unprocessable_entity"
    assert body["detail"] == "Invalid request"
    assert body["request_id"] == response.headers["x-request-id"]
    assert body["errors"][0]["loc"] == ["body", "password"]


def test_login_wrong_password_and_unknown_email_are_401(client: TestClient) -> None:
    register(client)
    assert login(client, password="wrong password").status_code == 401
    assert login(client, email="nobody@example.org").status_code == 401


def test_me_requires_valid_session(client: TestClient) -> None:
    assert client.get("/api/auth/me").status_code == 401
    client.cookies.set(SESSION_COOKIE, "not-a-jwt")
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/logout").status_code == 401


def test_login_rate_limited_after_five_attempts(client: TestClient) -> None:
    register(client)
    for _ in range(5):
        assert login(client, password="wrong password").status_code == 401
    blocked = login(client)  # even the right password is blocked in this window
    assert blocked.status_code == 429
    assert blocked.headers["retry-after"] == "60"
    # A different email from the same IP has its own budget.
    assert login(client, email="other@example.org").status_code == 401


def test_providers_lists_enabled_sso(client: TestClient) -> None:
    assert client.get("/api/auth/providers").json() == {"providers": ["google", "microsoft"]}


def test_request_id_is_reused_or_generated(client: TestClient) -> None:
    echoed = client.get("/api/auth/providers", headers={"X-Request-ID": "abc-123"})
    assert echoed.headers["x-request-id"] == "abc-123"

    generated = client.get("/api/auth/providers", headers={"X-Request-ID": "bad id\n<script>"})
    assert generated.headers["x-request-id"] != "bad id\n<script>"
    assert len(generated.headers["x-request-id"]) == 32

    not_found = client.get("/api/nope")
    assert not_found.status_code == 404
    assert not_found.json()["request_id"] == not_found.headers["x-request-id"]
