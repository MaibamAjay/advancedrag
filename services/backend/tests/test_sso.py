"""SSO with a fake OIDC provider: token validation and every linking rule."""

from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.auth.tokens import SESSION_COOKIE
from tests.fake_oidc import WORK_TENANT, FakeOidcProvider

LOGIN_ERROR = "http://localhost:8080/login?error="


def start(client: TestClient, provider: str) -> dict[str, str]:
    response = client.get(f"/api/auth/oauth/{provider}/login", follow_redirects=False)
    assert response.status_code == 302
    query = parse_qs(urlparse(response.headers["location"]).query)
    assert query["code_challenge_method"] == ["S256"]
    assert query["scope"] == ["openid email profile"]
    assert query["redirect_uri"] == [f"http://localhost:8080/api/auth/oauth/{provider}/callback"]
    return {k: v[0] for k, v in query.items()}


def sign_in(
    client: TestClient, fake: FakeOidcProvider, provider: str, **prepare: Any
) -> httpx.Response:
    params = start(client, provider)
    fake.prepare(
        provider, nonce=params["nonce"], code_challenge=params["code_challenge"], **prepare
    )
    return client.get(
        f"/api/auth/oauth/{provider}/callback",
        params={"code": "test-code", "state": params["state"]},
        follow_redirects=False,
    )


def count(migrated_db: str, table: str) -> int:
    engine = create_engine(migrated_db)
    with engine.connect() as conn:
        value = conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()  # noqa: S608
    engine.dispose()
    return int(value)


# --- success and re-use -----------------------------------------------------


def test_google_sign_in_creates_user_and_second_sign_in_reuses_it(
    client: TestClient, fake_oidc: FakeOidcProvider, migrated_db: str
) -> None:
    response = sign_in(client, fake_oidc, "google")
    assert response.status_code == 302
    assert response.headers["location"] == "http://localhost:8080/"
    assert SESSION_COOKIE in client.cookies

    me = client.get("/api/auth/me").json()
    assert me["email"] == "alice@example.org"
    assert me["display_name"] == "Alice"
    assert me["providers"] == ["google"]
    assert me["has_password"] is False

    client.cookies.clear()
    again = sign_in(client, fake_oidc, "google", claims={"email": "alice.new@example.org"})
    assert again.status_code == 302
    assert client.get("/api/auth/me").json()["id"] == me["id"]
    assert count(migrated_db, "users") == 1
    assert count(migrated_db, "user_identities") == 1


def test_microsoft_work_account_sign_in(client: TestClient, fake_oidc: FakeOidcProvider) -> None:
    response = sign_in(client, fake_oidc, "microsoft")
    assert response.headers["location"] == "http://localhost:8080/"
    me = client.get("/api/auth/me").json()
    assert me["providers"] == ["microsoft"]
    assert me["email"] == "bob@contoso.example.org"


def test_microsoft_personal_account_with_common_tenant(
    client: TestClient, fake_oidc: FakeOidcProvider
) -> None:
    consumer = "9188040d-6c67-4c5b-b112-36a304b66dad"
    response = sign_in(
        client,
        fake_oidc,
        "microsoft",
        claims={
            "tid": consumer,
            "iss": f"https://login.microsoftonline.com/{consumer}/v2.0",
            "preferred_username": "dave@outlook.example.org",
        },
        drop_claims=("email",),
    )
    assert response.headers["location"] == "http://localhost:8080/"
    assert client.get("/api/auth/me").json()["email"] == "dave@outlook.example.org"


# --- token and state validation ----------------------------------------------


@pytest.mark.parametrize(
    ("provider", "prepare"),
    [
        ("google", {"claims": {"aud": "someone-else"}}),
        ("google", {"claims": {"exp": 1_000_000_000, "iat": 999_999_000}}),
        ("google", {"claims": {"nonce": "wrong-nonce"}}),
        ("google", {"claims": {"iss": "https://evil.example.org"}}),
        ("google", {"sign_with": FakeOidcProvider.other_key()}),
        ("google", {"omit_id_token": True}),
        ("microsoft", {"claims": {"iss": "https://login.microsoftonline.com/other-tid/v2.0"}}),
        ("microsoft", {"drop_claims": ("tid",)}),
    ],
    ids=[
        "wrong-aud",
        "expired",
        "wrong-nonce",
        "wrong-iss",
        "bad-signature",
        "no-id-token",
        "ms-issuer-tid-mismatch",
        "ms-no-tid",
    ],
)
def test_invalid_id_tokens_are_rejected(
    client: TestClient,
    fake_oidc: FakeOidcProvider,
    migrated_db: str,
    provider: str,
    prepare: dict[str, Any],
) -> None:
    response = sign_in(client, fake_oidc, provider, **prepare)
    assert response.status_code == 302
    assert response.headers["location"] == LOGIN_ERROR + "invalid_token"
    assert SESSION_COOKIE not in client.cookies
    assert count(migrated_db, "users") == 0


def test_bad_state_is_rejected(client: TestClient, fake_oidc: FakeOidcProvider) -> None:
    params = start(client, "google")
    fake_oidc.prepare("google", nonce=params["nonce"], code_challenge=params["code_challenge"])
    response = client.get(
        "/api/auth/oauth/google/callback",
        params={"code": "test-code", "state": "forged-state"},
        follow_redirects=False,
    )
    assert response.headers["location"] == LOGIN_ERROR + "invalid_state"


def test_callback_without_state_cookie_is_rejected(
    client: TestClient, fake_oidc: FakeOidcProvider
) -> None:
    params = start(client, "google")
    client.cookies.clear()  # e.g. the flow was started in another browser
    response = client.get(
        "/api/auth/oauth/google/callback",
        params={"code": "test-code", "state": params["state"]},
        follow_redirects=False,
    )
    assert response.headers["location"] == LOGIN_ERROR + "invalid_state"


def test_denied_consent(client: TestClient) -> None:
    params = start(client, "google")
    response = client.get(
        "/api/auth/oauth/google/callback",
        params={"error": "access_denied", "state": params["state"]},
        follow_redirects=False,
    )
    assert response.headers["location"] == LOGIN_ERROR + "access_denied"


def test_state_cookie_is_signed_httponly_and_short_lived(client: TestClient) -> None:
    response = client.get("/api/auth/oauth/google/login", follow_redirects=False)
    cookie = response.headers["set-cookie"]
    assert cookie.startswith("oauth_state=")
    assert "httponly" in cookie.lower()
    assert "Max-Age=600" in cookie
    assert "path=/api/auth/oauth" in cookie.lower()


# --- linking rules -----------------------------------------------------------


def test_signed_in_user_links_identity(client: TestClient, fake_oidc: FakeOidcProvider) -> None:
    client.post(
        "/api/auth/register", json={"email": "erin@example.org", "password": "long enough pw"}
    )
    client.post("/api/auth/login", json={"email": "erin@example.org", "password": "long enough pw"})
    user_id = client.get("/api/auth/me").json()["id"]

    # Provider email differs from the account email: linking does not depend on it.
    sign_in(client, fake_oidc, "microsoft")
    me = client.get("/api/auth/me").json()
    assert me["id"] == user_id
    assert me["providers"] == ["microsoft"]

    client.cookies.clear()
    sign_in(client, fake_oidc, "microsoft")
    assert client.get("/api/auth/me").json()["id"] == user_id


@pytest.mark.parametrize("provider", ["google", "microsoft"])
def test_matching_email_is_never_auto_linked(
    client: TestClient, fake_oidc: FakeOidcProvider, migrated_db: str, provider: str
) -> None:
    email = "alice@example.org" if provider == "google" else "bob@contoso.example.org"
    client.post("/api/auth/register", json={"email": email, "password": "squatter password"})

    # Google says the email is verified; it is still not linked (docs/DECISIONS.md).
    response = sign_in(client, fake_oidc, provider)
    assert response.headers["location"] == LOGIN_ERROR + "account_exists"
    assert SESSION_COOKIE not in client.cookies
    assert count(migrated_db, "user_identities") == 0


def test_microsoft_without_any_email_is_refused(
    client: TestClient, fake_oidc: FakeOidcProvider
) -> None:
    response = sign_in(client, fake_oidc, "microsoft", drop_claims=("email",))
    assert response.headers["location"] == LOGIN_ERROR + "email_missing"


def test_sso_only_user_cannot_use_password_login(
    client: TestClient, fake_oidc: FakeOidcProvider
) -> None:
    sign_in(client, fake_oidc, "google")
    client.cookies.clear()
    response = client.post(
        "/api/auth/login", json={"email": "alice@example.org", "password": "anything at all"}
    )
    assert response.status_code == 401


def test_disabled_provider_is_404(clean_db: None, clean_redis: None, clean_search: None) -> None:
    from app.main import create_app

    with TestClient(create_app()) as plain:  # no SSO credentials in the env
        assert plain.get("/api/auth/providers").json() == {"providers": []}
        assert plain.get("/api/auth/oauth/google/login").status_code == 404


def test_microsoft_tenant_id_setting_restricts_tenant() -> None:
    from app.auth.oauth import microsoft_issuer_valid

    iss = f"https://login.microsoftonline.com/{WORK_TENANT}/v2.0"
    consumer = "9188040d-6c67-4c5b-b112-36a304b66dad"
    consumer_iss = f"https://login.microsoftonline.com/{consumer}/v2.0"
    assert microsoft_issuer_valid({"tid": WORK_TENANT}, iss, "common")
    assert microsoft_issuer_valid({"tid": WORK_TENANT}, iss, "organizations")
    assert microsoft_issuer_valid({"tid": WORK_TENANT}, iss, WORK_TENANT.upper())
    assert not microsoft_issuer_valid(
        {"tid": WORK_TENANT}, iss, "aaaaaaaa-0000-0000-0000-000000000000"
    )
    assert not microsoft_issuer_valid({"tid": consumer}, consumer_iss, "organizations")
    assert microsoft_issuer_valid({"tid": consumer}, consumer_iss, "consumers")
