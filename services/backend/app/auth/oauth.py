"""OpenID Connect sign-in with Google and Microsoft Entra ID (Authlib, Starlette integration).

Flow: authorization code + PKCE (S256). Authlib keeps `state`, `nonce` and the
PKCE verifier in the Starlette session, which is a signed HttpOnly cookie that
expires after 10 minutes (see `main.py`). On callback Authlib exchanges the code
and validates the ID token: signature (provider JWKS), `aud`, `exp`, `iat`,
`nonce`, plus the `iss` rules defined here.

Nothing here logs tokens or claims.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import httpx2
from authlib.integrations.base_client import MismatchingStateError, OAuthError
from authlib.integrations.starlette_client import OAuth
from fastapi import Request
from joserfc.errors import JoseError

from app.auth.passwords import normalize_email
from app.config import ApiSettings

logger = logging.getLogger(__name__)

Provider = Literal["google", "microsoft"]
PROVIDERS: tuple[Provider, ...] = ("google", "microsoft")

SCOPES = "openid email profile"
HTTP_TIMEOUT_S = 10.0
ID_TOKEN_LEEWAY_S = 60

GOOGLE_DISCOVERY_URL = "https://accounts.google.com/.well-known/openid-configuration"
GOOGLE_ISSUERS = ["https://accounts.google.com", "accounts.google.com"]
MICROSOFT_AUTHORITY = "https://login.microsoftonline.com"
# Tenant id that Entra ID uses for personal Microsoft accounts.
MICROSOFT_CONSUMER_TENANT = "9188040d-6c67-4c5b-b112-36a304b66dad"


def microsoft_discovery_url(tenant: str) -> str:
    return f"{MICROSOFT_AUTHORITY}/{tenant}/v2.0/.well-known/openid-configuration"


def callback_url(settings: ApiSettings, provider: Provider) -> str:
    return f"{settings.public_base_url.rstrip('/')}/api/auth/oauth/{provider}/callback"


def build_oauth(settings: ApiSettings, transport: httpx2.AsyncBaseTransport | None = None) -> OAuth:
    """Register the enabled providers. `transport` lets tests stand in for the provider."""
    client_kwargs: dict[str, Any] = {
        "scope": SCOPES,
        "code_challenge_method": "S256",
        "timeout": HTTP_TIMEOUT_S,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    oauth = OAuth()
    if settings.sso_enabled("google"):
        oauth.register(
            "google",
            client_id=settings.google_client_id,
            client_secret=settings.google_client_secret.get_secret_value(),
            server_metadata_url=GOOGLE_DISCOVERY_URL,
            client_kwargs=dict(client_kwargs),
        )
    if settings.sso_enabled("microsoft"):
        oauth.register(
            "microsoft",
            client_id=settings.microsoft_client_id,
            client_secret=settings.microsoft_client_secret.get_secret_value(),
            server_metadata_url=microsoft_discovery_url(settings.microsoft_tenant),
            client_kwargs=dict(client_kwargs),
        )
    return oauth


def microsoft_issuer_valid(claims: Mapping[str, Any], issuer: str, tenant: str) -> bool:
    """Entra ID v2 issuer is per tenant: https://login.microsoftonline.com/{tid}/v2.0.

    With `common` / `organizations` the discovery document has a `{tenantid}`
    placeholder, so the issuer is checked against the token's own `tid`, and
    the tenant setting decides which tids are accepted.
    """
    tid = claims.get("tid")
    if not isinstance(tid, str) or not tid:
        return False
    if issuer != f"{MICROSOFT_AUTHORITY}/{tid}/v2.0":
        return False
    tenant = tenant.lower()
    if tenant == "common":
        return True
    if tenant == "organizations":
        return tid != MICROSOFT_CONSUMER_TENANT
    if tenant == "consumers":
        return tid == MICROSOFT_CONSUMER_TENANT
    return tid.lower() == tenant


def claims_options(provider: Provider, settings: ApiSettings) -> dict[str, Any]:
    """Fresh dict per call: Authlib pops the `validate` hook out of it."""
    if provider == "google":
        return {"iss": {"essential": True, "values": GOOGLE_ISSUERS}}

    tenant = settings.microsoft_tenant

    def validate_issuer(claims: Mapping[str, Any], value: Any) -> bool:
        return isinstance(value, str) and microsoft_issuer_valid(claims, value, tenant)

    return {"iss": {"essential": True, "validate": validate_issuer}}


@dataclass(frozen=True)
class SsoClaims:
    provider: Provider
    subject: str
    email: str | None
    email_verified: bool
    tenant_id: str | None
    name: str | None


def extract_claims(provider: Provider, userinfo: Mapping[str, Any]) -> SsoClaims:
    email = userinfo.get("email")
    if provider == "microsoft" and not email:
        # Personal accounts may omit `email`; the UPN is usually an address.
        username = userinfo.get("preferred_username")
        email = username if isinstance(username, str) and "@" in username else None
    return SsoClaims(
        provider=provider,
        subject=str(userinfo["sub"]),
        email=normalize_email(email) if isinstance(email, str) and email else None,
        # Microsoft does not guarantee `email` is verified, so it is never trusted.
        email_verified=provider == "google" and userinfo.get("email_verified") is True,
        tenant_id=str(userinfo["tid"]) if provider == "microsoft" and "tid" in userinfo else None,
        name=userinfo.get("name") if isinstance(userinfo.get("name"), str) else None,
    )


class SsoError(Exception):
    """A sign-in failure; `code` goes to /login?error=<code>."""

    def __init__(self, code: str, reason: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.reason = reason


async def complete_sso(request: Request, provider: Provider, settings: ApiSettings) -> SsoClaims:
    """Check state, exchange the code, validate the ID token; return the trusted claims."""
    client = request.app.state.oauth.create_client(provider)
    try:
        token = await client.authorize_access_token(
            request,
            claims_options=claims_options(provider, settings),
            leeway=ID_TOKEN_LEEWAY_S,
        )
    except MismatchingStateError:
        raise SsoError("invalid_state", "state missing or does not match") from None
    except OAuthError as exc:
        code = "access_denied" if exc.error == "access_denied" else "sso_failed"
        raise SsoError(code, f"oauth error: {exc.error}") from None
    except JoseError as exc:
        raise SsoError("invalid_token", f"id token rejected: {type(exc).__name__}") from None
    except httpx2.HTTPError as exc:
        raise SsoError("sso_unavailable", f"provider unreachable: {type(exc).__name__}") from None

    userinfo = token.get("userinfo")
    if not userinfo or not userinfo.get("sub"):
        # Authlib skips ID-token validation when the response has no id_token.
        raise SsoError("invalid_token", "no validated id token in token response")
    return extract_claims(provider, userinfo)
