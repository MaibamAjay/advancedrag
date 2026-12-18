"""A fake OpenID provider for Google and Microsoft, served through an httpx2 MockTransport.

It answers discovery, JWKS and token requests at the real provider URLs, signs
ID tokens with a test RSA key, and checks the PKCE verifier against the
challenge from the authorization request.
"""

import base64
import hashlib
import json
import time
from typing import Any
from urllib.parse import parse_qs

import httpx2
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from app.auth.oauth import GOOGLE_DISCOVERY_URL, MICROSOFT_AUTHORITY

GOOGLE_CLIENT_ID = "google-test-client"
MICROSOFT_CLIENT_ID = "microsoft-test-client"
WORK_TENANT = "11111111-2222-3333-4444-555555555555"

GOOGLE_METADATA = {
    "issuer": "https://accounts.google.com",
    "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
    "token_endpoint": "https://oauth2.googleapis.com/token",
    "jwks_uri": "https://www.googleapis.com/oauth2/v3/certs",
    "id_token_signing_alg_values_supported": ["RS256"],
}


def microsoft_metadata(tenant: str) -> dict[str, Any]:
    base = f"{MICROSOFT_AUTHORITY}/{tenant}"
    return {
        "issuer": f"{MICROSOFT_AUTHORITY}/{{tenantid}}/v2.0",
        "authorization_endpoint": f"{base}/oauth2/v2.0/authorize",
        "token_endpoint": f"{base}/oauth2/v2.0/token",
        "jwks_uri": f"{base}/discovery/v2.0/keys",
        "id_token_signing_alg_values_supported": ["RS256"],
    }


def _new_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeOidcProvider:
    def __init__(self, microsoft_tenant: str = "common") -> None:
        self.key = _new_key()
        self.kid = "test-key-1"
        self.microsoft_tenant = microsoft_tenant
        self._pending: dict[str, dict[str, Any]] = {}

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handle)

    def prepare(
        self,
        provider: str,
        *,
        nonce: str,
        code_challenge: str,
        claims: dict[str, Any] | None = None,
        drop_claims: tuple[str, ...] = (),
        sign_with: rsa.RSAPrivateKey | None = None,
        omit_id_token: bool = False,
    ) -> None:
        """Set up what the next token request for `provider` returns."""
        now = int(time.time())
        if provider == "google":
            base: dict[str, Any] = {
                "iss": "https://accounts.google.com",
                "aud": GOOGLE_CLIENT_ID,
                "sub": "google-sub-1",
                "email": "alice@example.org",
                "email_verified": True,
                "name": "Alice",
            }
        else:
            base = {
                "iss": f"{MICROSOFT_AUTHORITY}/{WORK_TENANT}/v2.0",
                "aud": MICROSOFT_CLIENT_ID,
                "sub": "ms-sub-1",
                "tid": WORK_TENANT,
                "email": "bob@contoso.example.org",
                "name": "Bob",
            }
        base.update({"iat": now, "exp": now + 300, "nonce": nonce})
        base.update(claims or {})
        for name in drop_claims:
            base.pop(name, None)
        self._pending[provider] = {
            "claims": base,
            "code_challenge": code_challenge,
            "key": sign_with or self.key,
            "omit_id_token": omit_id_token,
        }

    @staticmethod
    def other_key() -> rsa.RSAPrivateKey:
        return _new_key()

    def _jwks(self) -> dict[str, Any]:
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
        jwk.update({"kid": self.kid, "use": "sig", "alg": "RS256"})
        return {"keys": [jwk]}

    def _token(self, provider: str, request: httpx2.Request) -> httpx2.Response:
        pending = self._pending.pop(provider, None)
        if pending is None:
            return httpx2.Response(400, json={"error": "invalid_grant"})
        form = parse_qs(request.content.decode())
        verifier = form.get("code_verifier", [""])[0]
        digest = hashlib.sha256(verifier.encode()).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        if challenge != pending["code_challenge"]:
            return httpx2.Response(
                400, json={"error": "invalid_grant", "error_description": "pkce"}
            )
        body: dict[str, Any] = {"access_token": "at", "token_type": "Bearer", "expires_in": 3600}
        if not pending["omit_id_token"]:
            body["id_token"] = jwt.encode(
                pending["claims"], pending["key"], algorithm="RS256", headers={"kid": self.kid}
            )
        return httpx2.Response(200, json=body)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        ms_base = f"{MICROSOFT_AUTHORITY}/{self.microsoft_tenant}"
        routes = {
            GOOGLE_DISCOVERY_URL: lambda: httpx2.Response(200, json=GOOGLE_METADATA),
            GOOGLE_METADATA["jwks_uri"]: lambda: httpx2.Response(200, json=self._jwks()),
            GOOGLE_METADATA["token_endpoint"]: lambda: self._token("google", request),
            f"{ms_base}/v2.0/.well-known/openid-configuration": lambda: httpx2.Response(
                200, json=microsoft_metadata(self.microsoft_tenant)
            ),
            f"{ms_base}/discovery/v2.0/keys": lambda: httpx2.Response(200, json=self._jwks()),
            f"{ms_base}/oauth2/v2.0/token": lambda: self._token("microsoft", request),
        }
        handler = routes.get(url)
        return handler() if handler else httpx2.Response(404)
