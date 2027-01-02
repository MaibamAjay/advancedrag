"""A tiny API client for the eval and end-to-end scripts (standard library only)."""

import http.cookiejar
import json
import mimetypes
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


class ApiError(RuntimeError):
    def __init__(self, status: int, body: str, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.retry_after = retry_after  # seconds, with a 429


class Client:
    def __init__(self, base_url: str, timeout_s: float = 180.0) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"base URL must be http(s): {base_url!r}")
        self.api = base_url.rstrip("/") + "/api"
        self.timeout_s = timeout_s
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        )

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        data: bytes | None = None,
        content_type: str | None = None,
    ) -> Any:
        if body is not None:
            data, content_type = json.dumps(body).encode(), "application/json"
        # Scheme checked in __init__: only http(s) URLs are ever opened.
        req = urllib.request.Request(self.api + path, data=data, method=method)  # noqa: S310
        if content_type:
            req.add_header("Content-Type", content_type)
        try:
            with self.opener.open(req, timeout=self.timeout_s) as response:  # noqa: S310
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise ApiError(
                exc.code, exc.read().decode(errors="replace"), exc.headers.get("Retry-After")
            ) from None
        return json.loads(raw) if raw else None

    # --- auth -----------------------------------------------------------------------

    def sign_in(self, email: str, password: str) -> None:
        """Register if needed, then log in (sets the session cookie)."""
        try:
            self.request("POST", "/auth/register", {"email": email, "password": password})
        except ApiError as exc:
            if exc.status != 409:  # 409: the account already exists
                raise
        self.request("POST", "/auth/login", {"email": email, "password": password})

    # --- documents ------------------------------------------------------------------

    def documents(self) -> list[dict[str, Any]]:
        return self.request("GET", "/documents")["documents"]

    def upload(self, path: Path) -> dict[str, Any]:
        boundary = uuid.uuid4().hex
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = (
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode()
            + path.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        content_type = f"multipart/form-data; boundary={boundary}"
        return self.request("POST", "/documents", data=data, content_type=content_type)

    def ensure_uploaded(self, path: Path) -> dict[str, Any]:
        """Upload `path` unless a document with that filename already exists."""
        for doc in self.documents():
            if doc["filename"] == path.name and doc["status"] != "failed":
                return doc
        return self.upload(path)

    def wait_ready(self, document_id: str, timeout_s: float = 900.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            doc = self.request("GET", f"/documents/{document_id}")
            if doc["status"] == "ready":
                return doc
            if doc["status"] == "failed":
                raise RuntimeError(f"{doc['filename']} failed: {doc['error']}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"{doc['filename']} still {doc['status']} after {timeout_s}s")
            time.sleep(2)

    # --- chat -------------------------------------------------------------------------

    def ask(self, question: str, debug: bool = False) -> dict[str, Any]:
        return self.request("POST", "/chat", {"question": question, "debug": debug})
