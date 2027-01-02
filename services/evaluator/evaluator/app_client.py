"""The app's HTTP API, used as the eval user (the evaluator imports no backend code)."""

import logging
import mimetypes
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

SESSION_COOKIE = "session"  # app.auth.tokens
MAX_WAIT_S = 3600  # the longest per-user limit is per hour


class AppError(RuntimeError):
    def __init__(self, status: int, body: str, retry_after_s: int | None = None) -> None:
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.retry_after_s = retry_after_s  # with a 429


class AppClient:
    def __init__(
        self,
        app_url: str,
        timeout_s: float = 180.0,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.http = httpx.Client(
            base_url=app_url.rstrip("/") + "/api", timeout=timeout_s, transport=transport
        )
        self.sleep = sleep

    def close(self) -> None:
        self.http.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        response = self.http.request(method, path, **kwargs)
        if response.status_code >= 400:
            retry_after = response.headers.get("Retry-After", "")
            raise AppError(
                response.status_code,
                response.text,
                int(retry_after) if retry_after.isdigit() else None,
            )
        return response

    def sign_in(self, email: str, password: str) -> None:
        """Register if needed, then log in.

        The session cookie is sent as a header: in production it is marked Secure, and
        this client talks plain HTTP to the backend on the private network.
        """
        credentials = {"email": email, "password": password}
        try:
            self._request("POST", "/auth/register", json=credentials)
        except AppError as exc:
            if exc.status != 409:  # 409: the account already exists
                raise
        response = self._request("POST", "/auth/login", json=credentials)
        token = response.cookies.get(SESSION_COOKIE)
        if not token:
            raise AppError(response.status_code, "login returned no session cookie")
        self.http.headers["Cookie"] = f"{SESSION_COOKIE}={token}"

    def ensure_documents(
        self, folder: Path, names: tuple[str, ...], timeout_s: float = 900
    ) -> None:
        """Upload each document once (by filename), then wait until all are ready."""
        existing = {
            d["filename"]: d
            for d in self._request("GET", "/documents").json()["documents"]
            if d["status"] != "failed"
        }
        ids = []
        for name in names:
            doc = existing.get(name)
            if doc is None:
                path = folder / name
                mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
                files = {"file": (name, path.read_bytes(), mime)}
                doc = self._request("POST", "/documents", files=files).json()
            ids.append(doc["id"])
        deadline = time.monotonic() + timeout_s
        for doc_id in ids:
            while True:
                doc = self._request("GET", f"/documents/{doc_id}").json()
                if doc["status"] == "ready":
                    break
                if doc["status"] == "failed":
                    raise RuntimeError(f"{doc['filename']} failed to process: {doc['error']}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{doc['filename']} is still {doc['status']}")
                time.sleep(2)

    def ask(self, question: str) -> dict[str, Any]:
        """Debug mode: the response includes the retrieved chunks with their text.

        The app's usage limits apply to the eval user too: wait for those per minute and hour. The
        daily one is raised as an AppError.
        """
        while True:
            try:
                return self._request(
                    "POST", "/chat", json={"question": question, "debug": True}
                ).json()
            except AppError as exc:
                if exc.status != 429 or not 0 < (exc.retry_after_s or 0) <= MAX_WAIT_S:
                    raise
                logger.info("app usage limit reached; waiting %d s", exc.retry_after_s)
                self.sleep(exc.retry_after_s)
