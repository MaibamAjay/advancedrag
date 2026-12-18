"""Upload, list, get, delete: validation, ownership, queueing (real Postgres, OpenSearch, Redis)."""

import hashlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeJobQueue

PASSWORD = "long enough pw"


def sign_up(client: TestClient, email: str) -> None:
    client.cookies.clear()
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    assert client.post("/api/auth/login", json={"email": email, "password": PASSWORD}).is_success


def upload(client: TestClient, name: str, content: bytes, content_type: str = "text/plain"):
    return client.post("/api/documents", files={"file": (name, content, content_type)})


def storage_path(key: str) -> Path:
    return Path(os.environ["STORAGE_DIR"], *key.split("/"))


def test_upload_returns_202_queues_job_and_stores_file(
    client: TestClient, job_queue: FakeJobQueue
) -> None:
    sign_up(client, "u1@example.org")
    content = b"# Notes\n\nHello there."
    response = upload(client, "notes.md", content, "application/octet-stream")
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["filename"] == "notes.md"
    assert body["content_type"] == "text/markdown"  # from the extension, not the client
    assert body["size_bytes"] == len(content)

    assert [str(d) for d, _ in job_queue.enqueued] == [body["id"]]
    assert job_queue.enqueued[0][1] == response.headers["x-request-id"]  # request id travels along

    listed = client.get("/api/documents").json()["documents"]
    assert [d["id"] for d in listed] == [body["id"]]
    assert client.get(f"/api/documents/{body['id']}").json()["status"] == "queued"


def test_unsupported_type_is_415(client: TestClient, job_queue: FakeJobQueue) -> None:
    sign_up(client, "u1@example.org")
    response = upload(client, "virus.exe", b"MZ...")
    assert response.status_code == 415
    assert ".pdf" in response.json()["detail"]
    assert job_queue.enqueued == []


def test_empty_file_is_400(client: TestClient) -> None:
    sign_up(client, "u1@example.org")
    assert upload(client, "empty.txt", b"").status_code == 400


def test_too_large_file_is_413(client: TestClient) -> None:
    sign_up(client, "u1@example.org")
    client.app.state.settings = client.app.state.settings.model_copy(update={"max_upload_mb": 1})
    response = upload(client, "big.txt", b"x" * (1024 * 1024 + 10))
    assert response.status_code == 413


def test_reupload_of_same_file_is_409_but_another_user_may_upload_it(client: TestClient) -> None:
    sign_up(client, "u1@example.org")
    assert upload(client, "a.txt", b"same bytes").status_code == 202
    duplicate = upload(client, "renamed.txt", b"same bytes")
    assert duplicate.status_code == 409

    sign_up(client, "u2@example.org")
    assert upload(client, "a.txt", b"same bytes").status_code == 202


def test_other_users_document_is_404_everywhere(client: TestClient) -> None:
    sign_up(client, "owner@example.org")
    doc_id = upload(client, "private.txt", b"secret plans").json()["id"]

    sign_up(client, "intruder@example.org")
    assert client.get("/api/documents").json() == {"documents": []}
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404

    sign_up(client, "owner@example.org")
    assert client.get(f"/api/documents/{doc_id}").status_code == 200


def test_delete_removes_row_file_and_chunks(client: TestClient) -> None:
    sign_up(client, "u1@example.org")
    content = b"delete me"
    body = upload(client, "gone.txt", content).json()
    user_id = client.get("/api/auth/me").json()["id"]
    path = storage_path(f"{user_id}/{body['id']}.txt")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashlib.sha256(content).hexdigest()

    search = client.app.state.opensearch_sync
    index = os.environ["OPENSEARCH_INDEX"]
    for i in range(2):
        search.index(
            index=index,
            id=f"{body['id']}:{i}",
            body={"document_id": body["id"], "owner_id": user_id, "text": "t"},
            refresh=True,
        )

    assert client.delete(f"/api/documents/{body['id']}").status_code == 204
    assert client.get(f"/api/documents/{body['id']}").status_code == 404
    assert not path.exists()
    count = search.count(index=index, body={"query": {"term": {"document_id": body["id"]}}})
    assert count["count"] == 0


def test_queue_failure_marks_document_failed_and_returns_503(
    client: TestClient, job_queue: FakeJobQueue
) -> None:
    sign_up(client, "u1@example.org")
    job_queue.fail = True
    response = upload(client, "a.txt", b"hello")
    assert response.status_code == 503
    doc = client.get("/api/documents").json()["documents"][0]
    assert doc["status"] == "failed"
    assert "upload it again" in doc["error"]


def test_documents_require_sign_in(client: TestClient) -> None:
    assert client.get("/api/documents").status_code == 401
    assert upload(client, "a.txt", b"x").status_code == 401


@pytest.fixture(autouse=True)
def _sync_search(client: TestClient):
    """A blocking OpenSearch client for assertions (the app's own client is async)."""
    from opensearchpy import OpenSearch

    search = OpenSearch(hosts=[os.environ["OPENSEARCH_URL"]], timeout=10)
    client.app.state.opensearch_sync = search
    yield
    search.close()
