"""POST /api/chat with fake encoders and a fake LLM against real Postgres, Redis and OpenSearch."""

import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from opensearchpy import OpenSearch

from app.clients.llm import FakeLLM
from app.rag.embeddings import FakeDenseEncoder, FakeSparseEncoder
from app.rag.retrieval import build_hybrid_query

PASSWORD = "long enough pw"
INDEX = os.environ["OPENSEARCH_INDEX"]

REFUND = "Refund policy: customers can request a refund within 30 days of purchase."
SHIPPING = "Shipping policy: orders ship within 2 business days from our warehouse."


def sign_in(client: TestClient, email: str) -> uuid.UUID:
    client.cookies.clear()
    client.post("/api/auth/register", json={"email": email, "password": PASSWORD})
    assert client.post("/api/auth/login", json={"email": email, "password": PASSWORD}).is_success
    return uuid.UUID(client.get("/api/auth/me").json()["id"])


@pytest.fixture
def search(client: TestClient):
    s = OpenSearch(hosts=[os.environ["OPENSEARCH_URL"]], timeout=10)
    yield s
    s.close()


def index_chunks(
    search: OpenSearch,
    owner: uuid.UUID,
    filename: str,
    texts: list[str],
    document_id: str | None = None,
) -> str:
    """Index fake-encoded chunks the way the worker does; returns the document id."""
    dense, sparse = FakeDenseEncoder(int(os.environ["DENSE_DIM"])), FakeSparseEncoder()
    document_id = document_id or str(uuid.uuid4())
    for i, text in enumerate(texts):
        search.index(
            index=INDEX,
            id=f"{document_id}:{i}",
            body={
                "document_id": document_id,
                "owner_id": str(owner),
                "filename": filename,
                "chunk_index": i,
                "page_from": i + 1,
                "page_to": i + 1,
                "token_count": 20,
                "headings": ["Policies"],
                "text": text,
                "context_text": f"Policies\n\n{text}",
                "dense_embedding": dense.encode_documents([f"Policies\n\n{text}"])[0],
                "sparse_embedding": sparse.encode_documents([f"Policies\n\n{text}"])[0],
            },
        )
    search.indices.refresh(index=INDEX)
    return document_id


def ask(client: TestClient, question: str, **extra):
    return client.post("/api/chat", json={"question": question, **extra})


def test_answer_with_citations(client: TestClient, search: OpenSearch, fake_llm: FakeLLM) -> None:
    owner = sign_in(client, "a@example.org")
    doc_id = index_chunks(search, owner, "policies.pdf", [REFUND, SHIPPING])

    response = ask(client, "How many days do customers have to request a refund?")
    assert response.status_code == 200
    body = response.json()
    assert body["no_answer"] is False
    assert body["reranked"] is False
    assert fake_llm.calls == 1
    assert body["citations"], body
    first = body["citations"][0]
    assert first["number"] == 1
    assert first["document_id"] == doc_id
    assert first["filename"] == "policies.pdf"
    assert first["page_from"] == 1 and first["page_to"] == 1  # the refund chunk ranks first
    assert "refund" in first["snippet"].lower()
    assert set(body["timings"]) == {"encode", "search", "generation"}
    assert body["debug"] is None


def test_no_documents_gives_no_answer_without_llm_call(
    client: TestClient, fake_llm: FakeLLM
) -> None:
    sign_in(client, "empty@example.org")
    body = ask(client, "What is the refund policy?").json()
    assert body["no_answer"] is True
    assert body["answer"].startswith("I couldn't find")
    assert body["citations"] == []
    assert fake_llm.calls == 0


def test_unrelated_question_gives_no_answer_without_llm_call(
    client: TestClient, search: OpenSearch, fake_llm: FakeLLM
) -> None:
    owner = sign_in(client, "a@example.org")
    index_chunks(search, owner, "policies.pdf", [REFUND, SHIPPING])
    body = ask(client, "Who painted the Mona Lisa?").json()
    assert body["no_answer"] is True
    assert fake_llm.calls == 0


def test_user_b_cannot_retrieve_user_a_chunks(
    client: TestClient, search: OpenSearch, fake_llm: FakeLLM
) -> None:
    owner_a = sign_in(client, "a@example.org")
    index_chunks(search, owner_a, "a-policies.pdf", [REFUND])

    owner_b = sign_in(client, "b@example.org")
    body = ask(client, "How many days do customers have to request a refund?").json()
    assert body["no_answer"] is True
    assert body["citations"] == []
    assert fake_llm.calls == 0

    # With chunks of their own, B still only ever sees B's.
    b_doc = index_chunks(search, owner_b, "b-notes.pdf", [REFUND])
    body = ask(client, "How many days do customers have to request a refund?").json()
    assert {c["document_id"] for c in body["citations"]} == {b_doc}


def upload(client: TestClient, filename: str, text: str) -> str:
    """Create the caller's document row (the fake job queue never processes it)."""
    response = client.post(
        "/api/documents", files={"file": (filename, text.encode(), "text/plain")}
    )
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_question_scoped_to_one_document(
    client: TestClient, search: OpenSearch, fake_llm: FakeLLM
) -> None:
    owner = sign_in(client, "a@example.org")
    refunds = index_chunks(
        search, owner, "refunds.txt", [REFUND], upload(client, "refunds.txt", REFUND)
    )
    shipping = index_chunks(
        search, owner, "shipping.txt", [SHIPPING], upload(client, "shipping.txt", SHIPPING)
    )
    question = "How many days do customers have to request a refund?"

    everything = ask(client, question).json()
    assert refunds in {c["document_id"] for c in everything["citations"]}

    scoped = ask(client, question, document_id=shipping).json()
    assert {c["document_id"] for c in scoped["citations"]} <= {shipping}
    assert refunds not in json.dumps(scoped)


def test_scoping_to_another_users_document_is_404(client: TestClient, search: OpenSearch) -> None:
    owner_a = sign_in(client, "a@example.org")
    a_doc = index_chunks(search, owner_a, "a.txt", [REFUND], upload(client, "a.txt", REFUND))

    sign_in(client, "b@example.org")
    for document_id in (a_doc, str(uuid.uuid4())):
        response = ask(client, "What is the refund policy?", document_id=document_id)
        assert response.status_code == 404
        assert response.json()["detail"] == "Document not found"


def test_hybrid_query_returns_only_the_callers_chunks(
    client: TestClient, search: OpenSearch
) -> None:
    owner_a, owner_b = uuid.uuid4(), uuid.uuid4()
    a_doc = index_chunks(search, owner_a, "a.pdf", [REFUND, SHIPPING])
    b_doc = index_chunks(search, owner_b, "b.pdf", [REFUND, SHIPPING])  # identical text
    dense, sparse = FakeDenseEncoder(int(os.environ["DENSE_DIM"])), FakeSparseEncoder()
    question = "refund within 30 days"
    body = build_hybrid_query(
        dense.encode_query(question), sparse.encode_query(question), owner_a, size=10, candidates=30
    )
    hits = search.search(
        index=INDEX, body=body, params={"search_pipeline": os.environ["OPENSEARCH_PIPELINE"]}
    )["hits"]["hits"]
    assert {h["_source"]["document_id"] for h in hits} == {a_doc}
    assert b_doc not in {h["_source"]["document_id"] for h in hits}
    pipeline = search.transport.perform_request(
        "GET", f"/_search/pipeline/{os.environ['OPENSEARCH_PIPELINE']}"
    )
    assert os.environ["OPENSEARCH_PIPELINE"] in pipeline


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_streaming_sends_tokens_then_done(
    client: TestClient, search: OpenSearch, fake_llm: FakeLLM
) -> None:
    owner = sign_in(client, "a@example.org")
    index_chunks(search, owner, "policies.pdf", [REFUND, SHIPPING])
    with client.stream(
        "POST", "/api/chat", json={"question": "refund days?", "stream": True}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-request-id"]
        events = parse_sse(response.read().decode())
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "done" and kinds.count("token") > 1
    streamed = "".join(data["text"] for kind, data in events if kind == "token").strip()
    done = events[-1][1]
    assert done["answer"] == streamed
    assert done["citations"] and done["reranked"] is False


def test_streaming_no_answer(client: TestClient, fake_llm: FakeLLM) -> None:
    sign_in(client, "empty@example.org")
    with client.stream("POST", "/api/chat", json={"question": "x?", "stream": True}) as response:
        events = parse_sse(response.read().decode())
    assert [k for k, _ in events] == ["token", "done"]
    assert events[1][1]["no_answer"] is True
    assert fake_llm.calls == 0


def test_debug_reports_dense_and_sparse_ranks(client: TestClient, search: OpenSearch) -> None:
    owner = sign_in(client, "a@example.org")
    index_chunks(search, owner, "policies.pdf", [REFUND, SHIPPING])
    body = ask(client, "refund days", debug=True).json()
    assert body["debug"]
    top = body["debug"][0]
    assert top["number"] == 1
    assert top["filename"] == "policies.pdf" and top["page_from"] == 1
    assert top["dense_rank"] == 1 and top["sparse_rank"] == 1
    assert top["text"] == REFUND


def test_llm_failure_is_502(client: TestClient, search: OpenSearch, fake_llm: FakeLLM) -> None:
    from app.clients.llm import LLMError

    owner = sign_in(client, "a@example.org")
    index_chunks(search, owner, "policies.pdf", [REFUND])

    async def broken(*_args):
        raise LLMError("down")

    fake_llm.generate = broken  # type: ignore[method-assign]
    response = ask(client, "refund days?")
    assert response.status_code == 502
    assert response.json()["detail"] == "The language model is unavailable"


def test_models_loading_is_503(client: TestClient) -> None:
    sign_in(client, "a@example.org")
    client.app.state.encoders = None
    assert ask(client, "anything").status_code == 503


def test_chat_requires_sign_in_and_validates(client: TestClient) -> None:
    assert ask(client, "hello").status_code == 401
    sign_in(client, "a@example.org")
    assert ask(client, "").status_code == 422
    assert ask(client, "x" * 2001).status_code == 422


def test_file_endpoint_serves_owner_only(client: TestClient) -> None:
    sign_in(client, "a@example.org")
    pdf = b"%PDF-1.4 fake"
    doc = client.post("/api/documents", files={"file": ("r.pdf", pdf, "application/pdf")}).json()
    md = client.post("/api/documents", files={"file": ("n.md", b"# hi", "text/markdown")}).json()

    response = client.get(f"/api/documents/{doc['id']}/file")
    assert response.status_code == 200 and response.content == pdf
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline;")
    assert response.headers["content-security-policy"] == "sandbox"
    assert (
        client.get(f"/api/documents/{md['id']}/file")
        .headers["content-disposition"]
        .startswith("attachment;")
    )

    sign_in(client, "b@example.org")
    assert client.get(f"/api/documents/{doc['id']}/file").status_code == 404
