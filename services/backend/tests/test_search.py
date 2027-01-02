"""The search index.

- The contract: what retrieval relies on. Runs on the fake index, and with `-m pinecone` on a
  temporary index in a real Pinecone account (PINECONE_API_KEY in the environment or .env).
- The requests the Pinecone SDK sends, checked against a local HTTP server.
"""

import asyncio
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pinecone import ApiError, Pinecone

import app.search.pinecone_store as pinecone_store
import app.search.setup as setup
from app.config import CommonSettings, get_common_settings
from app.rag.embeddings import FakeDenseEncoder, FakeSparseEncoder
from app.rag.retrieval import best_dense_similarity, hybrid_search, query_ranks
from app.search.base import (
    CHUNKS,
    TOPICS,
    Rrf,
    SearchWriter,
    all_of,
    owner_filter,
    to_sparse_values,
)
from app.search.client import open_store, open_writer
from app.search.pinecone_store import PineconeStore, PineconeWriter, make_client
from tests.conftest import _dotenv_value

DIM = 256
RRF = Rrf(window=30, rank_constant=60)
TEXTS = [
    "Customers can request a refund within 30 days of purchase.",
    "Orders ship within 2 business days from our warehouse.",
    "The office is closed on public holidays.",
]


@pytest.fixture(params=["fake", pytest.param("pinecone", marks=pytest.mark.pinecone)])
def settings(request: pytest.FixtureRequest) -> Iterator[CommonSettings]:
    base = get_common_settings()
    if request.param == "fake":
        request.getfixturevalue("clean_redis")
        yield base
        return
    key = os.environ.get("PINECONE_API_KEY") or _dotenv_value("PINECONE_API_KEY")
    if not key:
        pytest.skip("PINECONE_API_KEY is not set")
    real = CommonSettings(  # type: ignore[call-arg]
        search_provider="pinecone",
        pinecone_api_key=key,
        pinecone_index=f"rag-test-{uuid.uuid4().hex[:8]}",
        dense_dim=DIM,
    )
    try:
        setup.ensure_search(real)
        setup.ensure_search(real)  # idempotent
        yield real
    finally:
        with make_client(real) as client:
            if client.indexes.exists(real.pinecone_index):
                client.indexes.delete(real.pinecone_index)


def chunk_rows(owner: uuid.UUID, texts: list[str]) -> list[dict]:
    dense, sparse = FakeDenseEncoder(DIM), FakeSparseEncoder()
    return [
        {
            "owner_id": str(owner),
            "filename": "a.pdf",
            "page_from": None,
            "page_to": 2,
            "headings": ["H"],
            "text": text,
            "dense_embedding": dense.encode_documents([text])[0],
            "sparse_embedding": sparse.encode_documents([text])[0],
        }
        for text in texts
    ]


def eventually_empty(writer: SearchWriter, namespace: str, document_id: uuid.UUID) -> bool:
    for _ in range(60):
        if not writer.fetch_rows(namespace, document_id, 10, ()):
            return True
        time.sleep(1)
    return False


def test_index_contract(settings: CommonSettings) -> None:
    writer = open_writer(settings)
    dense, sparse = FakeDenseEncoder(DIM), FakeSparseEncoder()
    owner_a, owner_b, doc_a, doc_a2, doc_b = (uuid.uuid4() for _ in range(5))
    question = "refund within 30 days"
    vector, tokens = dense.encode_query(question), sparse.encode_query(question)

    async def before() -> None:
        store = await open_store(settings)
        await store.ready()
        assert await best_dense_similarity(store, vector, owner_a) is None  # no namespace yet
        await store.delete_document(doc_a, owner_a)
        await store.close()

    asyncio.run(before())
    writer.delete(CHUNKS, doc_a)

    # A shorter version replaces a longer one.
    writer.replace(CHUNKS, doc_a, chunk_rows(owner_a, ["old text"] * 5))
    writer.replace(CHUNKS, doc_a, chunk_rows(owner_a, TEXTS))
    writer.replace(CHUNKS, doc_a2, chunk_rows(owner_a, [TEXTS[2]]))
    writer.replace(CHUNKS, doc_b, chunk_rows(owner_b, TEXTS))  # the same text, another user
    stored = writer.fetch_rows(CHUNKS, doc_a, 10, ["text"])
    assert [h.fields["text"] for h in stored] == TEXTS
    assert [h.id for h in stored] == [f"{doc_a}:{i}" for i in range(3)]

    topic = {"owner_id": str(owner_a), "dense_embedding": vector}  # no sparse vector
    writer.replace(TOPICS, doc_a, [{**topic, "kind": "question"}, {**topic, "kind": "overview"}])

    async def check() -> None:
        store = await open_store(settings)
        hits = await hybrid_search(store, [(vector, tokens)], owner_a, size=10, rrf=RRF)
        assert {h.document_id for h in hits} == {str(doc_a), str(doc_a2)}
        best = hits[0]
        assert best.text == TEXTS[0] and best.headings == ("H",)
        assert (best.chunk_index, best.page_from, best.page_to) == (0, None, 2)
        rewritten = [(vector, tokens), (vector, {})]
        scoped = await hybrid_search(
            store, rewritten, owner_a, size=10, rrf=RRF, document_id=doc_a2
        )
        assert {h.document_id for h in scoped} == {str(doc_a2)}
        other = await hybrid_search(
            store, [(vector, tokens)], owner_b, size=10, rrf=RRF, document_id=doc_a
        )
        assert other == []

        # The no-answer guard and the topical guardrail need the plain cosine similarity.
        similarity = await best_dense_similarity(store, vector, owner_a)
        expected = sum(a * b for a, b in zip(vector, dense.encode_query(TEXTS[0]), strict=True))
        assert similarity == pytest.approx(expected, abs=0.01)
        assert (await query_ranks(store, vector, owner_a, 30))[f"{doc_a}:0"] == 1
        assert (await query_ranks(store, tokens, owner_a, 30))[f"{doc_a}:0"] == 1
        assert await query_ranks(store, {}, owner_a, 30) == {}

        where = all_of(owner_filter(owner_a), {"kind": {"$in": ["overview"]}})
        (found,) = await store.search(TOPICS, [vector], where, 5, ["kind"])
        assert found.fields["kind"] == "overview"
        assert len(await store.fetch(TOPICS, where, ["kind"])) == 1

        await store.delete_document(doc_a2, owner_b)  # not the owner: nothing happens
        await store.delete_document(doc_a, owner_a)
        await store.close()

    asyncio.run(check())
    assert eventually_empty(writer, CHUNKS, doc_a) and eventually_empty(writer, TOPICS, doc_a)
    assert len(writer.fetch_rows(CHUNKS, doc_a2, 10, ())) == 1
    assert len(writer.fetch_rows(CHUNKS, doc_b, 10, ())) == 3
    writer.close()


def test_sparse_values_are_hashed_and_limited() -> None:
    values = to_sparse_values({f"token{i}": float(i + 1) for i in range(3000)})
    assert len(values["indices"]) == len(set(values["indices"])) <= 2048
    assert min(values["values"]) > 900  # the heaviest are kept
    assert all(0 <= i < 2**32 for i in values["indices"])
    assert to_sparse_values({"refund": 1.5}) == to_sparse_values({"refund": 1.5})


# --- requests to Pinecone -------------------------------------------------------------


@dataclass
class Server:
    host: str
    requests: list[tuple[str, dict]]
    replies: list[tuple[int, dict]]


@pytest.fixture
def server() -> Iterator[Server]:
    """Records each request and answers with the next prepared reply."""
    state = Server("", [], [])

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state.requests.append((f"{self.command} {self.path}", json.loads(body or b"{}")))
            status, reply = state.replies.pop(0)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_DELETE = _answer  # noqa: N815

        def log_message(self, *_: object) -> None:
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.host = f"http://127.0.0.1:{http.server_port}"
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield state
    http.shutdown()
    http.server_close()


@pytest.fixture
def pinecone_settings() -> CommonSettings:
    return CommonSettings(  # type: ignore[call-arg]
        search_provider="pinecone", pinecone_api_key="test-key", dense_dim=2
    )


NOT_FOUND = (404, {"error": {"code": "NOT_FOUND", "message": "no namespace"}, "status": 404})


async def test_hybrid_request(server: Server, pinecone_settings: CommonSettings) -> None:
    owner, doc = uuid.uuid4(), uuid.uuid4()
    match = {"_id": f"{doc}:0", "_score": 0.03, "document_id": str(doc), "filename": "a.pdf"}
    match |= {"position": 0.0, "text": "t"}
    usage = {"read_units": 1}
    server.replies = [(200, {"matches": [match], "namespace": CHUNKS, "usage": usage}), NOT_FOUND]
    store = await PineconeStore(pinecone_settings, server.host).open()
    (hit,) = await hybrid_search(
        store, [([0.6, 0.8], {"refund": 1.2})], owner, size=6, rrf=RRF, document_id=doc
    )
    assert (hit.chunk_id, hit.score, hit.chunk_index) == (f"{doc}:0", 0.03, 0)
    assert await best_dense_similarity(store, [0.6, 0.8], owner) is None
    await store.close()

    path, body = server.requests[0]
    assert path.startswith("POST ") and f"/{CHUNKS}/" in path and path.endswith("/search")
    dense, sparse = body["score_by"]
    assert dense["type"] == "dense_vector" and dense["values"] == [0.6, 0.8]
    assert sparse["type"] == "sparse_vector"
    assert sparse["sparse_values"] == to_sparse_values({"refund": 1.2})
    assert body["fusion"] == {"type": "rrf", "window": 30, "rank_constant": 60}
    assert body["top_k"] == 6 and "dense_embedding" not in body["include_fields"]
    assert body["filter"] == {
        "$and": [{"owner_id": {"$eq": str(owner)}}, {"document_id": {"$eq": str(doc)}}]
    }
    assert "fusion" not in server.requests[1][1]


def test_replace_upserts_then_removes_the_rest_and_waits(
    server: Server, pinecone_settings: CommonSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pinecone_store, "VISIBLE_POLL_S", 0)
    doc = uuid.uuid4()

    def fetched(*positions: int) -> tuple[int, dict]:
        documents = {f"{doc}:{i}": {"_id": f"{doc}:{i}", "position": i} for i in positions}
        return 200, {"documents": documents, "namespace": CHUNKS, "usage": {"read_units": 1}}

    server.replies = [(200, {"upserted_count": 2}), (200, {}), fetched(0), fetched(1, 0)]
    writer = PineconeWriter(pinecone_settings, server.host)
    row = {"owner_id": "o", "page_from": None, "dense_embedding": [0.6, 0.8]}
    writer.replace(CHUNKS, doc, [row | {"sparse_embedding": {"a": 1.0}}, row])
    writer.close()

    upsert, delete, *fetches = [body for _, body in server.requests]
    first, second = upsert["documents"]
    assert first["_id"] == f"{doc}:0" and first["position"] == 0
    assert first["sparse_embedding"] == to_sparse_values({"a": 1.0})
    assert "page_from" not in first and "sparse_embedding" not in second
    assert delete["filter"] == {
        "$and": [{"document_id": {"$eq": str(doc)}}, {"position": {"$gte": 2}}]
    }
    # By id, because a fetch by filter lags. The first one did not show every row yet.
    assert [f["ids"] for f in fetches] == [[f"{doc}:0", f"{doc}:1"]] * 2


def test_rejected_upsert_raises(server: Server, pinecone_settings: CommonSettings) -> None:
    server.replies = [(400, {"error": {"code": "INVALID_ARGUMENT", "message": "x"}, "status": 400})]
    writer = PineconeWriter(pinecone_settings, server.host)
    with pytest.raises(ApiError):
        writer.replace(CHUNKS, uuid.uuid4(), [{"dense_embedding": [0.6, 0.8]}])
    writer.close()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"dense_embedding": {"type": "dense_vector", "dimension": 2, "metric": "cosine"}}, "not"),
        (
            {
                "dense_embedding": {"type": "dense_vector", "dimension": 3, "metric": "cosine"},
                "sparse_embedding": {"type": "sparse_vector"},
            },
            "dense dimension 3",
        ),
    ],
)
def test_index_that_does_not_fit_refuses_to_start(
    server: Server,
    pinecone_settings: CommonSettings,
    monkeypatch: pytest.MonkeyPatch,
    fields: dict,
    message: str,
) -> None:
    index = {
        "name": "advancedrag",
        "host": "x.pinecone.io",
        "status": {"ready": True, "state": "Ready"},
        "schema": {"fields": fields},
        "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
        "deletion_protection": "disabled",
    }
    server.replies = [(200, index), (200, index)]
    monkeypatch.setattr(setup, "make_client", lambda _: Pinecone(api_key="k", host=server.host))
    with pytest.raises(setup.SearchSetupError, match=message):
        setup.ensure_search(pinecone_settings)
