"""The worker pipeline end to end: Docling conversion, chunking, fake encoders, real Postgres and
OpenSearch. Markdown and HTML need no Docling models, so these tests stay fast."""

import asyncio
import os
import uuid
from collections.abc import Iterator
from io import BytesIO

import pytest
from opensearchpy import OpenSearch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import WorkerSettings
from app.db.models import Document, User
from app.rag.chunking import ApproxTokenCounter
from app.rag.embeddings import load_encoders
from app.rag.parsing import make_converter
from app.rag.redaction import DocumentRedactor
from app.search.client import make_async_client
from app.search.setup import ensure_search
from app.storage.base import LocalStorage
from app.worker.ingest import Resources, ingest
from app.worker.tasks import ingest_document

LONG_SECTION = "\n\n".join(
    f"Paragraph {i} explains the refund policy in detail. " + "Refunds are processed quickly. " * 12
    for i in range(30)
)
MARKDOWN = f"""# Handbook

## Refunds

{LONG_SECTION}

## Prices

| Plan | Monthly price | Notes |
| --- | --- | --- |
""" + "\n".join(f"| Plan {i} | {i * 10} USD | Includes feature set number {i} |" for i in range(80))


@pytest.fixture
def resources(
    clean_db: None, clean_search: None, tmp_path, redactor: DocumentRedactor
) -> Iterator[Resources]:
    settings = WorkerSettings(storage_dir=str(tmp_path), chunk_max_tokens=128, docling_ocr=False)

    async def setup() -> None:
        client = make_async_client(settings)
        await ensure_search(client, settings)
        await client.close()

    asyncio.run(setup())
    engine = create_engine(settings.database_url)
    search = OpenSearch(hosts=[settings.opensearch_url], timeout=30)
    yield Resources(
        settings=settings,
        sessions=sessionmaker(engine, expire_on_commit=False),
        search=search,
        storage=LocalStorage(tmp_path),
        converter=make_converter(ocr=False),
        tokenizer=ApproxTokenCounter(),
        encoders=load_encoders(settings),
        redactor=redactor,
    )
    search.close()
    engine.dispose()


def add_document(r: Resources, filename: str, content: bytes) -> uuid.UUID:
    with r.sessions() as session:
        user = User(email=f"{uuid.uuid4().hex[:8]}@example.org")
        session.add(user)
        session.flush()
        doc = Document(
            owner_id=user.id,
            filename=filename,
            content_type="text/markdown",
            size_bytes=len(content),
            storage_key=f"{user.id}/{uuid.uuid4()}{os.path.splitext(filename)[1]}",
            sha256=uuid.uuid4().hex,
        )
        session.add(doc)
        session.commit()
        r.storage.save(doc.storage_key, BytesIO(content))
        return doc.id


def indexed_chunks(r: Resources, document_id: uuid.UUID) -> list[dict]:
    hits = r.search.search(
        index=r.settings.opensearch_index,
        body={"size": 1000, "query": {"term": {"document_id": str(document_id)}}},
    )["hits"]["hits"]
    return sorted((h["_source"] | {"_id": h["_id"]} for h in hits), key=lambda s: s["chunk_index"])


def row(r: Resources, document_id: uuid.UUID) -> Document:
    with r.sessions() as session:
        doc = session.get(Document, document_id)
        assert doc is not None
        return doc


def test_ingest_markdown_indexes_chunks_and_marks_ready(resources: Resources) -> None:
    doc_id = add_document(resources, "handbook.md", MARKDOWN.encode())
    result = ingest(doc_id, resources)
    assert result is not None

    doc = row(resources, doc_id)
    assert doc.status == "ready"
    assert doc.error is None
    assert doc.chunk_count == result.chunk_count

    chunks = indexed_chunks(resources, doc_id)
    assert len(chunks) == doc.chunk_count
    assert [c["_id"] for c in chunks] == [f"{doc_id}:{i}" for i in range(len(chunks))]
    tok = resources.tokenizer
    for c in chunks:
        assert c["token_count"] <= 128
        assert tok.count(c["context_text"]) + tok.special_tokens == c["token_count"]
        assert len(c["dense_embedding"]) == resources.settings.dense_dim
        assert c["sparse_embedding"]  # token -> weight map
        assert c["owner_id"] == str(doc.owner_id)

    refunds = [c for c in chunks if c["headings"][-1:] == ["Refunds"]]
    prices = [c for c in chunks if c["headings"][-1:] == ["Prices"]]
    assert len(refunds) > 1, "the long section is split into several pieces"
    assert all(c["headings"] == ["Handbook", "Refunds"] for c in refunds)
    assert len(prices) > 1, "the large table is split by rows"
    for c in prices:  # header row repeated in every piece, compacted
        assert c["text"].startswith("| Plan | Monthly price | Notes |\n| --- | --- | --- |\n")
    assert not any("Monthly price" in c["text"] for c in refunds)  # no chunk crosses sections


def test_rerunning_the_job_does_not_duplicate_chunks(resources: Resources) -> None:
    doc_id = add_document(resources, "handbook.md", MARKDOWN.encode())
    first = ingest(doc_id, resources)
    second = ingest(doc_id, resources)
    assert first is not None and second is not None
    assert first.chunk_count == second.chunk_count
    assert len(indexed_chunks(resources, doc_id)) == first.chunk_count


def test_corrupt_pdf_ends_failed_with_message(
    resources: Resources, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.worker.tasks as tasks

    monkeypatch.setattr(tasks, "get_resources", lambda: resources)
    doc_id = add_document(resources, "broken.pdf", b"%PDF-1.7\nthis is not really a pdf")
    ingest_document.run(str(doc_id))  # the task body, as the worker runs it

    doc = row(resources, doc_id)
    assert doc.status == "failed"
    assert doc.error is not None
    assert doc.error.startswith("Could not read the file. It may be damaged")
    assert indexed_chunks(resources, doc_id) == []


def test_missing_document_row_is_skipped(resources: Resources) -> None:
    assert ingest(uuid.uuid4(), resources) is None


def test_document_deleted_mid_ingest_leaves_no_chunks(
    resources: Resources, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.worker.ingest as ingest_module

    doc_id = add_document(resources, "handbook.md", MARKDOWN.encode())
    real_bulk = ingest_module.helpers.bulk

    def bulk_then_delete_row(*args, **kwargs):
        out = real_bulk(*args, **kwargs)
        with resources.sessions() as session:  # the user deletes the document meanwhile
            session.delete(session.get(Document, doc_id))
            session.commit()
        return out

    monkeypatch.setattr(ingest_module.helpers, "bulk", bulk_then_delete_row)
    assert ingest(doc_id, resources) is None
    assert indexed_chunks(resources, doc_id) == []


def test_text_file_is_read_as_markdown(resources: Resources) -> None:
    doc_id = add_document(resources, "notes.txt", b"# Title\n\nPlain text notes about refunds.")
    assert ingest(doc_id, resources) is not None
    chunks = indexed_chunks(resources, doc_id)
    assert chunks[0]["headings"] == ["Title"]
    assert "refunds" in chunks[0]["text"]


def test_secrets_and_critical_pii_never_reach_the_index(
    resources: Resources, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    content = (
        b"# Access\n\nThe password: hunter22 opens it. Card 4111 1111 1111 1111. Ask Dana Lee."
    )
    doc_id = add_document(resources, "access.md", content)
    assert ingest(doc_id, resources) is not None

    (chunk,) = indexed_chunks(resources, doc_id)
    assert chunk["text"] == "The password: <SECRET> opens it. Card <CREDIT_CARD>. Ask Dana Lee."
    for value in ("hunter22", "4111"):
        assert value not in str(chunk) and value not in caplog.text
    assert "removed CREDIT_CARD 1, SECRET 1" in caplog.text
    assert resources.storage.read(row(resources, doc_id).storage_key) == content


def test_document_that_cannot_be_checked_fails(
    resources: Resources, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.worker.tasks as tasks

    def broken(_: str) -> None:
        raise RuntimeError("betterleaks failed")

    monkeypatch.setattr(tasks, "get_resources", lambda: resources)
    monkeypatch.setattr(resources.redactor.secrets, "find", broken)
    doc_id = add_document(resources, "handbook.md", MARKDOWN.encode())
    ingest_document.run(str(doc_id))
    assert row(resources, doc_id).status == "failed"
    assert indexed_chunks(resources, doc_id) == []
