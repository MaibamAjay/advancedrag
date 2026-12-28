"""The ingestion pipeline (sync, worker only).

load file -> Docling convert -> remove secrets and critical PII -> structural chunks
-> split to fit -> embed (dense + sparse) -> replace the document's chunks in OpenSearch
-> mark ready.
"""

import logging
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from opensearchpy import OpenSearch, helpers
from sqlalchemy.orm import Session, sessionmaker

from app.config import WorkerSettings
from app.db.models import Document
from app.rag.chunking import Chunk, TokenCounter, context_text, split_to_fit, structural_chunks
from app.rag.embeddings import Encoders
from app.rag.parsing import ParseError, convert
from app.rag.redaction import DocumentRedactor
from app.storage.base import Storage

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)

ERROR_MAX_CHARS = 1000


@dataclass
class Resources:
    """Everything a worker process loads once (worker_process_init) and reuses per task."""

    settings: WorkerSettings
    sessions: sessionmaker[Session]
    search: OpenSearch
    storage: Storage
    converter: "DocumentConverter"
    tokenizer: TokenCounter
    encoders: Encoders
    redactor: DocumentRedactor


@dataclass(frozen=True)
class IngestResult:
    chunk_count: int
    page_count: int | None
    seconds: float


def _batches(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def chunk_document(doc: Any, settings: WorkerSettings, tokenizer: TokenCounter) -> list[Chunk]:
    return [
        piece
        for chunk in structural_chunks(doc)
        for piece in split_to_fit(
            chunk, settings.chunk_max_tokens, tokenizer, settings.chunk_overlap_tokens
        )
    ]


def delete_chunks(search: OpenSearch, index: str, document_id: uuid.UUID) -> None:
    search.delete_by_query(
        index=index,
        body={"query": {"term": {"document_id": str(document_id)}}},
        params={"refresh": "true", "conflicts": "proceed"},
    )


def set_status(
    sessions: sessionmaker[Session], document_id: uuid.UUID, status: str, **fields: Any
) -> bool:
    """Update the row; False if the document was deleted meanwhile."""
    with sessions() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            return False
        doc.status = status
        for name, value in fields.items():
            setattr(doc, name, value)
        session.commit()
        return True


def mark_failed(sessions: sessionmaker[Session], document_id: uuid.UUID, message: str) -> None:
    set_status(sessions, document_id, "failed", error=message[:ERROR_MAX_CHARS])


def ingest(document_id: uuid.UUID, r: Resources) -> IngestResult | None:
    """Process one document. Raises on failure; the task decides whether to retry."""
    started = time.perf_counter()
    with r.sessions() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            logger.warning("document %s no longer exists; skipping", document_id)
            return None
        owner_id, filename, storage_key = doc.owner_id, doc.filename, doc.storage_key
        doc.status, doc.error = "processing", None
        session.commit()

    data = r.storage.read(storage_key)
    dl_doc = convert(r.converter, data, filename, r.settings.max_pages)
    removed = r.redactor.redact(dl_doc)  # if this fails, the document fails: never unchecked
    if removed:
        counts = ", ".join(f"{kind} {n}" for kind, n in sorted(removed.items()))
        logger.info("document %s: removed %s", document_id, counts)
    page_count = dl_doc.num_pages() or None
    chunks = chunk_document(dl_doc, r.settings, r.tokenizer)
    if not chunks:
        raise ParseError("No text could be extracted from this document.")

    texts = [context_text(c) for c in chunks]
    batch = r.settings.embed_batch_size
    dense = [v for b in _batches(texts, batch) for v in r.encoders.dense.encode_documents(b)]
    sparse = [w for b in _batches(texts, batch) for w in r.encoders.sparse.encode_documents(b)]

    index = r.settings.opensearch_index
    actions = [
        {
            "_op_type": "index",
            "_index": index,
            "_id": f"{document_id}:{i}",
            "_source": {
                "document_id": str(document_id),
                "owner_id": str(owner_id),
                "filename": filename,
                "chunk_index": i,
                "page_from": chunk.page_from,
                "page_to": chunk.page_to,
                "token_count": r.tokenizer.count(text) + r.tokenizer.special_tokens,
                "headings": list(chunk.headings),
                "text": chunk.text,
                "context_text": text,
                "dense_embedding": dense[i],
                "sparse_embedding": sparse[i],
            },
        }
        for i, (chunk, text) in enumerate(zip(chunks, texts, strict=True))
    ]
    # Replace, never append: a retried job cannot duplicate chunks.
    delete_chunks(r.search, index, document_id)
    helpers.bulk(r.search, actions, refresh="wait_for", chunk_size=200)

    if not set_status(
        r.sessions,
        document_id,
        "ready",
        error=None,
        chunk_count=len(chunks),
        page_count=page_count,
        topic_status="pending",  # written next, by the generate_topics task
    ):
        # Deleted while processing: do not leave orphan chunks behind.
        delete_chunks(r.search, index, document_id)
        return None

    result = IngestResult(len(chunks), page_count, round(time.perf_counter() - started, 2))
    logger.info(
        "ingested document %s: %d chunks, %s pages in %.1fs",
        document_id,
        result.chunk_count,
        result.page_count,
        result.seconds,
    )
    return result
