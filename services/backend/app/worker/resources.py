"""Per-process resources: Docling, both encoders, tokenizer, secret and PII detection, DB and
OpenSearch clients.

Loaded once per worker process (Celery `worker_process_init`), never per task.
"""

import asyncio
import logging
import time

from sqlalchemy.orm import sessionmaker

from app.config import get_worker_settings
from app.db.engine import make_sync_engine
from app.guardrails.pii import PiiGuard
from app.guardrails.secrets import SecretGuard
from app.rag.chunking import ApproxTokenCounter, HfTokenCounter, TokenCounter
from app.rag.embeddings import load_encoders
from app.rag.parsing import make_converter, warm_up
from app.rag.redaction import DocumentRedactor
from app.search.client import make_async_client, make_sync_client
from app.search.setup import ensure_search
from app.storage.base import LocalStorage
from app.worker.ingest import Resources

logger = logging.getLogger(__name__)

_resources: Resources | None = None


async def _ensure_index() -> None:
    settings = get_worker_settings()
    client = make_async_client(settings)
    try:
        await ensure_search(client, settings)
    finally:
        await client.close()


def load_resources() -> Resources:
    settings = get_worker_settings()
    started = time.perf_counter()

    asyncio.run(_ensure_index())  # the backend also does this; whichever starts first wins

    tokenizer: TokenCounter
    if settings.embedding_provider == "fake":
        tokenizer = ApproxTokenCounter()
    else:
        tokenizer = HfTokenCounter.from_pretrained(settings.dense_model)
    encoders = load_encoders(
        settings,
        batch_size=settings.embed_batch_size,
        sparse_doc_top_k=settings.sparse_doc_top_k,
    )
    converter = make_converter(ocr=settings.docling_ocr)
    if settings.embedding_provider != "fake":
        warm_up(converter)

    resources = Resources(
        settings=settings,
        sessions=sessionmaker(make_sync_engine(settings.database_url), expire_on_commit=False),
        search=make_sync_client(settings),
        storage=LocalStorage(settings.storage_dir),
        converter=converter,
        tokenizer=tokenizer,
        encoders=encoders,
        redactor=DocumentRedactor(SecretGuard(), PiiGuard(settings.pii_min_score, names=False)),
    )
    logger.info("worker resources loaded in %.1fs", time.perf_counter() - started)
    return resources


def init_resources() -> None:
    global _resources
    _resources = load_resources()


def get_resources() -> Resources:
    """The process's resources; loads them if the init signal did not run (e.g. tests)."""
    global _resources
    if _resources is None:
        _resources = load_resources()
    return _resources
