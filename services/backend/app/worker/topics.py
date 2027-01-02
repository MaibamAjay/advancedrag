"""Write a document's sample questions, overview and unrelated questions, and index their
embeddings (after ingestion).

The document is already usable while this runs. Until it is done, or if it fails, the
topical guardrail is skipped for the document.

Documents ingested before this existed: `python -m app.worker.topics` queues them.
"""

import asyncio
import logging
import uuid

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.clients.llm import make_gemini
from app.clients.redis import make_async_redis
from app.clients.usage import MeteredLLM, UsageLimiter
from app.config import WorkerSettings, get_worker_settings
from app.db.models import Document
from app.rag.topics import (
    Profile,
    Topic,
    TopicError,
    build_topics,
    fake_profile,
    fake_questions,
    write_profile,
    write_questions,
)
from app.search.base import CHUNKS, TOPICS, document_filter
from app.worker.ingest import Resources

logger = logging.getLogger(__name__)

MAX_WAIT_S = 600  # per LLM call, for the limits per minute


class TopicsUnavailable(Exception):
    """This worker has no LLM to write questions with."""


def _load_topics(r: Resources, document_id: uuid.UUID, chunk_count: int | None) -> list[Topic]:
    hits = r.search.fetch(CHUNKS, document_filter(document_id), ["headings", "text"])
    if len(hits) != chunk_count:  # Pinecone is eventually consistent: try again later
        raise TopicError(f"{len(hits)} of {chunk_count} chunks can be read")
    chunks = [(tuple(h.fields.get("headings") or ()), h.fields["text"]) for h in hits]
    return build_topics(chunks, r.settings.topic_max_chars, r.settings.topic_max_topics)


def _write(
    settings: WorkerSettings, topics: list[Topic], owner_id: uuid.UUID
) -> tuple[Profile, list[list[str]]]:
    if settings.llm_provider == "fake":
        return fake_profile(topics), fake_questions(topics)
    key = settings.gemini_api_key
    if settings.llm_provider != "gemini" or not (key and key.get_secret_value()):
        raise TopicsUnavailable("needs LLM_PROVIDER=gemini and GEMINI_API_KEY")

    async def run() -> tuple[Profile, list[list[str]]]:
        gemini = make_gemini(key, settings.llm_model, settings.llm_timeout_s)
        redis = make_async_redis(settings.redis_url)
        # Counts for the owner, like their questions in the chat.
        llm = MeteredLLM(gemini, UsageLimiter(redis, settings), owner_id, MAX_WAIT_S)
        try:
            profile = await write_profile(llm, topics, settings.overview_max_chars)
            return profile, await write_questions(llm, topics, settings.topic_batch_size)
        finally:
            await gemini.client.close()
            await redis.aclose()

    return asyncio.run(run())


def set_topic_status(r: Resources, document_id: uuid.UUID, status: str) -> bool:
    """False if the document was deleted meanwhile."""
    with r.sessions() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            return False
        doc.topic_status = status
        session.commit()
        return True


def index_topics(document_id: uuid.UUID, r: Resources) -> int:
    """Returns the number of topics. Raises on failure; the task decides whether to retry."""
    with r.sessions() as session:
        doc = session.get(Document, document_id)
        if doc is None or doc.status != "ready":
            logger.warning("document %s is gone or not ready; no topics written", document_id)
            return 0
        owner_id, chunk_count = doc.owner_id, doc.chunk_count

    topics = _load_topics(r, document_id, chunk_count)
    if not topics:
        raise TopicError("the document has no text")
    profile, questions = _write(r.settings, topics, owner_id)
    rows = [
        {"kind": "question", "topic": t.title, "question": q}
        for t, qs in zip(topics, questions, strict=True)
        for q in qs
    ]
    rows += [{"kind": "overview", "topic": p, "text": t} for p, t in profile.overview.items()]
    rows += [{"kind": "unrelated", "question": q} for q in profile.unrelated]
    vectors = r.encoders.dense.encode_documents(
        [row.get("text") or row["question"] for row in rows]
    )

    r.search.replace(
        TOPICS,
        document_id,
        [
            {"owner_id": str(owner_id), "dense_embedding": vector, **row}
            for row, vector in zip(rows, vectors, strict=True)
        ],
    )
    if not set_topic_status(r, document_id, "ready"):
        r.search.delete(TOPICS, document_id)
        return 0
    logger.info("document %s: %d examples for %d topics", document_id, len(rows), len(topics))
    return len(topics)


def queue_missing() -> int:
    from app.worker.tasks import generate_topics

    engine = create_engine(get_worker_settings().database_url)
    with Session(engine) as session:
        ids = session.scalars(
            select(Document.id).where(
                Document.status == "ready", Document.topic_status.is_distinct_from("ready")
            )
        ).all()
    engine.dispose()
    for document_id in ids:
        generate_topics.delay(str(document_id))
    return len(ids)


if __name__ == "__main__":
    print(f"queued {queue_missing()} documents")
