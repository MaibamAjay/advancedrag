"""Write a document's sample questions and index their embeddings (after ingestion).

The document is already usable while this runs. Until it is done, or if it fails, the
topical guardrail is skipped for the document.

Documents ingested before this existed: `python -m app.worker.topics` queues them.
"""

import asyncio
import logging
import uuid

from opensearchpy import OpenSearch, helpers
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.clients.llm import make_gemini
from app.config import WorkerSettings, get_worker_settings
from app.db.models import Document
from app.rag.topics import Topic, build_topics, fake_questions, write_questions
from app.worker.ingest import Resources, delete_chunks

logger = logging.getLogger(__name__)

MAX_CHUNKS = 10_000  # OpenSearch's result window


class TopicsUnavailable(Exception):
    """This worker has no LLM to write questions with."""


def _load_topics(search: OpenSearch, settings: WorkerSettings, doc_id: uuid.UUID) -> list[Topic]:
    hits = search.search(
        index=settings.opensearch_index,
        body={
            "size": MAX_CHUNKS,
            "_source": ["headings", "text"],
            "query": {"term": {"document_id": str(doc_id)}},
            "sort": ["chunk_index"],
        },
    )["hits"]["hits"]
    chunks = [(tuple(h["_source"]["headings"]), h["_source"]["text"]) for h in hits]
    return build_topics(chunks, settings.topic_max_chars, settings.topic_max_topics)


def _questions(settings: WorkerSettings, topics: list[Topic]) -> list[list[str]]:
    if settings.llm_provider == "fake":
        return fake_questions(topics)
    key = settings.gemini_api_key
    if settings.llm_provider != "gemini" or not (key and key.get_secret_value()):
        raise TopicsUnavailable("needs LLM_PROVIDER=gemini and GEMINI_API_KEY")

    async def run() -> list[list[str]]:
        llm = make_gemini(key, settings.llm_model, settings.llm_timeout_s)
        try:
            return await write_questions(llm, topics, settings.topic_batch_size)
        finally:
            await llm.client.close()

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
        owner_id = doc.owner_id

    topics = _load_topics(r.search, r.settings, document_id)
    questions = _questions(r.settings, topics)
    flat = [(t, q) for t, qs in zip(topics, questions, strict=True) for q in qs]
    vectors = r.encoders.dense.encode_documents([q for _, q in flat])

    index = r.settings.topics_index
    delete_chunks(r.search, index, document_id)  # replace, never append
    helpers.bulk(
        r.search,
        [
            {
                "_op_type": "index",
                "_index": index,
                "_id": f"{document_id}:{i}",
                "_source": {
                    "document_id": str(document_id),
                    "owner_id": str(owner_id),
                    "topic": topic.title,
                    "question": question,
                    "dense_embedding": vector,
                },
            }
            for i, ((topic, question), vector) in enumerate(zip(flat, vectors, strict=True))
        ],
        refresh="wait_for",
    )
    if not set_topic_status(r, document_id, "ready"):
        delete_chunks(r.search, index, document_id)
        return 0
    logger.info("document %s: %d questions for %d topics", document_id, len(flat), len(topics))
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
