"""Topical guardrail: is the question about something the documents cover?

The worker writes two sample questions per topic of each document (app/rag/topics.py) and
stores their embeddings. The user's question is compared with the closest of them.
"""

import uuid

from opensearchpy import AsyncOpenSearch
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.guardrails.base import Block
from app.rag.retrieval import best_dense_similarity

OFF_TOPIC = Block(
    "topical",
    "Your question does not seem to be about the topics in your documents. "
    "Please ask about something they cover.",
)


async def topic_similarity(
    session: AsyncSession,
    search: AsyncOpenSearch,
    index: str,
    vector: list[float],
    owner_id: uuid.UUID,
    document_id: uuid.UUID | None,
) -> float | None:
    """Cosine similarity to the closest sample question, or None when the check cannot apply.

    It applies only when every searched document has its sample questions: otherwise a
    question about a document without them would be refused.
    """
    query = select(Document.id).where(
        Document.owner_id == owner_id,
        Document.status == "ready",
        Document.topic_status.is_distinct_from("ready"),
    )
    if document_id is not None:
        query = query.where(Document.id == document_id)
    if await session.scalar(query.limit(1)) is not None:
        return None
    return await best_dense_similarity(search, index, vector, owner_id, document_id)
