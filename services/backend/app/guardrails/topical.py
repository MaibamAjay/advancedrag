"""Topical guardrail: is the question about something the documents cover?

The worker stores embeddings for every document (app/worker/topics.py): two sample questions per
topic, an overview of the whole document, and questions the document has nothing to do with.
The user's question is compared with the related and the unrelated ones (cosine similarity),
which gives a score from 0 (unrelated) to 1 (related), 0.5 being undecided:

  below TOPIC_BLOCK_BELOW   -> blocked as off topic
  up to TOPIC_REWRITE_UP_TO -> the LLM rewrites the question before the search,
                               or finds it unrelated: blocked as well
  above                     -> searched as asked
"""

import asyncio
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from opensearchpy import AsyncOpenSearch
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.guardrails.base import Block
from app.rag.embeddings import DenseEncoder
from app.rag.retrieval import RetrievedChunk, dense_subquery, owner_filter

OFF_TOPIC = Block(
    "topical",
    "Your question does not seem to be about the topics in your documents. "
    "Please ask about something they cover.",
)

# Requests about a document as a whole. Most name "this document" on purpose: shorter ones
# ("What are the key points?") also match "What are the key points of the Bible?".
GENERAL_REQUESTS = (
    "Summarize this document",
    "Give me an overview of this document",
    "What is this document about?",
    "What are the key points of this document?",
    "What topics does this document cover?",
    "What are the main conclusions of this document?",
    "Explain this document in simple terms",
    "Who wrote this document?",
    "When was this document written?",
    "What is the title of this document?",
    "What is the purpose of this document?",
    "Who is this document for?",
    "List the sections of this document",
    "tl;dr",
    "Summary",
    "Who is the author?",
    "What did the authors find?",
)
# The same kinds of request about other subjects. A document about one of them still wins with
# its own sample questions.
CONTRAST_REQUESTS = (
    "Summarize the plot of a famous novel",
    "Give me an overview of the Roman Empire",
    "What is astrology about?",
    "Explain black holes in simple terms",
    "Summarize this week's sports results",
    "What are the key points of the Quran?",
    "What are the key points of the French civil code?",
    "What topics does a biology degree cover?",
    "List the countries of Europe",
    "What are the main conclusions of Darwin?",
    "What did Marie Curie discover?",
    "What is the purpose of NATO?",
    "What is the purpose of dreams?",
    "Who wrote The Lord of the Rings?",
    "Who is the author of 1984?",
    "When was the internet invented?",
    "What is the title of the new Batman film?",
    "How do I create a document in Google Docs?",
    "Summarize my messages",
    "Who are the authors of the Bitcoin paper?",
)
# Unrelated questions are endless, and a new one may resemble no stored example. So the related
# side must also beat a fixed similarity: TOPIC_MIN_SIMILARITY, or this for general requests.
GENERAL_MIN_SIMILARITY = 0.7
SCALE = 0.1  # how fast the score moves away from 0.5 with the difference in similarity
EXAMPLES = 3  # closest sample questions, shown to the query rewriter


@dataclass(frozen=True)
class RequestVectors:
    general: list[list[float]]
    contrast: list[list[float]]

    @classmethod
    def encode(cls, dense: DenseEncoder) -> "RequestVectors":
        return cls(
            dense.encode_documents(GENERAL_REQUESTS), dense.encode_documents(CONTRAST_REQUESTS)
        )


@dataclass(frozen=True)
class TopicMatch:
    score: float
    general: bool  # a request about documents as a whole: their overviews can answer it
    overview: bool  # closest to one document's overview, which can then help to answer it
    document_id: str  # the closest document
    examples: tuple[str, ...]  # its sample questions closest to the user's


def topic_score(
    topic: float, general: float, unrelated: float, contrast: float, topic_min: float
) -> tuple[float, bool]:
    """(score, is a general request) from the best similarity to each group."""
    other = max(unrelated, contrast)
    by_topic = topic - max(other, topic_min)
    by_request = general - max(other, GENERAL_MIN_SIMILARITY)
    score = 1 / (1 + math.exp(-max(by_topic, by_request) / SCALE))
    return score, by_request > by_topic


def _closest(vector: list[float], others: Sequence[list[float]]) -> float:
    """Cosine similarity, as a dot product: the encoders return normalized vectors."""
    return max(sum(a * b for a, b in zip(vector, o, strict=True)) for o in others)


async def _nearest(
    search: AsyncOpenSearch,
    index: str,
    vector: list[float],
    kinds: list[str],
    size: int,
    owner_id: uuid.UUID,
    document_id: uuid.UUID | str | None,
) -> list[tuple[float, dict[str, Any]]]:
    query = dense_subquery(vector, owner_id, size, document_id)
    filters = [owner_filter(owner_id, document_id), {"terms": {"kind": kinds}}]
    query["knn"]["dense_embedding"]["filter"] = {"bool": {"filter": filters}}
    fields = ["document_id", "kind", "question"]
    response = await search.search(
        index=index, body={"size": size, "_source": fields, "query": query}
    )
    # OpenSearch reports cosine similarity as (1 + cosine) / 2.
    return [(2 * float(h["_score"]) - 1, h["_source"]) for h in response["hits"]["hits"]]


async def match_topic(
    session: AsyncSession,
    search: AsyncOpenSearch,
    index: str,
    vector: list[float],
    requests: RequestVectors,
    topic_min: float,
    owner_id: uuid.UUID,
    document_id: uuid.UUID | None,
) -> TopicMatch | None:
    """None when the check cannot apply: it needs the examples of every searched document,
    otherwise a question about a document without them would be refused.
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
    related = await _nearest(
        search, index, vector, ["question", "overview"], EXAMPLES, owner_id, document_id
    )
    if not related:
        return None
    similarity, best = related[0]
    # Only the closest document's unrelated questions count: another document may cover them.
    unrelated = await _nearest(
        search, index, vector, ["unrelated"], 1, owner_id, best["document_id"]
    )
    general, contrast = await asyncio.to_thread(
        lambda: (_closest(vector, requests.general), _closest(vector, requests.contrast))
    )
    score, is_general = topic_score(
        similarity, general, unrelated[0][0] if unrelated else -1.0, contrast, topic_min
    )
    return TopicMatch(
        score,
        is_general,
        best["kind"] == "overview",
        best["document_id"],
        tuple(s["question"] for _, s in related if s["kind"] == "question"),
    )


async def load_overviews(
    session: AsyncSession,
    search: AsyncOpenSearch,
    index: str,
    owner_id: uuid.UUID,
    document_id: uuid.UUID | str | None,
    limit: int,
) -> list[RetrievedChunk]:
    """The overview of each searched document as one source, newest documents first."""
    query = select(Document.id, Document.filename).where(
        Document.owner_id == owner_id, Document.topic_status == "ready"
    )
    if document_id is not None:
        query = query.where(Document.id == uuid.UUID(str(document_id)))
    rows = (await session.execute(query.order_by(Document.created_at.desc()).limit(limit))).all()
    names = {str(row.id): row.filename for row in rows}
    if not names:
        return []
    response = await search.search(
        index=index,
        body={
            "size": 10 * len(names),
            "_source": ["document_id", "topic", "text"],
            "query": {
                "bool": {
                    "filter": [
                        owner_filter(owner_id),
                        {"terms": {"document_id": list(names)}},
                        {"term": {"kind": "overview"}},
                    ]
                }
            },
            "sort": ["position"],
        },
    )
    parts: dict[str, list[str]] = {doc_id: [] for doc_id in names}
    for hit in response["hits"]["hits"]:
        source = hit["_source"]
        parts[source["document_id"]].append(f"{source['topic']}:\n{source['text']}")
    return [
        RetrievedChunk(
            chunk_id=f"{doc_id}:overview",
            document_id=doc_id,
            filename=names[doc_id],
            chunk_index=-1,
            page_from=None,
            page_to=None,
            headings=("AI-written overview of the whole document",),
            text="\n\n".join(texts),
            score=1.0,
            generated=True,
        )
        for doc_id, texts in parts.items()
        if texts
    ]
