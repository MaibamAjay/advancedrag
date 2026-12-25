"""POST /api/chat: question -> answer with citations; Server-Sent Events when stream=true.

Pipeline: input guardrails (typing, secrets, PII, prompt injection) -> rewrite hook -> encode
(dense + sparse, off the event loop) -> hybrid search with RRF -> rerank hook -> topical
guardrail and no-answer guard -> generate -> citations.

A blocked question gets a normal response with `guardrail` set and no generated answer.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from opensearchpy import AsyncOpenSearch
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import CurrentUser, SettingsDep
from app.clients.llm import LLMClient, LLMError
from app.config import ApiSettings
from app.db.models import Document
from app.db.session import SessionDep
from app.guardrails.base import Block, GuardName
from app.guardrails.service import Checked, Guardrails
from app.guardrails.topical import OFF_TOPIC, topic_similarity
from app.logs import request_id_var
from app.rag.embeddings import Encoders
from app.rag.generation import NO_ANSWER, build_prompt, citations_for
from app.rag.rerank import Reranker
from app.rag.retrieval import (
    QueryRewriter,
    RetrievedChunk,
    best_dense_similarity,
    build_hybrid_query,
    dense_subquery,
    hybrid_search,
    sparse_subquery,
    subquery_ranks,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Ask one of your documents only; None searches all of them.
    document_id: uuid.UUID | None = None
    stream: bool = False
    debug: bool = False


class Citation(BaseModel):
    number: int
    document_id: uuid.UUID
    filename: str
    page_from: int | None
    page_to: int | None
    snippet: str


class Timings(BaseModel):
    encode: float
    search: float
    generation: float


class DebugChunk(BaseModel):
    """Where each context chunk ranked in each sub-query alone (None = not in its top list).

    `text` is the full chunk the model saw, for the offline evaluation's retrieval context.
    """

    number: int
    chunk_id: str
    document_id: uuid.UUID
    filename: str
    page_from: int | None
    page_to: int | None
    fused_score: float
    dense_rank: int | None
    sparse_rank: int | None
    text: str


class GuardrailResult(BaseModel):
    guard: GuardName
    message: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    reranked: bool
    no_answer: bool  # nothing was generated: no relevant source, or a guardrail blocked it
    guardrail: GuardrailResult | None = None  # the check that blocked the question
    masked_pii: list[str] = []  # entity types hidden from the language model
    timings: Timings
    debug: list[DebugChunk] | None = None


@dataclass
class Retrieval:
    question: str  # as the language model sees it: PII masked
    chunks: list[RetrievedChunk]
    reranked: bool
    no_answer: bool
    encode_ms: float
    search_ms: float
    debug: list[DebugChunk] | None = field(default=None)
    block: Block | None = None
    masked: tuple[str, ...] = ()

    @property
    def refusal(self) -> str:
        """The reply when no_answer is true."""
        return self.block.message if self.block else NO_ANSWER


def _blocked(checked: Checked) -> Retrieval:
    return Retrieval(checked.text, [], False, True, 0.0, 0.0, block=checked.block)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


async def _retrieve(
    request: Request,
    settings: ApiSettings,
    session: AsyncSession,
    owner_id: uuid.UUID,
    body: ChatRequest,
) -> Retrieval:
    state = request.app.state
    encoders: Encoders | None = state.encoders
    if encoders is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Models are still loading")
    guardrails: Guardrails | None = state.guardrails
    if guardrails is None:  # never answer an unchecked question
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Safety checks are not available yet"
        )
    rewriter: QueryRewriter = state.query_rewriter
    reranker: Reranker = state.reranker
    search: AsyncOpenSearch = state.opensearch
    index = settings.opensearch_index

    checked = await guardrails.check(body.question.strip(), state.llm)
    if checked.block:
        return _blocked(checked)

    # Search is local, so it uses the question as typed: a masked name could not be found.
    question = rewriter.rewrite(body.question.strip())

    start = time.perf_counter()
    # CPU-bound: run in the thread pool, never on the event loop.
    vector, tokens, topic_vectors = await asyncio.gather(
        asyncio.to_thread(encoders.dense.encode_query, question),
        asyncio.to_thread(encoders.sparse.encode_query, question),
        # Compared with other questions, not passages: no query prefix.
        asyncio.to_thread(encoders.dense.encode_documents, [question]),
    )
    encode_ms = _ms(start)

    start = time.perf_counter()
    query = build_hybrid_query(
        vector,
        tokens,
        owner_id,
        size=settings.context_top_k,
        candidates=settings.candidates_per_query,
        document_id=body.document_id,
    )
    chunks, similarity, topic = await asyncio.gather(
        hybrid_search(search, index, settings.opensearch_pipeline, query),
        best_dense_similarity(search, index, vector, owner_id, body.document_id),
        topic_similarity(
            session, search, settings.topics_index, topic_vectors[0], owner_id, body.document_id
        ),
    )
    search_ms = _ms(start)

    chunks = await reranker.rerank(question, chunks)
    off_topic = topic is not None and topic < settings.topic_min_similarity
    no_answer = (
        off_topic or not chunks or similarity is None or similarity < settings.min_dense_similarity
    )

    debug = None
    if body.debug and chunks:
        dense_ranks, sparse_ranks = await asyncio.gather(
            subquery_ranks(
                search,
                index,
                dense_subquery(vector, owner_id, settings.candidates_per_query, body.document_id),
                settings.candidates_per_query,
            ),
            subquery_ranks(
                search,
                index,
                sparse_subquery(tokens, owner_id, body.document_id),
                settings.candidates_per_query,
            ),
        )
        debug = [
            DebugChunk(
                number=i,
                chunk_id=c.chunk_id,
                document_id=uuid.UUID(c.document_id),
                filename=c.filename,
                page_from=c.page_from,
                page_to=c.page_to,
                fused_score=round(c.score, 6),
                dense_rank=dense_ranks.get(c.chunk_id),
                sparse_rank=sparse_ranks.get(c.chunk_id),
                text=c.text,
            )
            for i, c in enumerate(chunks, start=1)
        ]

    logger.info(
        "retrieved %d chunks (best similarity %s, topic similarity %s, off_topic=%s, no_answer=%s)",
        len(chunks),
        None if similarity is None else round(similarity, 3),
        None if topic is None else round(topic, 3),
        off_topic,
        no_answer,
    )
    return Retrieval(
        checked.text,
        chunks,
        reranker.reranked,
        no_answer,
        encode_ms,
        search_ms,
        debug,
        OFF_TOPIC if off_topic else None,
        checked.masked,
    )


def _response(r: Retrieval, answer: str, generation_ms: float) -> ChatResponse:
    citations = [] if r.no_answer else citations_for(answer, r.chunks)
    return ChatResponse(
        answer=answer,
        citations=[
            Citation(
                number=c.number,
                document_id=uuid.UUID(c.chunk.document_id),
                filename=c.chunk.filename,
                page_from=c.chunk.page_from,
                page_to=c.chunk.page_to,
                snippet=c.snippet,
            )
            for c in citations
        ],
        reranked=r.reranked,
        no_answer=r.no_answer,
        guardrail=GuardrailResult(guard=r.block.guard, message=r.block.message)
        if r.block
        else None,
        masked_pii=list(r.masked),
        timings=Timings(encode=r.encode_ms, search=r.search_ms, generation=generation_ms),
        debug=r.debug,
    )


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream(r: Retrieval, llm: LLMClient) -> AsyncIterator[str]:
    """Events: `token` {text} ... then `done` (the full ChatResponse) or `error` {detail}."""
    start = time.perf_counter()
    if r.no_answer:
        yield _sse("token", {"text": r.refusal})
        yield _sse("done", _response(r, r.refusal, 0.0).model_dump(mode="json"))
        return
    instructions, prompt = build_prompt(r.question, r.chunks)
    parts: list[str] = []
    try:
        async for delta in llm.stream(instructions, prompt):
            parts.append(delta)
            yield _sse("token", {"text": delta})
    except LLMError as exc:
        logger.error("llm stream failed: %s", exc)
        yield _sse(
            "error",
            {"detail": "The language model is unavailable", "request_id": request_id_var.get()},
        )
        return
    answer = "".join(parts).strip()
    yield _sse("done", _response(r, answer, _ms(start)).model_dump(mode="json"))


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    user: CurrentUser,
    settings: SettingsDep,
    session: SessionDep,
) -> ChatResponse | StreamingResponse:
    if body.document_id is not None:
        owned = await session.scalar(
            select(Document.id).where(Document.id == body.document_id, Document.owner_id == user.id)
        )
        if owned is None:  # another user's document is "not found", never "forbidden"
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    llm: LLMClient = request.app.state.llm
    try:
        retrieval = await _retrieve(request, settings, session, user.id, body)
    except LLMError as exc:  # the injection check needed a second opinion
        logger.error("guardrail llm call failed: %s", exc)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "The language model is unavailable"
        ) from None

    if body.stream:
        return StreamingResponse(
            _stream(retrieval, llm),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if retrieval.no_answer:  # nothing relevant, or blocked: reply without calling the model
        return _response(retrieval, retrieval.refusal, 0.0)
    instructions, prompt = build_prompt(retrieval.question, retrieval.chunks)
    start = time.perf_counter()
    try:
        answer = (await llm.generate(instructions, prompt)).strip()
    except LLMError as exc:
        logger.error("llm call failed: %s", exc)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "The language model is unavailable"
        ) from None
    return _response(retrieval, answer, _ms(start))
