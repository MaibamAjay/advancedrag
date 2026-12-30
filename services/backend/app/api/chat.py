"""POST /api/chat: question -> answer with citations; Server-Sent Events when stream=true.

Pipeline: input guardrails (typing, secrets, PII, prompt injection) -> topical guardrail (block,
rewrite the question, or go on; a follow-up is first completed from the conversation) -> encode
(dense + sparse, off the event loop) -> hybrid search with RRF -> rerank hook -> no-answer guard
-> generate -> citations. Requests about a whole document also get its AI-written overview as a
source.

A blocked question gets a normal response with `guardrail` set and no generated answer.
Every LLM call counts toward the user's and the application's limits (app/clients/usage.py); over a
limit: 429.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from opensearchpy import AsyncOpenSearch
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import CurrentUser, SettingsDep
from app.clients.llm import LLMError
from app.clients.usage import MeteredLLM, UsageLimitError
from app.config import ApiSettings
from app.db.models import Document
from app.db.session import SessionDep
from app.guardrails.base import Block, GuardName
from app.guardrails.service import Checked, Guardrails
from app.guardrails.topical import OFF_TOPIC, TopicMatch, load_overviews, match_topic
from app.guardrails.validation import NO_SUBJECT
from app.logs import request_id_var
from app.rag.embeddings import Encoders, TokenWeights
from app.rag.generation import NO_ANSWER, build_prompt, citations_for
from app.rag.rerank import Reranker
from app.rag.retrieval import (
    RetrievedChunk,
    best_dense_similarity,
    build_hybrid_query,
    dense_subquery,
    hybrid_search,
    sparse_subquery,
    subquery_ranks,
)
from app.rag.rewrite import UNRELATED, LLMRewriter, search_text, unmask

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

ABOUT_CHARS = 5000  # of the overview, shown to the rewriter: summary to authorship
HISTORY_TURNS = 3  # the latest ones, to understand a follow-up
HISTORY_ANSWER_CHARS = 800


class HistoryTurn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Ask one of your documents only; None searches all of them.
    document_id: uuid.UUID | None = None
    # The answered questions before this one, oldest first. Sent by the client: nothing is stored.
    history: list[HistoryTurn] = Field(default=[], max_length=20)
    stream: bool = False
    debug: bool = False


class Citation(BaseModel):
    number: int
    document_id: uuid.UUID
    filename: str
    page_from: int | None
    page_to: int | None
    snippet: str
    generated: bool = False  # from the AI-written overview, not the document's own words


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
    # An unclear question as it was searched for, or a follow-up as a full question.
    rewritten_question: str | None = None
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
    rewritten: str | None = None

    @property
    def refusal(self) -> str:
        """The reply when no_answer is true."""
        return self.block.message if self.block else NO_ANSWER


def _blocked(checked: Checked) -> Retrieval:
    return Retrieval(checked.text, [], False, True, 0.0, 0.0, block=checked.block)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


async def _encode_query(encoders: Encoders, text: str) -> tuple[list[float], TokenWeights]:
    # CPU-bound: run in the thread pool, never on the event loop.
    dense, sparse = await asyncio.gather(
        asyncio.to_thread(encoders.dense.encode_query, text),
        asyncio.to_thread(encoders.sparse.encode_query, text),
    )
    return dense, sparse


async def _retrieve(
    request: Request,
    settings: ApiSettings,
    session: AsyncSession,
    owner_id: uuid.UUID,
    body: ChatRequest,
    llm: MeteredLLM,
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
    rewriter = LLMRewriter(llm)
    reranker: Reranker = state.reranker
    search: AsyncOpenSearch = state.opensearch
    index = settings.opensearch_index

    checked = await guardrails.check(body.question.strip(), llm, bool(body.history))
    if checked.block:
        return _blocked(checked)

    # Search is local, so it uses the question as typed: a masked name could not be found.
    question = body.question.strip()

    async def match(text: str) -> TopicMatch | None:
        # Compared with other questions, not passages: no query prefix.
        vectors = await asyncio.to_thread(encoders.dense.encode_documents, [text])
        return await match_topic(
            session,
            search,
            settings.topics_index,
            vectors[0],
            state.request_vectors,
            settings.topic_min_similarity,
            owner_id,
            body.document_id,
        )

    start = time.perf_counter()
    topic = await match(question)
    topic_ms = _ms(start)
    asked = checked.text  # what the language model answers
    follow_up: str | None = None
    uncertain = topic is not None and topic.score <= settings.topic_rewrite_up_to
    if body.history and (uncertain or checked.needs_history):
        turns = [(t.question, t.answer[:HISTORY_ANSWER_CHARS]) for t in body.history]
        history = await asyncio.to_thread(guardrails.check_history, turns[-HISTORY_TURNS:])
        if history.turns:
            follow_up = await rewriter.resolve(checked.text, history.turns)
        if follow_up:
            full = unmask(follow_up, (*history.values, *checked.values))
            # It must be about the documents too: the conversation is no way around the check.
            follow_up_topic = await match(full)
            if follow_up_topic is None or follow_up_topic.score >= settings.topic_block_below:
                topic, question, asked = follow_up_topic, search_text(full), follow_up
            else:
                follow_up = None
    if checked.needs_history and not follow_up:
        return _blocked(replace(checked, block=NO_SUBJECT))

    off_topic = topic is not None and topic.score < settings.topic_block_below
    unclear = (
        topic is not None
        and not off_topic
        and not follow_up  # already rewritten
        and topic.score <= settings.topic_rewrite_up_to
    )

    overviews: list[RetrievedChunk] = []
    rewritten: str | None = None
    if topic and not off_topic and (topic.general or topic.overview or unclear):
        overviews = await load_overviews(
            session,
            search,
            settings.topics_index,
            owner_id,
            body.document_id if topic.general else topic.document_id,
            settings.context_top_k,
        )
    if topic and unclear:
        about = overviews[0].text[:ABOUT_CHARS] if overviews else ""
        rewritten = await rewriter.rewrite(checked.text, about, topic.examples)
        if rewritten == UNRELATED:  # the score was undecided, the language model was not
            off_topic, rewritten, overviews = True, None, []
        elif not (topic.general or topic.overview):
            overviews = []  # only described the document to the rewriter

    start = time.perf_counter()
    vector, tokens = await _encode_query(encoders, question)
    rewritten_query = await _encode_query(encoders, search_text(rewritten)) if rewritten else None
    encode_ms = _ms(start)

    start = time.perf_counter()
    query = build_hybrid_query(
        vector,
        tokens,
        owner_id,
        size=settings.context_top_k,
        candidates=settings.candidates_per_query,
        document_id=body.document_id,
        rewritten=rewritten_query,
    )
    chunks, similarity = await asyncio.gather(
        hybrid_search(search, index, settings.opensearch_pipeline, query),
        best_dense_similarity(search, index, vector, owner_id, body.document_id),
    )
    if rewritten_query and similarity is not None:
        other = await best_dense_similarity(
            search, index, rewritten_query[0], owner_id, body.document_id
        )
        similarity = max(similarity, other or similarity)
    search_ms = round(_ms(start) + topic_ms, 1)

    chunks = await reranker.rerank(question, chunks)
    # The overviews answer requests that resemble no single passage ("What are the key points?").
    irrelevant = not chunks or similarity is None or similarity < settings.min_dense_similarity
    no_answer = off_topic or (irrelevant and not overviews)
    chunks = [*overviews, *chunks]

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
        "retrieved %d chunks (best similarity %s, topic score %s, overviews=%d, rewritten=%s, "
        "follow_up=%s, off_topic=%s, no_answer=%s)",
        len(chunks),
        None if similarity is None else round(similarity, 3),
        None if topic is None else round(topic.score, 3),
        len(overviews),
        rewritten is not None,
        follow_up is not None,
        off_topic,
        no_answer,
    )
    return Retrieval(
        asked,
        chunks,
        reranker.reranked,
        no_answer,
        encode_ms,
        search_ms,
        debug,
        OFF_TOPIC if off_topic else None,
        checked.masked,
        question if follow_up else rewritten,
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
                generated=c.chunk.generated,
            )
            for c in citations
        ],
        reranked=r.reranked,
        no_answer=r.no_answer,
        guardrail=GuardrailResult(guard=r.block.guard, message=r.block.message)
        if r.block
        else None,
        masked_pii=list(r.masked),
        rewritten_question=r.rewritten,
        timings=Timings(encode=r.encode_ms, search=r.search_ms, generation=generation_ms),
        debug=r.debug,
    )


def _sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream(r: Retrieval, deltas: AsyncIterator[str] | None) -> AsyncIterator[str]:
    """Events: `token` {text} ... then `done` (the full ChatResponse) or `error` {detail}.

    `deltas` is the generated answer; None when there is nothing to generate.
    """
    start = time.perf_counter()
    if deltas is None:
        yield _sse("token", {"text": r.refusal})
        yield _sse("done", _response(r, r.refusal, 0.0).model_dump(mode="json"))
        return
    parts: list[str] = []
    try:
        async for delta in deltas:
            parts.append(delta)
            yield _sse("token", {"text": delta})
    except UsageLimitError as exc:  # on a retry: too late for a 429
        yield _sse("error", {"detail": exc.detail, "request_id": request_id_var.get()})
        return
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
    llm = MeteredLLM(request.app.state.llm, request.app.state.usage_limiter, user.id)
    try:
        retrieval = await _retrieve(request, settings, session, user.id, body, llm)
    except LLMError as exc:  # the injection check needed a second opinion
        logger.error("guardrail llm call failed: %s", exc)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "The language model is unavailable"
        ) from None

    if body.stream:
        deltas = None
        if not retrieval.no_answer:
            deltas = await llm.start_stream(*build_prompt(retrieval.question, retrieval.chunks))
        return StreamingResponse(
            _stream(retrieval, deltas),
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
