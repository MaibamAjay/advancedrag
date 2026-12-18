"""Rerank hook. The base has no reranker: the fused list passes through unchanged.

A separate reranker service (cross-encoder) plugs in here later by implementing
`Reranker`; responses report `reranked` so clients and evals can tell.
"""

from collections.abc import Sequence
from typing import Protocol

from app.rag.retrieval import RetrievedChunk


class Reranker(Protocol):
    reranked: bool

    async def rerank(
        self, question: str, chunks: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]: ...


class NoopReranker:
    reranked = False

    async def rerank(self, question: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        return list(chunks)
