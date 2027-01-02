"""Query side of retrieval: the hybrid query and hit mapping.

One search in the chunks namespace ranks by the dense vector and by the sparse token weights, and
fuses the two lists with RRF. A rewritten question adds the same two queries. Every search carries
the owner filter: a user only ever retrieves their own chunks. An optional document id narrows
that further to one of the user's documents.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from app.rag.embeddings import TokenWeights
from app.search.base import CHUNKS, Hit, Query, Rrf, SearchStore, owner_filter

CHUNK_FIELDS = ("document_id", "filename", "position", "page_from", "page_to", "headings", "text")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    page_from: int | None
    page_to: int | None
    headings: tuple[str, ...]
    text: str
    score: float
    generated: bool = False  # an AI-written overview, not the document's own words


def _page(value: float | None) -> int | None:
    return None if value is None else int(value)  # Pinecone stores every number as a float


def to_chunk(hit: Hit) -> RetrievedChunk:
    fields = hit.fields
    return RetrievedChunk(
        chunk_id=hit.id,
        document_id=fields["document_id"],
        filename=fields["filename"],
        chunk_index=int(fields["position"]),
        page_from=_page(fields.get("page_from")),
        page_to=_page(fields.get("page_to")),
        headings=tuple(fields.get("headings") or ()),
        text=fields["text"],
        score=hit.score,
    )


async def hybrid_search(
    store: SearchStore,
    versions: Sequence[tuple[list[float], TokenWeights]],
    owner_id: UUID,
    *,
    size: int,
    rrf: Rrf,
    document_id: UUID | None = None,
) -> list[RetrievedChunk]:
    """`versions`: the question as (dense, sparse), and a rewritten one if there is one."""
    queries: list[Query] = []
    for dense, sparse in versions:
        queries.append(dense)
        if sparse:  # empty for e.g. a question of only special characters
            queries.append(sparse)
    hits = await store.search(
        CHUNKS, queries, owner_filter(owner_id, document_id), size, CHUNK_FIELDS, rrf
    )
    return [to_chunk(hit) for hit in hits]


async def best_dense_similarity(
    store: SearchStore, vector: list[float], owner_id: UUID, document_id: UUID | None = None
) -> float | None:
    """Cosine similarity of the caller's closest chunk, or None when they have no chunks."""
    hits = await store.search(CHUNKS, [vector], owner_filter(owner_id, document_id), 1)
    return hits[0].score if hits else None


async def query_ranks(
    store: SearchStore, query: Query, owner_id: UUID, size: int, document_id: UUID | None = None
) -> dict[str, int]:
    """Chunk id -> 1-based rank for one query run alone (debug mode, for tuning)."""
    if not query:
        return {}
    hits = await store.search(CHUNKS, [query], owner_filter(owner_id, document_id), size)
    return {hit.id: rank for rank, hit in enumerate(hits, start=1)}
