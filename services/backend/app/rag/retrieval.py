"""Query side of retrieval: the OpenSearch hybrid query, hit mapping.

One `hybrid` query against the `chunks` alias, run through the `hybrid-rrf` search
pipeline, which fuses two ranked lists with RRF:
  1. `knn` on `dense_embedding` (k = CANDIDATES_PER_QUERY)
  2. `neural_sparse` on `sparse_embedding` with precomputed `query_tokens`
A rewritten question adds the same two sub-queries. All of them carry the owner filter: a user
only ever retrieves their own chunks.
An optional document id narrows that further to one of the user's documents.
"""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from opensearchpy import AsyncOpenSearch

from app.rag.embeddings import TokenWeights

# Never returned in hits: large, and not needed for answers or citations.
EXCLUDED_SOURCE_FIELDS = ["dense_embedding", "sparse_embedding", "context_text"]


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


def owner_filter(owner_id: UUID, document_id: UUID | str | None = None) -> dict[str, Any]:
    """Always the caller's chunks; with `document_id`, only that document's chunks."""
    owner = {"term": {"owner_id": str(owner_id)}}
    if document_id is None:
        return owner
    return {"bool": {"filter": [owner, {"term": {"document_id": str(document_id)}}]}}


def dense_subquery(
    vector: list[float], owner_id: UUID, k: int, document_id: UUID | str | None = None
) -> dict[str, Any]:
    return {
        "knn": {
            "dense_embedding": {
                "vector": vector,
                "k": k,
                "filter": owner_filter(owner_id, document_id),
            }
        }
    }


def sparse_subquery(
    tokens: TokenWeights, owner_id: UUID, document_id: UUID | None = None
) -> dict[str, Any]:
    if not tokens:  # e.g. a question of only special characters: match nothing on this side
        must: dict[str, Any] = {"match_none": {}}
    else:
        must = {"neural_sparse": {"sparse_embedding": {"query_tokens": tokens}}}
    return {"bool": {"must": [must], "filter": [owner_filter(owner_id, document_id)]}}


def build_hybrid_query(
    vector: list[float],
    tokens: TokenWeights,
    owner_id: UUID,
    *,
    size: int,
    candidates: int,
    document_id: UUID | None = None,
    rewritten: tuple[list[float], TokenWeights] | None = None,
) -> dict[str, Any]:
    """With `rewritten`, both versions of the question are searched and fused."""
    versions = [(vector, tokens), *([rewritten] if rewritten else [])]
    return {
        "size": size,
        "_source": {"excludes": EXCLUDED_SOURCE_FIELDS},
        "query": {
            "hybrid": {
                # Each sub-query contributes up to `candidates` results to the RRF fusion.
                "pagination_depth": candidates,
                "queries": [
                    query
                    for dense, sparse in versions
                    for query in (
                        dense_subquery(dense, owner_id, candidates, document_id),
                        sparse_subquery(sparse, owner_id, document_id),
                    )
                ],
            }
        },
    }


def map_hits(response: dict[str, Any]) -> list[RetrievedChunk]:
    chunks = []
    for hit in response["hits"]["hits"]:
        src = hit["_source"]
        chunks.append(
            RetrievedChunk(
                chunk_id=hit["_id"],
                document_id=src["document_id"],
                filename=src["filename"],
                chunk_index=src["chunk_index"],
                page_from=src.get("page_from"),
                page_to=src.get("page_to"),
                headings=tuple(src.get("headings") or ()),
                text=src["text"],
                score=float(hit.get("_score") or 0.0),
            )
        )
    return chunks


async def hybrid_search(
    client: AsyncOpenSearch, index: str, pipeline: str, body: dict[str, Any]
) -> list[RetrievedChunk]:
    response = await client.search(index=index, body=body, params={"search_pipeline": pipeline})
    return map_hits(response)


async def best_dense_similarity(
    client: AsyncOpenSearch,
    index: str,
    vector: list[float],
    owner_id: UUID,
    document_id: UUID | None = None,
) -> float | None:
    """Cosine similarity of the caller's closest chunk, or None when they have no chunks.

    OpenSearch reports knn `cosinesimil` scores as (1 + cosine) / 2.
    """
    response = await client.search(
        index=index,
        body={
            "size": 1,
            "_source": False,
            "query": dense_subquery(vector, owner_id, 1, document_id),
        },
    )
    hits = response["hits"]["hits"]
    return 2 * float(hits[0]["_score"]) - 1 if hits else None


async def subquery_ranks(
    client: AsyncOpenSearch, index: str, subquery: dict[str, Any], size: int
) -> dict[str, int]:
    """Chunk id -> 1-based rank for one sub-query run alone (debug mode, for tuning)."""
    response = await client.search(
        index=index, body={"size": size, "_source": False, "query": subquery}
    )
    return {hit["_id"]: rank for rank, hit in enumerate(response["hits"]["hits"], start=1)}
