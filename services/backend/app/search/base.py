"""The search index as the app sees it: two namespaces of rows, searched by vector.

Implementations: Pinecone (pinecone_store.py) and a fake in Redis for tests and CI (fake.py).
The API uses the async `SearchStore`; the worker uses the blocking `SearchWriter`.

Filters use Pinecone's syntax. Every search by a user starts from `owner_filter`.
"""

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.rag.embeddings import TokenWeights

CHUNKS = "chunks"  # document chunks, with dense and sparse vectors
TOPICS = "topics"  # the topical guardrail's examples and the overviews, dense only

DENSE_FIELD = "dense_embedding"
SPARSE_FIELD = "sparse_embedding"
MAX_SPARSE_VALUES = 2048  # Pinecone's limit per vector

Filter = dict[str, Any]
Row = dict[str, Any]
Query = list[float] | TokenWeights  # a dense vector, or token weights


@dataclass(frozen=True)
class Hit:
    id: str
    score: float  # cosine similarity for one dense query; only an order when fused
    fields: dict[str, Any]


@dataclass(frozen=True)
class Rrf:
    """Reciprocal rank fusion of several queries."""

    window: int  # results each query contributes
    rank_constant: int


class SearchStore(Protocol):
    async def ready(self) -> None:
        """Raises unless the index can be searched."""

    async def search(
        self,
        namespace: str,
        queries: Sequence[Query],
        where: Filter,
        top_k: int,
        fields: Sequence[str] = (),
        rrf: Rrf | None = None,
    ) -> list[Hit]:
        """Best first. More than one query needs `rrf`."""
        ...

    async def fetch(self, namespace: str, where: Filter, fields: Sequence[str]) -> list[Hit]:
        """The matching rows, ordered by position. For a few rows: at most 1,000."""
        ...

    async def delete_document(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> None: ...

    async def close(self) -> None: ...


class SearchWriter(Protocol):
    def replace(self, namespace: str, document_id: uuid.UUID, rows: Sequence[Row]) -> None:
        """Make `rows` the document's only rows; returns when they can be searched.

        Adds `document_id` and `position` (the row's place in the list) to each row.
        """

    def fetch_rows(
        self, namespace: str, document_id: uuid.UUID, count: int, fields: Sequence[str]
    ) -> list[Hit]:
        """The document's first `count` rows, in order. Rows that do not exist are left out."""
        ...

    def delete(self, namespace: str, document_id: uuid.UUID) -> None: ...

    def close(self) -> None: ...


def all_of(*conditions: Filter) -> Filter:
    return conditions[0] if len(conditions) == 1 else {"$and": list(conditions)}


def document_filter(document_id: uuid.UUID | str) -> Filter:
    return {"document_id": {"$eq": str(document_id)}}


def owner_filter(owner_id: uuid.UUID, document_id: uuid.UUID | str | None = None) -> Filter:
    """Always the caller's rows; with `document_id`, only that document's."""
    owner = {"owner_id": {"$eq": str(owner_id)}}
    return owner if document_id is None else all_of(owner, document_filter(document_id))


def row_id(document_id: uuid.UUID | str, position: int) -> str:
    return f"{document_id}:{position}"


def numbered(document_id: uuid.UUID, rows: Sequence[Row]) -> list[Row]:
    """Rows with their id, document and position. Pinecone stores no nulls: they are left out."""
    return [
        {
            "_id": row_id(document_id, i),
            "document_id": str(document_id),
            "position": i,
            **{name: value for name, value in row.items() if value is not None},
        }
        for i, row in enumerate(rows)
    ]


def _token_index(token: str) -> int:
    return int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big")


def to_sparse_values(weights: TokenWeights) -> dict[str, list[Any]]:
    """Pinecone names sparse dimensions by 32-bit numbers, so tokens are hashed.

    Two of the model's 30,000 tokens rarely share a number; then their weights add up.
    """
    values: dict[int, float] = {}
    heaviest = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_SPARSE_VALUES]
    for token, weight in heaviest:
        index = _token_index(token)
        values[index] = values.get(index, 0.0) + weight
    return {"indices": list(values), "values": list(values.values())}
