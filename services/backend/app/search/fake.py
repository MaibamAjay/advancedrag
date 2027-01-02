"""The search index for tests and the end-to-end CI run: rows in Redis, compared one by one.

In Redis because the API and the worker are separate processes. Never for real data: every search
reads the whole namespace.
"""

import asyncio
import json
import uuid
from collections.abc import Sequence
from typing import Any

from redis import Redis

from app.search.base import (
    CHUNKS,
    DENSE_FIELD,
    SPARSE_FIELD,
    TOPICS,
    Filter,
    Hit,
    Query,
    Row,
    Rrf,
    document_filter,
    numbered,
    owner_filter,
)


def _matches(row: Row, where: Filter) -> bool:
    for name, condition in where.items():
        if name == "$and":
            if not all(_matches(row, part) for part in condition):
                return False
            continue
        ((operator, wanted),) = condition.items()
        value = row.get(name)
        if operator == "$eq":
            ok = value == wanted
        elif operator == "$in":
            ok = value in wanted
        else:
            raise ValueError(f"operator {operator} is not supported by the fake index")
        if not ok:
            return False
    return True


def _score(row: Row, query: Query) -> float | None:
    """None: not a result."""
    if isinstance(query, dict):
        stored = row.get(SPARSE_FIELD) or {}
        score = sum(weight * stored.get(token, 0.0) for token, weight in query.items())
        return score if score > 0 else None
    # The encoders return normalized vectors, so this is the cosine similarity.
    return sum(a * b for a, b in zip(query, row[DENSE_FIELD], strict=True))


class FakeWriter:
    def __init__(self, redis_url: str) -> None:
        self.redis = Redis.from_url(redis_url, socket_timeout=5, decode_responses=True)

    def _rows(self, namespace: str, where: Filter) -> list[Row]:
        stored: Any = self.redis.hvals(f"fake-search:{namespace}")
        return [row for row in map(json.loads, stored) if _matches(row, where)]

    def _delete(self, namespace: str, where: Filter) -> None:
        if ids := [row["_id"] for row in self._rows(namespace, where)]:
            self.redis.hdel(f"fake-search:{namespace}", *ids)

    def replace(self, namespace: str, document_id: uuid.UUID, rows: Sequence[Row]) -> None:
        self.delete(namespace, document_id)
        stored = {row["_id"]: json.dumps(row) for row in numbered(document_id, rows)}
        self.redis.hset(f"fake-search:{namespace}", mapping=stored)

    def fetch(self, namespace: str, where: Filter, fields: Sequence[str] = ()) -> list[Hit]:
        rows = sorted(self._rows(namespace, where), key=lambda row: row["position"])
        return [Hit(row["_id"], 0.0, row) for row in rows]

    def fetch_rows(
        self, namespace: str, document_id: uuid.UUID, count: int, fields: Sequence[str]
    ) -> list[Hit]:
        return self.fetch(namespace, document_filter(document_id))[:count]

    def delete(self, namespace: str, document_id: uuid.UUID) -> None:
        self._delete(namespace, document_filter(document_id))

    def search(
        self, namespace: str, queries: Sequence[Query], where: Filter, top_k: int, rrf: Rrf | None
    ) -> list[Hit]:
        rows = {row["_id"]: row for row in self._rows(namespace, where)}
        scores: dict[str, float] = {}
        for query in queries:
            scored = ((id_, _score(row, query)) for id_, row in rows.items())
            ranked = sorted(((id_, s) for id_, s in scored if s is not None), key=lambda r: -r[1])
            if len(queries) == 1:
                scores = dict(ranked)
                break
            if rrf is None:
                raise ValueError("several queries need rrf")
            for rank, (id_, _) in enumerate(ranked[: rrf.window], start=1):
                scores[id_] = scores.get(id_, 0.0) + 1 / (rrf.rank_constant + rank)
        best = sorted(scores.items(), key=lambda item: -item[1])[:top_k]
        return [Hit(id_, score, rows[id_]) for id_, score in best]

    def close(self) -> None:
        self.redis.close()


class FakeStore:
    def __init__(self, redis_url: str) -> None:
        self.sync = FakeWriter(redis_url)

    async def ready(self) -> None:
        await asyncio.to_thread(self.sync.redis.ping)

    async def search(
        self,
        namespace: str,
        queries: Sequence[Query],
        where: Filter,
        top_k: int,
        fields: Sequence[str] = (),
        rrf: Rrf | None = None,
    ) -> list[Hit]:
        return await asyncio.to_thread(self.sync.search, namespace, queries, where, top_k, rrf)

    async def fetch(self, namespace: str, where: Filter, fields: Sequence[str]) -> list[Hit]:
        return await asyncio.to_thread(self.sync.fetch, namespace, where)

    async def delete_document(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> None:
        for namespace in (CHUNKS, TOPICS):
            await asyncio.to_thread(
                self.sync._delete, namespace, owner_filter(owner_id, document_id)
            )

    async def close(self) -> None:
        self.sync.close()
