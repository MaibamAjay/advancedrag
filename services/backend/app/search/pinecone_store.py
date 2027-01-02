"""Search in Pinecone: one document index for chunks and topics, in two namespaces.

Pinecone is eventually consistent, so a write is visible a few seconds later. `replace` waits for
it: a document is only marked ready once it can be searched.
"""

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Sequence
from typing import Any

from pinecone import (
    AsyncPinecone,
    DenseVectorQuery,
    NotFoundError,
    Pinecone,
    PineconeConnectionError,
    PineconeTimeoutError,
    RateLimitError,
    RetryConfig,
    RrfFusion,
    ServiceError,
    SparseVectorQuery,
)
from pinecone.models.documents.responses import FetchDocumentsResponse

from app.config import CommonSettings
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
    all_of,
    document_filter,
    numbered,
    owner_filter,
    to_sparse_values,
)

logger = logging.getLogger(__name__)

TIMEOUT_S = 10.0
RETRIES = RetryConfig(max_retries=2, max_wait=5.0)
UPSERT_BATCH = 50  # about 25 KB a chunk; the SDK halves a batch over Pinecone's 2 MB
FETCH_PAGE = 200
VISIBLE_TIMEOUT_S = 120.0
VISIBLE_POLL_S = 2.0
READY_CACHE_S = 60.0  # the health check runs every 10 s: do not call Pinecone each time

# Worth another try later; anything else (a wrong key, a full index) is not.
TRANSIENT_ERRORS = (PineconeConnectionError, PineconeTimeoutError, RateLimitError, ServiceError)


def _api_key(settings: CommonSettings) -> str:
    key = settings.pinecone_api_key
    return key.get_secret_value() if key else ""


def make_client(settings: CommonSettings) -> Pinecone:
    return Pinecone(api_key=_api_key(settings), timeout=TIMEOUT_S, retry_config=RETRIES)


def _score_by(query: Query) -> DenseVectorQuery | SparseVectorQuery:
    if isinstance(query, dict):
        return SparseVectorQuery(field=SPARSE_FIELD, sparse_values=to_sparse_values(query))
    return DenseVectorQuery(field=DENSE_FIELD, values=query)


def _search_args(
    queries: Sequence[Query], where: Filter, top_k: int, fields: Sequence[str], rrf: Rrf | None
) -> dict[str, Any]:
    args: dict[str, Any] = {
        "score_by": [_score_by(q) for q in queries],
        "filter": where,
        "top_k": top_k,
        "include_fields": list(fields),
    }
    if len(queries) > 1:
        if rrf is None:
            raise ValueError("several queries need rrf")
        # Pinecone requires a window of at least top_k.
        args["fusion"] = RrfFusion(window=max(rrf.window, top_k), rank_constant=rrf.rank_constant)
    return args


def _fetch_args(where: Filter, fields: Sequence[str], token: str | None) -> dict[str, Any]:
    # An empty list would return every field, vectors included.
    names = list({*fields, "position"})
    args = {"filter": where, "include_fields": names, "limit": FETCH_PAGE}
    return args | ({"pagination_token": token} if token else {})


def _page(response: FetchDocumentsResponse) -> tuple[list[Hit], str | None]:
    hits = [Hit(id_, 0.0, doc.to_dict()) for id_, doc in response.documents.items()]
    return hits, response.pagination.next if response.pagination else None


def _by_position(hits: list[Hit]) -> list[Hit]:
    return sorted(hits, key=lambda h: h.fields["position"])


class PineconeStore:
    """For the API."""

    def __init__(self, settings: CommonSettings, host: str = "") -> None:
        self.name = settings.pinecone_index
        self.host = host
        self.client = AsyncPinecone(
            api_key=_api_key(settings), timeout=TIMEOUT_S, retry_config=RETRIES
        )
        self.index: Any = None
        self._ready_until = 0.0

    async def open(self) -> "PineconeStore":
        target = {"host": self.host} if self.host else {"name": self.name}
        self.index = await self.client.index(**target)
        return self

    async def ready(self) -> None:
        if time.monotonic() < self._ready_until:
            return
        description = await self.client.indexes.describe(self.name)
        if not description.status.ready:
            raise RuntimeError(f"Pinecone index {self.name} is not ready")
        self._ready_until = time.monotonic() + READY_CACHE_S

    async def search(
        self,
        namespace: str,
        queries: Sequence[Query],
        where: Filter,
        top_k: int,
        fields: Sequence[str] = (),
        rrf: Rrf | None = None,
    ) -> list[Hit]:
        args = _search_args(queries, where, top_k, fields, rrf)
        try:
            response = await self.index.documents.search(namespace=namespace, **args)
        except NotFoundError:  # a namespace exists from its first row on
            return []
        return [Hit(m.id, float(m.score or 0.0), m.to_dict()) for m in response.matches]

    async def fetch(self, namespace: str, where: Filter, fields: Sequence[str]) -> list[Hit]:
        hits: list[Hit] = []
        token: str | None = None
        while True:
            try:
                response = await self.index.documents.fetch(
                    namespace=namespace, **_fetch_args(where, fields, token)
                )
            except NotFoundError:
                return []
            page, token = _page(response)
            hits += page
            if not token:
                return _by_position(hits)

    async def delete_document(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> None:
        async def delete(namespace: str) -> None:
            with contextlib.suppress(NotFoundError):
                await self.index.documents.delete(
                    namespace=namespace, filter=owner_filter(owner_id, document_id)
                )

        await asyncio.gather(delete(CHUNKS), delete(TOPICS))

    async def close(self) -> None:
        if self.index is not None:
            await self.index.close()
        await self.client.close()


class PineconeWriter:
    """For the worker."""

    def __init__(self, settings: CommonSettings, host: str = "") -> None:
        self.client = make_client(settings)
        target = {"host": host} if host else {"name": settings.pinecone_index}
        self.index: Any = self.client.index(**target)

    def replace(self, namespace: str, document_id: uuid.UUID, rows: Sequence[Row]) -> None:
        documents = numbered(document_id, rows)
        for document in documents:
            if weights := document.pop(SPARSE_FIELD, None):
                document[SPARSE_FIELD] = to_sparse_values(weights)
        result = self.index.documents.batch_upsert(
            namespace=namespace,
            documents=documents,
            batch_size=UPSERT_BATCH,
            show_progress=False,
        )
        if result.errors:
            raise result.errors[0].error
        # The upsert replaced rows with the same position; only a longer old version leaves more.
        # Deleting first could also remove the new rows: both are applied later, by Pinecone.
        stale = all_of(document_filter(document_id), {"position": {"$gte": len(rows)}})
        with contextlib.suppress(NotFoundError):
            self.index.documents.delete(namespace=namespace, filter=stale)
        self._wait_until_visible(namespace, document_id, len(rows))

    def _wait_until_visible(self, namespace: str, document_id: uuid.UUID, count: int) -> None:
        deadline = time.monotonic() + VISIBLE_TIMEOUT_S
        while (found := len(self.fetch(namespace, document_filter(document_id), ()))) != count:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Pinecone shows {found} of {count} rows of {document_id}")
            time.sleep(VISIBLE_POLL_S)

    def fetch(self, namespace: str, where: Filter, fields: Sequence[str]) -> list[Hit]:
        hits: list[Hit] = []
        token: str | None = None
        while True:
            try:
                response = self.index.documents.fetch(
                    namespace=namespace, **_fetch_args(where, fields, token)
                )
            except NotFoundError:
                return []
            page, token = _page(response)
            hits += page
            if not token:
                return _by_position(hits)

    def delete(self, namespace: str, document_id: uuid.UUID) -> None:
        with contextlib.suppress(NotFoundError):
            self.index.documents.delete(namespace=namespace, filter=document_filter(document_id))

    def close(self) -> None:
        self.index.close()
        self.client.close()
