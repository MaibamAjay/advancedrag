"""Create the chunk and topic indexes, their aliases and the hybrid RRF pipeline if missing.

The app reads and writes through the alias (`chunks`), never the physical index
(`chunks_v1`). A mapping change means a new `chunks_v2` index, a reindex, then
moving the alias.

Run by hand: `python -m app.search.setup` (make search-init).
"""

import asyncio
import logging
from typing import Any

from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import NotFoundError, RequestError

from app.config import CommonSettings, get_common_settings
from app.search.client import make_async_client

logger = logging.getLogger(__name__)

INDEX_VERSION = 1


class SearchSetupError(RuntimeError):
    pass


def physical_index(alias: str) -> str:
    return f"{alias}_v{INDEX_VERSION}"


def index_body(settings: CommonSettings) -> dict[str, Any]:
    keyword = {"type": "keyword"}
    integer = {"type": "integer"}
    return {
        # One node: no replicas. Add replicas when the cluster has more nodes.
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
        "mappings": {
            "dynamic": "strict",
            "properties": {
                "document_id": keyword,
                "owner_id": keyword,
                "filename": keyword,
                "chunk_index": integer,
                "page_from": integer,
                "page_to": integer,
                "token_count": integer,
                "headings": keyword,
                "text": {"type": "text"},  # shown in citations
                "context_text": {"type": "text"},  # headings + text: what was embedded
                "dense_embedding": {
                    "type": "knn_vector",
                    "dimension": settings.dense_dim,
                    "space_type": "cosinesimil",
                    "method": {"name": "hnsw", "engine": "faiss"},
                },
                "sparse_embedding": {"type": "rank_features"},
            },
        },
    }


def topics_index_body(settings: CommonSettings) -> dict[str, Any]:
    """What the topical guardrail compares against, and the overviews (app/rag/topics.py)."""
    properties = index_body(settings)["mappings"]["properties"]
    return {
        "settings": index_body(settings)["settings"],
        "mappings": {
            "dynamic": "strict",
            "properties": {
                "document_id": properties["document_id"],
                "owner_id": properties["owner_id"],
                "kind": {"type": "keyword"},  # question, overview or unrelated
                "position": {"type": "integer"},
                "topic": {"type": "text"},
                "question": {"type": "text"},
                "text": {"type": "text"},  # overview only
                "dense_embedding": properties["dense_embedding"],
            },
        },
    }


def pipeline_body(settings: CommonSettings) -> dict[str, Any]:
    return {
        "description": "Hybrid search: fuse dense (knn) and sparse (neural_sparse) with RRF",
        "phase_results_processors": [
            {
                "score-ranker-processor": {
                    "combination": {"technique": "rrf", "rank_constant": settings.rrf_k}
                }
            }
        ],
    }


async def _mapped_dense_dim(client: AsyncOpenSearch, alias: str) -> int:
    mappings = await client.indices.get_mapping(index=alias)
    for index_mapping in mappings.values():
        return int(index_mapping["mappings"]["properties"]["dense_embedding"]["dimension"])
    raise SearchSetupError(f"alias {alias!r} points to no index")


async def _ensure_index(client: AsyncOpenSearch, alias: str, body: dict[str, Any]) -> None:
    if not await client.indices.exists_alias(name=alias):
        index = physical_index(alias)
        try:
            await client.indices.create(index=index, body=body)
            logger.info("created index %s", index)
        except RequestError as exc:
            if exc.error != "resource_already_exists_exception":
                raise
        await client.indices.put_alias(index=index, name=alias)
        logger.info("alias %s -> %s", alias, index)


async def ensure_search(client: AsyncOpenSearch, settings: CommonSettings) -> None:
    """Idempotent: create what is missing, update the pipeline, check the vector dimension."""
    alias = settings.opensearch_index
    await _ensure_index(client, alias, index_body(settings))
    topics = topics_index_body(settings)
    await _ensure_index(client, settings.topics_index, topics)

    # PUT is an upsert, so a changed RRF_K takes effect on restart.
    await client.transport.perform_request(
        "PUT", f"/_search/pipeline/{settings.opensearch_pipeline}", body=pipeline_body(settings)
    )

    mapped = await _mapped_dense_dim(client, alias)
    if mapped != settings.dense_dim:
        raise SearchSetupError(
            f"index {alias!r} has dense dimension {mapped} but DENSE_DIM={settings.dense_dim}. "
            "A different embedding model needs a new index (chunks_v2), a reindex and an "
            "alias move."
        )
    # Adds fields that an older index lacks; the existing ones are unchanged.
    await client.indices.put_mapping(index=settings.topics_index, body=topics["mappings"])


async def check_search_ready(client: AsyncOpenSearch, settings: CommonSettings) -> None:
    """Raise unless the alias and the search pipeline exist (used by /api/health)."""
    for alias in (settings.opensearch_index, settings.topics_index):
        if not await client.indices.exists_alias(name=alias):
            raise SearchSetupError(f"index alias {alias} missing")
    try:
        await client.transport.perform_request(
            "GET", f"/_search/pipeline/{settings.opensearch_pipeline}"
        )
    except NotFoundError:
        raise SearchSetupError("search pipeline missing") from None


async def _main() -> None:
    settings = get_common_settings()
    client = make_async_client(settings)
    try:
        await ensure_search(client, settings)
    finally:
        await client.close()
    print(
        f"OK: alias {settings.opensearch_index} -> {physical_index(settings.opensearch_index)}, "
        f"pipeline {settings.opensearch_pipeline} (rrf rank_constant={settings.rrf_k})"
    )


if __name__ == "__main__":
    asyncio.run(_main())
