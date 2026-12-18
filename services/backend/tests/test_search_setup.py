"""Index, alias and RRF pipeline setup against a real OpenSearch."""

import asyncio
import os

import pytest
from opensearchpy import AsyncOpenSearch

from app.config import CommonSettings, get_common_settings
from app.search.setup import (
    SearchSetupError,
    check_search_ready,
    ensure_search,
    physical_index,
)


def run(coro_factory):
    async def wrapper():
        client = AsyncOpenSearch(hosts=[os.environ["OPENSEARCH_URL"]], timeout=10)
        try:
            return await coro_factory(client)
        finally:
            await client.close()

    return asyncio.run(wrapper())


def test_ensure_search_creates_index_alias_and_pipeline(clean_search: None) -> None:
    settings = get_common_settings()

    async def scenario(client: AsyncOpenSearch) -> dict:
        with pytest.raises(SearchSetupError):
            await check_search_ready(client, settings)
        await ensure_search(client, settings)
        await ensure_search(client, settings)  # idempotent
        await check_search_ready(client, settings)
        aliases = await client.indices.get_alias(name=settings.opensearch_index)
        mapping = await client.indices.get_mapping(index=settings.opensearch_index)
        pipeline = await client.transport.perform_request(
            "GET", f"/_search/pipeline/{settings.opensearch_pipeline}"
        )
        return {"aliases": aliases, "mapping": mapping, "pipeline": pipeline}

    result = run(scenario)
    index = physical_index(settings.opensearch_index)
    assert list(result["aliases"]) == [index]
    props = result["mapping"][index]["mappings"]["properties"]
    assert props["dense_embedding"]["type"] == "knn_vector"
    assert props["dense_embedding"]["dimension"] == settings.dense_dim
    assert props["sparse_embedding"]["type"] == "rank_features"
    assert props["owner_id"]["type"] == "keyword"
    processor = result["pipeline"][settings.opensearch_pipeline]["phase_results_processors"][0]
    combination = processor["score-ranker-processor"]["combination"]
    assert combination["technique"] == "rrf"
    assert combination["rank_constant"] == settings.rrf_k


def test_dimension_mismatch_refuses_to_start(clean_search: None) -> None:
    settings = get_common_settings()
    other: CommonSettings = settings.model_copy(update={"dense_dim": settings.dense_dim + 1})

    async def scenario(client: AsyncOpenSearch) -> None:
        await ensure_search(client, settings)
        with pytest.raises(SearchSetupError, match="dense dimension"):
            await ensure_search(client, other)

    run(scenario)
