"""The search index for SEARCH_PROVIDER."""

from app.config import CommonSettings
from app.search.base import SearchStore, SearchWriter
from app.search.fake import FakeStore, FakeWriter
from app.search.pinecone_store import PineconeStore, PineconeWriter


async def open_store(settings: CommonSettings) -> SearchStore:
    if settings.search_provider == "fake":
        return FakeStore(settings.redis_url)
    return await PineconeStore(settings).open()


def open_writer(settings: CommonSettings) -> SearchWriter:
    if settings.search_provider == "fake":
        return FakeWriter(settings.redis_url)
    return PineconeWriter(settings)
