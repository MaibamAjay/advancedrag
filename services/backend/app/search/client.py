"""OpenSearch client factory."""

from opensearchpy import AsyncOpenSearch

from app.config import CommonSettings

REQUEST_TIMEOUT_S = 10


def make_async_client(settings: CommonSettings) -> AsyncOpenSearch:
    auth = None
    if settings.opensearch_user and settings.opensearch_password:
        auth = (settings.opensearch_user, settings.opensearch_password.get_secret_value())
    return AsyncOpenSearch(
        hosts=[settings.opensearch_url], http_auth=auth, timeout=REQUEST_TIMEOUT_S
    )
