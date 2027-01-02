"""Create the Pinecone index if missing, and check that it fits the embedding model.

The backend and the worker do this at startup. By hand: `python -m app.search.setup`
(make search-init).
"""

import logging
import time

from pinecone import ConflictError, Pinecone, SchemaBuilder

from app.config import CommonSettings, get_common_settings
from app.search.base import DENSE_FIELD, SPARSE_FIELD
from app.search.pinecone_store import make_client

logger = logging.getLogger(__name__)

CREATE_TIMEOUT_S = 180


class SearchSetupError(RuntimeError):
    pass


def _create(client: Pinecone, settings: CommonSettings) -> None:
    # Only searched fields are declared; Pinecone indexes the others for filters by itself.
    schema = (
        SchemaBuilder()
        .add_dense_vector_field(DENSE_FIELD, dimension=settings.dense_dim, metric="cosine")
        .add_sparse_vector_field(SPARSE_FIELD)
        .build()
    )
    try:
        client.indexes.create(
            name=settings.pinecone_index,
            schema=schema,
            deployment={
                "deployment_type": "managed",
                "cloud": settings.pinecone_cloud,
                "region": settings.pinecone_region,
            },
            timeout=-1,  # waited for below, also when the other process created it
        )
        logger.info("created Pinecone index %s", settings.pinecone_index)
    except ConflictError:  # the backend and the worker start together
        logger.info("Pinecone index %s was just created", settings.pinecone_index)


def ensure_search(settings: CommonSettings) -> None:
    """Idempotent. Blocking: the API runs it in a thread."""
    if settings.search_provider == "fake":
        return
    name = settings.pinecone_index
    with make_client(settings) as client:
        if not client.indexes.exists(name):
            _create(client, settings)
        deadline = time.monotonic() + CREATE_TIMEOUT_S
        while not (index := client.indexes.describe(name)).status.ready:
            if time.monotonic() > deadline:
                raise SearchSetupError(f"Pinecone index {name} is not ready: try again later")
            time.sleep(2)
        fields = index.schema.fields if index.schema else {}
    if not {DENSE_FIELD, SPARSE_FIELD} <= set(fields):
        raise SearchSetupError(
            f"Pinecone index {name!r} was not created by this app. "
            "Set PINECONE_INDEX to a new name."
        )
    dimension = getattr(fields[DENSE_FIELD], "dimension", None)
    if dimension != settings.dense_dim:
        raise SearchSetupError(
            f"Pinecone index {name!r} has dense dimension {dimension} but "
            f"DENSE_DIM={settings.dense_dim}. A different embedding model needs a new index: set "
            "PINECONE_INDEX to a new name, then run `python -m app.worker.reindex`."
        )


if __name__ == "__main__":
    common = get_common_settings()
    ensure_search(common)
    print(f"OK: {common.search_provider} index {common.pinecone_index}")
