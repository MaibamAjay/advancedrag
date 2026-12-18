"""FastAPI app factory: settings, shared clients, routers.

Middleware (request id, JSON access log, error handler) arrives in milestone 2.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text

from app.api import health
from app.api.health import Probe
from app.clients.redis import make_async_redis
from app.config import ApiSettings, get_api_settings
from app.db.engine import make_async_engine
from app.search.client import make_async_client

logger = logging.getLogger(__name__)


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or get_api_settings()
    logging.basicConfig(level=settings.log_level.upper())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_async_engine(settings.database_url)
        redis = make_async_redis(settings.redis_url)
        opensearch = make_async_client(settings)

        async def check_db() -> None:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))

        async def check_redis() -> None:
            await redis.ping()

        async def check_opensearch() -> None:
            info = await opensearch.cluster.health()
            if info.get("status") == "red":
                raise RuntimeError("cluster status red")

        probes: dict[str, Probe] = {
            "db": check_db,
            "redis": check_redis,
            "opensearch": check_opensearch,
        }
        app.state.settings = settings
        app.state.engine = engine
        app.state.redis = redis
        app.state.opensearch = opensearch
        app.state.probes = probes
        logger.info("backend started (env=%s)", settings.app_env)
        try:
            yield
        finally:
            await opensearch.close()
            await redis.aclose()
            await engine.dispose()

    dev = not settings.is_production
    app = FastAPI(
        title="RAG platform API",
        lifespan=lifespan,
        docs_url="/api/docs" if dev else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if dev else None,
    )
    app.include_router(health.router, prefix="/api")
    return app


app = create_app()
