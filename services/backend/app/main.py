"""FastAPI app factory: settings, logging, middleware, shared clients, routers."""

import hashlib
import hmac
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI
from sqlalchemy import text
from starlette.middleware.sessions import SessionMiddleware

from app.api import auth, health
from app.api.errors import register_error_handlers
from app.api.health import Probe
from app.auth.oauth import build_oauth
from app.clients.redis import make_async_redis
from app.config import ApiSettings, get_api_settings
from app.db.engine import make_async_engine
from app.db.session import make_sessionmaker
from app.logs import configure_logging
from app.middleware import RequestContextMiddleware
from app.search.client import make_async_client

logger = logging.getLogger(__name__)

OAUTH_STATE_COOKIE = "oauth_state"
OAUTH_STATE_MAX_AGE_S = 600


def _derived_key(settings: ApiSettings, purpose: str) -> str:
    """A separate signing key per purpose, derived from JWT_SECRET."""
    secret = settings.jwt_secret.get_secret_value().encode()
    return hmac.new(secret, purpose.encode(), hashlib.sha256).hexdigest()


def create_app(
    settings: ApiSettings | None = None,
    *,
    oauth_transport: httpx2.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or get_api_settings()
    configure_logging(settings.log_level)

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
        app.state.engine = engine
        app.state.sessionmaker = make_sessionmaker(engine)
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
    app.state.settings = settings
    app.state.oauth = build_oauth(settings, transport=oauth_transport)

    # Middleware added last runs first: RequestContext wraps everything.
    # The session cookie only carries SSO state (state, nonce, PKCE verifier).
    app.add_middleware(
        SessionMiddleware,
        secret_key=_derived_key(settings, "oauth-state"),
        session_cookie=OAUTH_STATE_COOKIE,
        max_age=OAUTH_STATE_MAX_AGE_S,
        path="/api/auth/oauth",
        same_site="lax",
        https_only=settings.is_production,
    )
    app.add_middleware(RequestContextMiddleware, production=settings.is_production)
    register_error_handlers(app)

    app.include_router(health.router, prefix="/api")
    app.include_router(auth.router, prefix="/api")
    return app


app = create_app()
