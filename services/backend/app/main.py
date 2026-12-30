"""FastAPI app factory: settings, logging, middleware, shared clients, routers."""

import asyncio
import hashlib
import hmac
import logging
import os
import signal
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI
from sqlalchemy import text
from starlette.middleware.sessions import SessionMiddleware

from app.api import admin, auth, chat, documents, health, usage
from app.api.errors import register_error_handlers
from app.api.health import Probe
from app.auth.oauth import build_oauth
from app.clients.llm import LLMClient, make_llm
from app.clients.redis import make_async_redis
from app.clients.usage import UsageLimiter
from app.config import ApiSettings, get_api_settings
from app.db.engine import make_async_engine
from app.db.session import make_sessionmaker
from app.guardrails.service import Guardrails, load_guardrails
from app.guardrails.topical import RequestVectors
from app.logs import configure_logging
from app.middleware import RequestContextMiddleware
from app.rag.embeddings import Encoders, load_encoders
from app.rag.rerank import NoopReranker
from app.search.client import make_async_client
from app.search.setup import check_search_ready, ensure_search
from app.storage.base import LocalStorage
from app.worker.queue import CeleryJobQueue, JobQueue

logger = logging.getLogger(__name__)

OAUTH_STATE_COOKIE = "oauth_state"
OAUTH_STATE_MAX_AGE_S = 600


def _derived_key(settings: ApiSettings, purpose: str) -> str:
    """A separate signing key per purpose, derived from JWT_SECRET."""
    secret = settings.jwt_secret.get_secret_value().encode()
    return hmac.new(secret, purpose.encode(), hashlib.sha256).hexdigest()


async def _load_models(app: FastAPI, settings: ApiSettings) -> None:
    """Load both encoders off the event loop; /api/health is 503 until done.

    A failure (download error, DENSE_DIM mismatch) stops the process: the API
    must not run without its query encoders.
    """
    try:
        encoders: Encoders = await asyncio.to_thread(
            load_encoders, settings, query_prefix=settings.dense_query_prefix
        )
        request_vectors = await asyncio.to_thread(RequestVectors.encode, encoders.dense)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.critical("could not load embedding models; shutting down", exc_info=True)
        os.kill(os.getpid(), signal.SIGTERM)
        return
    app.state.request_vectors = request_vectors
    app.state.encoders = encoders
    logger.info("embedding models loaded (%s)", settings.embedding_provider)

    if app.state.guardrails is not None:  # passed to create_app
        return
    # Chat answers 503 without its guardrails (never unchecked); the rest of the app works.
    try:
        app.state.guardrails = await asyncio.to_thread(load_guardrails, settings)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.critical(
            "could not load the guardrails; chat is disabled. %s is a gated model: request access "
            "on Hugging Face and set HF_TOKEN, or set PROMPT_GUARD_PROVIDER=off to run without "
            "the prompt injection check",
            settings.prompt_guard_model,
            exc_info=True,
        )
        return
    logger.info("guardrails loaded (prompt guard: %s)", settings.prompt_guard_provider)


def create_app(
    settings: ApiSettings | None = None,
    *,
    oauth_transport: httpx2.AsyncBaseTransport | None = None,
    job_queue: JobQueue | None = None,
    llm: LLMClient | None = None,
    guardrails: Guardrails | None = None,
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

        async def check_search_index() -> None:
            await check_search_ready(opensearch, settings)

        async def check_models() -> None:
            if app.state.encoders is None:
                raise RuntimeError("embedding models still loading")

        async def check_guardrails() -> None:
            if app.state.guardrails is None:
                raise RuntimeError("guardrails not loaded")

        probes: dict[str, Probe] = {
            "db": check_db,
            "redis": check_redis,
            "opensearch": check_opensearch,
            "search_index": check_search_index,
            "models": check_models,
            "guardrails": check_guardrails,
        }
        app.state.engine = engine
        app.state.sessionmaker = make_sessionmaker(engine)
        app.state.redis = redis
        app.state.usage_limiter = UsageLimiter(redis, settings)
        app.state.opensearch = opensearch
        app.state.storage = LocalStorage(settings.storage_dir)
        app.state.job_queue = job_queue or CeleryJobQueue(settings.redis_url)
        app.state.probes = probes
        app.state.encoders = None
        app.state.guardrails = guardrails

        # Index, alias and pipeline; refuses to start on a vector dimension mismatch.
        await ensure_search(opensearch, settings)
        model_loading = asyncio.create_task(_load_models(app, settings))
        logger.info("backend started (env=%s)", settings.app_env)
        try:
            yield
        finally:
            model_loading.cancel()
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
    app.state.llm = llm or make_llm(settings)
    app.state.reranker = NoopReranker()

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
    app.include_router(documents.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    app.include_router(admin.router, prefix="/api")
    app.include_router(usage.router, prefix="/api")
    return app


app = create_app()
