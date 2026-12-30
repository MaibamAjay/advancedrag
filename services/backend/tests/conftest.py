"""Test environment and fixtures.

Database tests run against a real Postgres database whose name must end in
`_test` (default `rag_test` on localhost:5433, the dev db port; created fresh and migrated with
Alembic for each run). Set TEST_DATABASE_URL to point elsewhere (CI does).
Redis tests use database 15. When either is unreachable those tests are skipped.
"""

import asyncio
import os
import sys
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import create_engine, make_url, text

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]


def _dotenv_value(key: str) -> str | None:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{key}="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def _test_database_url() -> str:
    if url := os.environ.get("TEST_DATABASE_URL"):
        return url
    password = os.environ.get("POSTGRES_PASSWORD") or _dotenv_value("POSTGRES_PASSWORD") or "rag"
    return f"postgresql+psycopg://rag:{password}@127.0.0.1:5433/rag_test"


# psycopg's async mode cannot run on Windows' default Proactor loop (Linux is unaffected).
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())  # type: ignore[attr-defined]

TEST_DATABASE_URL = _test_database_url()
if not (make_url(TEST_DATABASE_URL).database or "").endswith("_test"):
    raise RuntimeError("TEST_DATABASE_URL must name a database ending in _test")

_TEST_ENV = {
    "DATABASE_URL": TEST_DATABASE_URL,
    "REDIS_URL": os.environ.get("TEST_REDIS_URL", "redis://127.0.0.1:6379/15"),
    "OPENSEARCH_URL": os.environ.get("TEST_OPENSEARCH_URL", "http://127.0.0.1:9200"),
    # A separate index and pipeline, so tests never touch the dev data.
    "OPENSEARCH_INDEX": "chunks_test",
    "OPENSEARCH_PIPELINE": "hybrid-rrf-test",
    "DENSE_DIM": "256",  # fake hash vectors: enough buckets that unrelated texts do not collide
    "STORAGE_DIR": tempfile.mkdtemp(prefix="rag-test-uploads-"),
    "LLM_PROVIDER": "fake",
    "LLM_MODEL": "fake-model",
    "EMBEDDING_PROVIDER": "fake",
    "JWT_SECRET": "test-secret-" + "x" * 32,
    "PUBLIC_BASE_URL": "http://localhost:8080",
    # Fake encoders give lower similarities than BGE; see tests/test_chat_api.py.
    "MIN_DENSE_SIMILARITY": "0.2",
    "TOPIC_MIN_SIMILARITY": "0.5",
    "PROMPT_GUARD_PROVIDER": "fake",  # the real model is gated and large
}
# Tests always use the test database and search index, whatever the shell says.
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
for key in ("OPENSEARCH_INDEX", "OPENSEARCH_PIPELINE", "EMBEDDING_PROVIDER", "LLM_PROVIDER"):
    os.environ[key] = _TEST_ENV[key]
for key, value in _TEST_ENV.items():
    os.environ.setdefault(key, value)


@pytest.fixture(scope="session")
def migrated_db() -> str:
    """Create a fresh test database and run every Alembic migration on it."""
    from alembic import command
    from alembic.config import Config

    url = make_url(TEST_DATABASE_URL)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    except Exception as exc:  # noqa: BLE001 - any connection failure means "no Postgres here"
        pytest.skip(f"Postgres not reachable for tests ({type(exc).__name__}); start the stack")
    finally:
        admin.dispose()

    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.attributes["configure_logger"] = False
    command.upgrade(config, "head")
    return TEST_DATABASE_URL


@pytest.fixture
def clean_db(migrated_db: str) -> Iterator[None]:
    yield
    engine = create_engine(migrated_db)
    with engine.begin() as conn:
        conn.execute(
            text("TRUNCATE users, user_identities, documents, eval_runs, eval_results CASCADE")
        )
    engine.dispose()


@pytest.fixture
def clean_redis() -> Iterator[None]:
    from redis import Redis
    from redis.exceptions import RedisError

    client = Redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=2)
    try:
        client.flushdb()
    except RedisError as exc:
        pytest.skip(f"Redis not reachable for tests ({type(exc).__name__}); start the stack")
    yield
    client.flushdb()
    client.close()


@pytest.fixture
def clean_search() -> Iterator[None]:
    """Real OpenSearch; the test index and pipeline are removed after each test."""
    from opensearchpy import OpenSearch
    from opensearchpy.exceptions import ConnectionError as SearchConnectionError

    from app.search.setup import physical_index

    client = OpenSearch(hosts=[os.environ["OPENSEARCH_URL"]], timeout=10)
    try:
        client.info()
    except SearchConnectionError:
        pytest.skip("OpenSearch not reachable for tests; start the stack")

    def drop() -> None:
        alias = os.environ["OPENSEARCH_INDEX"]
        for index in (physical_index(alias), physical_index(f"{alias}_topics")):
            client.indices.delete(index=index, ignore_unavailable=True)
        client.transport.perform_request(
            "DELETE",
            f"/_search/pipeline/{os.environ['OPENSEARCH_PIPELINE']}",
            params={"ignore": 404},
        )

    drop()
    yield
    drop()
    client.close()


class FakeJobQueue:
    def __init__(self) -> None:
        self.enqueued: list[tuple[uuid.UUID, str | None]] = []
        self.eval_runs: list[uuid.UUID] = []
        self.fail = False

    def enqueue_ingest(self, document_id: uuid.UUID, request_id: str | None) -> None:
        if self.fail:
            raise ConnectionError("broker down")
        self.enqueued.append((document_id, request_id))

    def enqueue_eval(self, run_id: uuid.UUID, request_id: str | None) -> None:
        if self.fail:
            raise ConnectionError("broker down")
        self.eval_runs.append(run_id)


@pytest.fixture
def job_queue() -> FakeJobQueue:
    return FakeJobQueue()


@pytest.fixture
def fake_llm() -> "FakeLLM":
    from app.clients.llm import FakeLLM

    return FakeLLM()


@pytest.fixture
def fake_oidc() -> "FakeOidcProvider":
    from tests.fake_oidc import FakeOidcProvider

    return FakeOidcProvider()


@pytest.fixture(scope="session")
def guardrails() -> "Guardrails":
    """Real Markov, Presidio and spaCy models with the fake Prompt Guard, loaded once."""
    from app.config import ApiSettings
    from app.guardrails.service import load_guardrails

    return load_guardrails(ApiSettings())  # type: ignore[call-arg]


@pytest.fixture(scope="session")
def redactor() -> "DocumentRedactor":
    """Real Betterleaks and Presidio, as in the worker."""
    from app.guardrails.pii import PiiGuard
    from app.guardrails.secrets import SecretGuard
    from app.rag.redaction import DocumentRedactor

    return DocumentRedactor(SecretGuard(), PiiGuard(0.4, names=False))


@pytest.fixture
def client(
    clean_db: None,
    clean_redis: None,
    clean_search: None,
    fake_oidc: "FakeOidcProvider",
    job_queue: FakeJobQueue,
    fake_llm: "FakeLLM",
    guardrails: "Guardrails",
) -> Iterator["TestClient"]:
    """API client on the test database, with both SSO providers enabled (fake provider)."""
    from fastapi.testclient import TestClient

    from app.config import ApiSettings
    from app.main import create_app
    from tests.fake_oidc import GOOGLE_CLIENT_ID, MICROSOFT_CLIENT_ID

    settings = ApiSettings(  # type: ignore[call-arg]  # the rest comes from the test env
        google_client_id=GOOGLE_CLIENT_ID,
        google_client_secret="google-secret",
        microsoft_client_id=MICROSOFT_CLIENT_ID,
        microsoft_client_secret="microsoft-secret",
        microsoft_tenant=fake_oidc.microsoft_tenant,
    )
    app = create_app(
        settings,
        oauth_transport=fake_oidc.transport(),
        job_queue=job_queue,
        llm=fake_llm,
        guardrails=guardrails,
    )
    with TestClient(app) as test_client:
        yield test_client


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

    from app.clients.llm import FakeLLM
    from app.guardrails.service import Guardrails
    from app.rag.redaction import DocumentRedactor
    from tests.fake_oidc import FakeOidcProvider
