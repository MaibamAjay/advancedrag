"""Test environment and fixtures.

Database tests run against a real Postgres database whose name must end in
`_test` (default `rag_test` on localhost:5433, the dev db port; created fresh and migrated with
Alembic for each run). Set TEST_DATABASE_URL to point elsewhere (CI does).
Redis tests use database 15. When either is unreachable those tests are skipped.
"""

import asyncio
import os
import sys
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
    "OPENSEARCH_URL": "http://localhost:9200",
    "LLM_PROVIDER": "fake",
    "LLM_MODEL": "fake-model",
    "EMBEDDING_PROVIDER": "fake",
    "JWT_SECRET": "test-secret-" + "x" * 32,
    "PUBLIC_BASE_URL": "http://localhost:8080",
}
# Tests always use the test database, whatever the shell environment says.
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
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
        conn.execute(text("TRUNCATE users, user_identities, documents CASCADE"))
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
def fake_oidc() -> "FakeOidcProvider":
    from tests.fake_oidc import FakeOidcProvider

    return FakeOidcProvider()


@pytest.fixture
def client(
    clean_db: None, clean_redis: None, fake_oidc: "FakeOidcProvider"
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
    app = create_app(settings, oauth_transport=fake_oidc.transport())
    with TestClient(app) as test_client:
        yield test_client


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

    from tests.fake_oidc import FakeOidcProvider
