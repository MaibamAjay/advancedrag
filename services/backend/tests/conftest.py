"""Test environment: fake providers and dummy connection strings, set before app imports."""

import os

_TEST_ENV = {
    "DATABASE_URL": "postgresql+psycopg://rag:rag@localhost:5432/rag_test",
    "REDIS_URL": "redis://localhost:6379/15",
    "OPENSEARCH_URL": "http://localhost:9200",
    "LLM_PROVIDER": "fake",
    "LLM_MODEL": "fake-model",
    "EMBEDDING_PROVIDER": "fake",
    "JWT_SECRET": "test-secret-" + "x" * 32,
}
for key, value in _TEST_ENV.items():
    os.environ.setdefault(key, value)
