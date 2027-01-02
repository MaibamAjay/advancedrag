import pytest

from app.config import ApiSettings, ConfigError, WorkerSettings, get_api_settings

BASE = {
    "database_url": "postgresql+psycopg://u:p@db:5432/rag",
    "redis_url": "redis://redis:6379/0",
    "llm_model": "m",
    "jwt_secret": "s" * 32,
}


def test_pinecone_provider_requires_api_key() -> None:
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        ApiSettings(**BASE, llm_provider="fake", search_provider="pinecone")


def test_openai_provider_requires_api_key() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ApiSettings(**BASE, llm_provider="openai")


def test_fake_provider_needs_no_api_key() -> None:
    settings = ApiSettings(**BASE, llm_provider="fake")
    assert settings.openai_api_key is None


def test_short_jwt_secret_rejected() -> None:
    with pytest.raises(ValueError, match="jwt_secret"):
        ApiSettings(**{**BASE, "jwt_secret": "short"}, llm_provider="fake")


def test_worker_settings_do_not_need_api_secrets() -> None:
    settings = WorkerSettings(database_url=BASE["database_url"], redis_url=BASE["redis_url"])
    assert settings.docling_ocr is True
    assert not hasattr(settings, "jwt_secret")


def test_missing_required_value_stops_with_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JWT_SECRET", raising=False)
    get_api_settings.cache_clear()
    try:
        with pytest.raises(ConfigError, match="JWT_SECRET"):
            get_api_settings()
    finally:
        get_api_settings.cache_clear()


def test_secrets_are_not_in_repr() -> None:
    settings = ApiSettings(**BASE, llm_provider="openai", openai_api_key="sk-very-secret")
    assert "sk-very-secret" not in repr(settings)
    assert "s" * 32 not in repr(settings)
