"""All configuration, read from environment variables in one place.

Nothing else in the code base reads ``os.environ``. Each process loads the
settings class it needs: the API loads ``ApiSettings`` and the worker loads
``WorkerSettings``, so the worker never needs (or sees) API-only secrets.
A missing or invalid value stops the process at startup with a clear message.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """Only the database URL: used by Alembic migrations."""

    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    database_url: str


class CommonSettings(DatabaseSettings):
    """Settings shared by the API and the worker."""

    # Infrastructure
    redis_url: str
    opensearch_url: str = "http://opensearch:9200"
    opensearch_index: str = "chunks"
    opensearch_pipeline: str = "hybrid-rrf"
    opensearch_user: str | None = None
    opensearch_password: SecretStr | None = None

    # Runtime
    app_env: Literal["development", "production"] = "development"
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    storage_dir: str = "/data/uploads"
    hf_home: str = "/models"

    # Providers
    embedding_provider: Literal["local", "fake"] = "local"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


class ApiSettings(CommonSettings):
    """Settings for the FastAPI backend."""

    llm_provider: Literal["openai", "fake"] = "openai"
    llm_model: str
    openai_api_key: SecretStr | None = None
    jwt_secret: SecretStr = Field(min_length=32)
    public_base_url: str = "http://localhost:8080"

    # SSO: a provider is enabled only when both its client id and secret are set.
    google_client_id: str = ""
    google_client_secret: SecretStr = SecretStr("")
    microsoft_client_id: str = ""
    microsoft_client_secret: SecretStr = SecretStr("")
    microsoft_tenant: str = "common"

    # Sessions and login protection
    session_ttl_hours: int = 24
    login_rate_limit_per_minute: int = 5

    def sso_enabled(self, provider: str) -> bool:
        if provider == "google":
            return bool(self.google_client_id and self.google_client_secret.get_secret_value())
        if provider == "microsoft":
            return bool(
                self.microsoft_client_id and self.microsoft_client_secret.get_secret_value()
            )
        return False

    @model_validator(mode="after")
    def _llm_key_required_for_openai(self) -> "ApiSettings":
        if self.llm_provider == "openai" and not (
            self.openai_api_key and self.openai_api_key.get_secret_value()
        ):
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return self


class WorkerSettings(CommonSettings):
    """Settings for the Celery ingestion worker."""

    docling_ocr: bool = True


class ConfigError(SystemExit):
    """Raised when required configuration is missing or invalid."""


def _format_error(exc: ValidationError, service: str) -> str:
    lines = [f"Invalid configuration for the {service}:"]
    for err in exc.errors():
        name = "_".join(str(part) for part in err["loc"]).upper() or "(settings)"
        lines.append(f"  - {name}: {err['msg']}")
    return "\n".join(lines)


@lru_cache
def get_api_settings() -> ApiSettings:
    try:
        return ApiSettings()  # type: ignore[call-arg]  # values come from the environment
    except ValidationError as exc:
        raise ConfigError(_format_error(exc, "backend API")) from None


def get_database_settings() -> DatabaseSettings:
    try:
        return DatabaseSettings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(_format_error(exc, "migrations")) from None


@lru_cache
def get_worker_settings() -> WorkerSettings:
    try:
        return WorkerSettings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(_format_error(exc, "worker")) from None
