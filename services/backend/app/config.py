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

    # Search index (app/search). Each environment needs its own PINECONE_INDEX.
    search_provider: Literal["pinecone", "fake"] = "pinecone"
    pinecone_api_key: SecretStr | None = None
    pinecone_index: str = "advancedrag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"  # the only region of Pinecone's free plan

    # Runtime
    app_env: Literal["development", "production"] = "development"
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    storage_dir: str = "/data/uploads"
    hf_home: str = "/models"

    # Providers
    embedding_provider: Literal["local", "fake"] = "local"

    # Embedding models (changing either means a new index; see docs/PROJECT_SPEC.md)
    dense_model: str = "BAAI/bge-base-en-v1.5"
    dense_dim: int = Field(default=768, gt=0)
    sparse_model: str = "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill"

    # Language model use (app/clients/usage.py), a little below Gemini's free tier: 15 calls and
    # 250,000 tokens a minute, 500 calls a day. The evaluator has the same three.
    llm_app_rpm: int = Field(default=14, gt=0)
    llm_app_tpm: int = Field(default=220_000, gt=0)
    llm_app_rpd: int = Field(default=450, gt=0)
    # Per user (questions and uploads): calls and tokens a minute, calls an hour.
    llm_user_rpm: int = Field(default=7, gt=0)
    llm_user_tpm: int = Field(default=100_000, gt=0)
    llm_user_rph: int = Field(default=20, gt=0)

    # Hybrid search (RRF rank constant)
    rrf_k: int = Field(default=60, gt=0)

    # Personal data in questions (API) and documents (worker)
    pii_min_score: float = Field(default=0.4, ge=0, le=1)  # Presidio confidence

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @model_validator(mode="after")
    def _pinecone_key_required(self) -> "CommonSettings":
        key = self.pinecone_api_key
        if self.search_provider == "pinecone" and not (key and key.get_secret_value()):
            raise ValueError("PINECONE_API_KEY is required when SEARCH_PROVIDER=pinecone")
        return self


class ApiSettings(CommonSettings):
    """Settings for the FastAPI backend."""

    llm_provider: Literal["openai", "gemini", "fake"] = "openai"  # see app/clients/llm.py
    llm_model: str
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    jwt_secret: SecretStr = Field(min_length=32)
    public_base_url: str = "http://localhost:8080"

    # SSO: a provider is enabled only when both its client id and secret are set.
    google_client_id: str = ""
    google_client_secret: SecretStr = SecretStr("")
    microsoft_client_id: str = ""
    microsoft_client_secret: SecretStr = SecretStr("")
    microsoft_tenant: str = "common"

    # Uploads
    max_upload_mb: int = Field(default=50, gt=0)

    # Query side of retrieval
    dense_query_prefix: str = "Represent this sentence for searching relevant passages: "
    candidates_per_query: int = Field(default=30, gt=0)
    context_top_k: int = Field(default=6, gt=0)
    # No-answer guard: below this cosine similarity (best dense match) nothing is relevant.
    # Calibrated on bge-base-en-v1.5: related questions ~0.6-0.75, unrelated ~0.3-0.35.
    min_dense_similarity: float = Field(default=0.45, ge=-1.0, le=1.0)
    llm_timeout_s: float = Field(default=60.0, gt=0)

    # Guardrails (app/guardrails)
    gibberish_max_score: float = Field(default=3.6, gt=0)  # Markov score; higher is stranger
    # Topical score, 0 (unrelated) to 1 (related): see app/guardrails/topical.py.
    topic_min_similarity: float = Field(default=0.5, ge=-1, le=1)
    topic_block_below: float = Field(default=0.45, ge=0, le=1)
    topic_rewrite_up_to: float = Field(default=0.6, ge=0, le=1)
    prompt_guard_provider: Literal["local", "fake", "off"] = "local"
    prompt_guard_model: str = "meta-llama/Llama-Prompt-Guard-2-86M"
    # Up to safe_max: safe. Above block_min: blocked. Between: the LLM gives a second opinion.
    prompt_guard_safe_max: float = Field(default=0.45, ge=0, le=1)
    prompt_guard_block_min: float = Field(default=0.75, ge=0, le=1)
    hf_token: SecretStr | None = None  # Prompt Guard is a gated model

    # Offline evaluation runs (the evaluator service enforces the same two limits)
    eval_max_calls_per_run: int = Field(default=300, gt=0)
    eval_daily_call_cap: int = Field(default=350, ge=0)  # Gemini calls per Pacific-time day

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
    def _llm_key_required_for_provider(self) -> "ApiSettings":
        required = {
            "openai": ("OPENAI_API_KEY", self.openai_api_key),
            "gemini": ("GEMINI_API_KEY", self.gemini_api_key),
        }
        if self.llm_provider in required:
            name, key = required[self.llm_provider]
            if not (key and key.get_secret_value()):
                raise ValueError(f"{name} is required when LLM_PROVIDER={self.llm_provider}")
        return self

    @model_validator(mode="after")
    def _guard_limits_in_order(self) -> "ApiSettings":
        if self.prompt_guard_safe_max > self.prompt_guard_block_min:
            raise ValueError("PROMPT_GUARD_SAFE_MAX must not be above PROMPT_GUARD_BLOCK_MIN")
        if self.topic_block_below > self.topic_rewrite_up_to:
            raise ValueError("TOPIC_BLOCK_BELOW must not be above TOPIC_REWRITE_UP_TO")
        return self


class WorkerSettings(CommonSettings):
    """Settings for the Celery ingestion worker."""

    docling_ocr: bool = True
    max_pages: int = Field(default=500, gt=0)

    # Chunking and embedding
    chunk_max_tokens: int = Field(default=512, gt=16)
    chunk_overlap_tokens: int = Field(default=0, ge=0)
    embed_batch_size: int = Field(default=32, gt=0)
    sparse_doc_top_k: int = Field(default=0, ge=0)  # 0 = keep every token

    # Sample questions per topic (app/worker/topics.py). Only Gemini or fake: the worker never
    # receives OPENAI_API_KEY. Without a key, documents work but have no topical guardrail.
    llm_provider: Literal["openai", "gemini", "fake"] = "openai"
    llm_model: str = ""
    gemini_api_key: SecretStr | None = None
    llm_timeout_s: float = Field(default=60.0, gt=0)
    topic_batch_size: int = Field(default=10, gt=0)  # topics per LLM call
    topic_max_topics: int = Field(default=150, gt=0)  # per document: at most 15 calls
    topic_max_chars: int = Field(default=4000, gt=0)
    overview_max_chars: int = Field(default=100_000, gt=0)  # of the document, in one LLM call

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "WorkerSettings":
        if self.chunk_overlap_tokens >= self.chunk_max_tokens // 2:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be less than half of CHUNK_MAX_TOKENS")
        return self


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


def get_common_settings() -> CommonSettings:
    try:
        return CommonSettings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(_format_error(exc, "search setup")) from None


@lru_cache
def get_worker_settings() -> WorkerSettings:
    try:
        return WorkerSettings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(_format_error(exc, "worker")) from None
