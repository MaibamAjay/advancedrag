"""All evaluator configuration, read from environment variables in one place.

Nothing else in the evaluator reads `os.environ`. The Gemini key and the eval user's
password are checked when a run starts, not at startup, so the stack (and CI, which uses
fake providers) runs without them.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    database_url: str
    redis_url: str
    app_url: str = "http://backend:8000"  # the backend on the private network
    log_level: str = "info"

    gemini_api_key: SecretStr | None = None
    llm_model: str = ""
    eval_judge_model: str = ""  # default: LLM_MODEL
    eval_user_email: str = "eval@example.org"
    eval_user_password: SecretStr | None = None

    eval_rpm: float = Field(default=8, gt=0)  # Gemini calls per minute (answers + judge)
    eval_daily_call_cap: int = Field(default=350, ge=0)  # per Pacific-time day
    # Every Gemini call of the application, the judge's included (evaluator/quota.py). The backend
    # has the same three.
    llm_app_rpm: int = Field(default=14, gt=0)
    llm_app_tpm: int = Field(default=220_000, gt=0)
    llm_app_rpd: int = Field(default=450, gt=0)
    eval_k: int = Field(default=5, gt=0)  # hit rate @k
    eval_data_dir: Path = Path("/data/eval")  # golden.jsonl and the two sample documents
    eval_cache_dir: Path = Path("/cache")  # judge replies, by prompt

    @property
    def judge_model(self) -> str:
        return self.eval_judge_model or self.llm_model

    @property
    def golden_path(self) -> Path:
        return self.eval_data_dir / "golden.jsonl"

    def run_problem(self) -> str | None:
        """Why a run cannot start, or None."""
        if not (self.gemini_api_key and self.gemini_api_key.get_secret_value()):
            return "GEMINI_API_KEY is not set for the evaluator."
        if not self.judge_model:
            return "LLM_MODEL (or EVAL_JUDGE_MODEL) is not set for the evaluator."
        if not (self.eval_user_password and self.eval_user_password.get_secret_value()):
            return "EVAL_USER_PASSWORD is not set for the evaluator."
        return None


class ConfigError(SystemExit):
    """Raised when required configuration is missing or invalid."""


@lru_cache
def get_settings() -> Settings:
    try:
        return Settings()  # type: ignore[call-arg]  # values come from the environment
    except ValidationError as exc:
        lines = ["Invalid configuration for the evaluator:"]
        for err in exc.errors():
            name = "_".join(str(part) for part in err["loc"]).upper()
            lines.append(f"  - {name}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from None
