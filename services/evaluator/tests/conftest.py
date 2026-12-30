"""Unit tests: no Postgres, Redis, Gemini or app needed (fakes stand in for them)."""

import os
import uuid
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")

from evaluator.config import Settings  # noqa: E402
from evaluator.quota import QuotaExhausted  # noqa: E402

REPO_EVAL = Path(__file__).resolve().parents[3] / "eval"


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, int | str] = {}

    def incr(self, key: str) -> int:
        self.data[key] = int(self.data.get(key, 0)) + 1
        return int(self.data[key])

    def decr(self, key: str) -> int:
        self.data[key] = int(self.data.get(key, 0)) - 1
        return int(self.data[key])

    def expire(self, key: str, seconds: int) -> None:
        pass

    def set(self, key: str, value: str) -> None:
        self.data[key] = value

    def delete(self, key: str) -> None:
        self.data.pop(key, None)


class FakeQuota:
    """Stands in for AppQuota: always free, or used up."""

    def __init__(self, exhausted: bool = False) -> None:
        self.exhausted, self.taken, self.settled = exhausted, 0, 0

    def take(self, prompt: str) -> None:
        if self.exhausted:
            raise QuotaExhausted("Daily limit reached. Resume tomorrow.")
        self.taken += 1

    def settle(self, call: None, response: Any) -> None:
        self.settled += 1


class FakeStore:
    """In-memory eval_runs / eval_results with the methods the runner uses."""

    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, dict[str, Any]] = {}
        self.rows: dict[uuid.UUID, dict[str, dict[str, Any]]] = {}

    def add_run(self, **values: Any) -> uuid.UUID:
        run_id = uuid.uuid4()
        self.runs[run_id] = {
            "id": run_id,
            "status": "queued",
            "categories": None,
            "max_calls": 300,
            "chat_calls": 0,
            "judge_calls": 0,
            "cases_done": 0,
            "error": None,
            "summary": None,
            **values,
        }
        self.rows[run_id] = {}
        return run_id

    def get_run(self, run_id: uuid.UUID) -> dict[str, Any] | None:
        return dict(self.runs[run_id]) if run_id in self.runs else None

    def start(self, run_id: uuid.UUID, judge_model: str, cases_total: int) -> bool:
        if self.runs[run_id]["status"] != "queued":
            return False
        self.runs[run_id].update(status="running", judge_model=judge_model, cases_total=cases_total)
        return True

    def results(self, run_id: uuid.UUID) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self.rows[run_id].items()}

    def save_answer(self, run_id: uuid.UUID, case: Any, response: dict[str, Any]) -> None:
        self.rows[run_id][case.id] = {
            "case_id": case.id,
            "category": case.category,
            "answerable": case.answerable,
            "response": response,
            "outcome": None,
        }

    def save_score(self, run_id: uuid.UUID, record: dict[str, Any]) -> None:
        self.rows[run_id][record["case_id"]].update(record)

    def progress(self, run_id: uuid.UUID, done: int, chat: int, judge: int) -> None:
        self.runs[run_id].update(cases_done=done, chat_calls=chat, judge_calls=judge)

    def scored_records(self, run_id: uuid.UUID) -> list[dict[str, Any]]:
        return [dict(r) for r in self.rows[run_id].values() if r["outcome"]]

    def finish(self, run_id: uuid.UUID, status: str, summary: Any, error: str | None) -> None:
        self.runs[run_id].update(status=status, summary=summary, error=error)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url="postgresql+psycopg://unused/unused_test",
        redis_url="redis://unused:6379/0",
        gemini_api_key="test-key",  # type: ignore[arg-type]
        llm_model="gemini-test",
        eval_user_password="pw",  # type: ignore[arg-type]
        eval_data_dir=REPO_EVAL,
        eval_cache_dir=tmp_path / "cache",
        eval_rpm=6000,
    )
