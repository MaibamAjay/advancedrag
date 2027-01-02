"""Gemini as DeepEval's judge, built for the free tier (about 500 requests a day per project).

- `Budget` paces every Gemini call of a run (the app's answers and the judge calls) to
  EVAL_RPM, stops at the run's `max_calls`, and counts each call against the daily cap.
- `AppQuota` (quota.py) holds the limits that the judge shares with the chat and the worker.
- `GeminiJudge` caches replies by prompt on disk, so a resumed or repeated run never pays
  twice for the same prompt. A reply that is not valid JSON is not kept, so it is retried.
- A daily-quota 429 from Gemini stops the run (it can be resumed the next day).
"""

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from redis import Redis

from evaluator.control import CALLS_TTL_S, calls_key
from evaluator.quota import AppQuota, QuotaExhausted

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
JUDGE_TIMEOUT_S = 90.0


class StopRun(Exception):
    """Out of budget or quota: keep what is done and stop; the run can be resumed."""


class DailyCounter:
    """The evaluator's Gemini calls today, shared with the API through Redis."""

    def __init__(self, redis: Redis, cap: int) -> None:
        self.redis, self.cap = redis, cap

    def take(self) -> None:
        key = calls_key()
        used = int(self.redis.incr(key))  # type: ignore[arg-type]
        self.redis.expire(key, CALLS_TTL_S)
        if used > self.cap:
            self.redis.decr(key)
            raise StopRun(f"Daily cap of {self.cap} Gemini calls reached. Resume tomorrow.")

    def refund(self) -> None:
        self.redis.decr(calls_key())


class Budget:
    def __init__(
        self,
        max_calls: int,
        rpm: float,
        daily: DailyCounter,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_calls, self.interval, self.daily = max_calls, 60.0 / rpm, daily
        self.sleep, self.clock = sleep, clock
        self.calls = {"chat": 0, "judge": 0}
        self._last: float | None = None

    @property
    def total(self) -> int:
        return sum(self.calls.values())

    def take(self, kind: str) -> None:
        if self.total >= self.max_calls:
            raise StopRun(f"This run's limit of {self.max_calls} Gemini calls was reached.")
        self.daily.take()
        if self._last is not None:
            wait = self._last + self.interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()
        self.calls[kind] += 1

    def refund(self, kind: str) -> None:
        """Gemini was not called after all, e.g. the app's no-answer guard answered."""
        self.calls[kind] -= 1
        self.daily.refund()


def _json_part(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


class GeminiJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: str,
        api_key: str,
        budget: Budget,
        quota: AppQuota,
        cache_dir: Path,
        *,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client or OpenAI(
            api_key=api_key, base_url=GEMINI_BASE_URL, timeout=JUDGE_TIMEOUT_S, max_retries=0
        )
        self.budget, self.quota = budget, quota
        self.cache_dir, self.sleep = cache_dir, sleep
        self.cache_hits = 0
        self.stopped: str | None = None
        cache_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(model)

    def load_model(self) -> Any:
        return self._client

    def get_model_name(self) -> str:
        return self.name

    def generate(self, prompt: str, schema: Any = None) -> Any:
        text = self._cached(prompt)
        if schema is None:
            return text
        try:
            return schema.model_validate(json.loads(_json_part(text)))
        except ValueError:  # bad JSON or wrong shape: DeepEval parses it or reports it
            self._cache_path(prompt).unlink(missing_ok=True)  # retried next time
            return text

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        return self.generate(prompt, schema)

    def _cache_path(self, prompt: str) -> Path:
        key = hashlib.sha256(f"{self.name}\n{prompt}".encode()).hexdigest()
        return self.cache_dir / f"{key}.txt"

    def _cached(self, prompt: str) -> str:
        path = self._cache_path(prompt)
        if path.exists():
            self.cache_hits += 1
            return path.read_text(encoding="utf-8")
        text = self._call(prompt)
        path.write_text(text, encoding="utf-8")
        return text

    def _call(self, prompt: str) -> str:
        if self.stopped:
            raise StopRun(self.stopped)
        for attempt in range(3):
            try:
                self.budget.take("judge")
                try:
                    call = self.quota.take(prompt)
                except QuotaExhausted as exc:
                    self.budget.refund("judge")
                    raise StopRun(str(exc)) from None
                response = self._client.chat.completions.create(
                    model=self.name, messages=[{"role": "user", "content": prompt}]
                )
                self.quota.settle(call, response)
            except StopRun as exc:
                self.stopped = str(exc)
                raise
            except RateLimitError as exc:
                body = json.dumps(exc.body) if exc.body else str(exc)
                if "PerDay" in body or attempt == 2:
                    self.stopped = "Gemini quota exhausted (429). Resume it later."
                    logger.warning("judge stopped by a 429: %s", body[:300])
                    raise StopRun(self.stopped) from None
                delay = re.search(r"retryDelay\W+(\d+)", body)
                self.sleep(int(delay.group(1)) + 1 if delay else 60)
            except (APIConnectionError, APITimeoutError, InternalServerError) as exc:
                logger.warning("judge call failed (%s), attempt %d", type(exc).__name__, attempt)
                if attempt == 2:
                    raise
                self.sleep(10)
            else:
                choices = getattr(response, "choices", None)
                if not choices:  # a non-JSON reply comes back from the SDK as a bare string
                    raise RuntimeError("unexpected reply from the judge endpoint")
                return choices[0].message.content or ""
        raise AssertionError("unreachable")
