from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import RateLimitError
from pydantic import BaseModel

from evaluator.control import calls_key
from evaluator.judge import Budget, DailyCounter, GeminiJudge, StopRun
from tests.conftest import FakeQuota, FakeRedis


class Clock:
    def __init__(self) -> None:
        self.now, self.slept = 0.0, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(round(seconds, 3))
        self.now += seconds


def budget(max_calls: int = 10, cap: int = 100, rpm: float = 6) -> tuple[Budget, FakeRedis, Clock]:
    redis, clock = FakeRedis(), Clock()
    b = Budget(max_calls, rpm, DailyCounter(redis, cap), sleep=clock.sleep, clock=clock)  # type: ignore[arg-type]
    return b, redis, clock


def test_budget_paces_calls_and_counts_the_day() -> None:
    b, redis, clock = budget(rpm=6)  # one call every 10 s
    b.take("chat")
    b.take("judge")
    clock.now += 4
    b.take("judge")
    assert clock.slept == [10.0, 6.0]
    assert b.calls == {"chat": 1, "judge": 2}
    assert redis.data[calls_key()] == 3
    b.refund("chat")
    assert b.calls["chat"] == 0 and redis.data[calls_key()] == 2


def test_budget_stops_at_the_run_limit() -> None:
    b, _, _ = budget(max_calls=2)
    b.take("chat")
    b.take("judge")
    with pytest.raises(StopRun, match="limit of 2"):
        b.take("judge")


def test_budget_stops_at_the_daily_cap_without_using_a_call() -> None:
    b, redis, _ = budget(cap=1)
    b.take("chat")
    with pytest.raises(StopRun, match="Daily cap of 1"):
        b.take("judge")
    assert redis.data[calls_key()] == 1 and b.total == 1


class FakeCompletions:
    def __init__(self, replies: list[Any]) -> None:
        self.replies, self.prompts = replies, []

    def create(self, model: str, messages: list[dict[str, str]]) -> Any:
        self.prompts.append(messages[0]["content"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


def judge(tmp_path: Path, replies: list[Any], quota: FakeQuota | None = None) -> GeminiJudge:
    completions = FakeCompletions(replies)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return GeminiJudge(
        "gemini-test",
        "key",
        budget()[0],
        quota or FakeQuota(),  # type: ignore[arg-type]
        tmp_path,
        client=client,
        sleep=lambda _: None,
    )


class Verdict(BaseModel):
    verdict: str


def test_judge_replies_are_cached_by_prompt(tmp_path: Path) -> None:
    j = judge(tmp_path, ['```json\n{"verdict": "yes"}\n```'])
    assert j.generate("p1", schema=Verdict) == Verdict(verdict="yes")
    assert j.generate("p1", schema=Verdict) == Verdict(verdict="yes")  # no second call
    assert j.cache_hits == 1 and j.budget.calls["judge"] == 1


def test_bad_json_is_not_cached(tmp_path: Path) -> None:
    j = judge(tmp_path, ["not json", '{"verdict": "no"}'])
    assert j.generate("p", schema=Verdict) == "not json"  # DeepEval reports it
    assert j.generate("p", schema=Verdict) == Verdict(verdict="no")  # asked again


def rate_limited(body: dict[str, Any]) -> RateLimitError:
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"))
    return RateLimitError("429", response=response, body=body)


def test_daily_quota_429_stops_the_run(tmp_path: Path) -> None:
    body = {"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]}}
    j = judge(tmp_path, [rate_limited(body)])
    with pytest.raises(StopRun, match="quota"):
        j.generate("p")
    with pytest.raises(StopRun):  # every later call stops at once
        j.generate("other")


def test_per_minute_429_waits_and_retries(tmp_path: Path) -> None:
    body = {"error": {"details": [{"retryDelay": "3s"}]}}
    j = judge(tmp_path, [rate_limited(body), "ok"])
    assert j.generate("p") == "ok"
    assert j.budget.calls["judge"] == 2
    assert j.quota.taken == 2 and j.quota.settled == 1  # type: ignore[attr-defined]


def test_the_applications_daily_limit_stops_the_run(tmp_path: Path) -> None:
    j = judge(tmp_path, [], FakeQuota(exhausted=True))
    with pytest.raises(StopRun, match="Resume tomorrow"):
        j.generate("p")
    assert j.budget.total == 0  # Gemini was not called
