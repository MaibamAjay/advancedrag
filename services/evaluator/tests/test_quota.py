from types import SimpleNamespace
from typing import Any

import pytest

from evaluator.config import Settings
from evaluator.quota import AppQuota, QuotaExhausted


class ScriptedRedis:
    """Answers the Lua script with the given replies (the script itself: see the backend tests)."""

    def __init__(self, *replies: list[Any]) -> None:
        self.replies, self.args = list(replies), []

    def register_script(self, script: str) -> Any:
        assert "ZADD" in script

        def reserve(keys: list[str], args: list[Any]) -> list[Any]:
            self.args.append((keys, args))
            return self.replies.pop(0)

        return reserve


def test_waits_for_the_minute(settings: Settings) -> None:
    redis, slept = ScriptedRedis([b"app_minute", 12], [b"", 0]), []
    quota = AppQuota(redis, settings, sleep=slept.append, clock=lambda: 1_798_653_600.0)  # type: ignore[arg-type]
    assert quota.take("x" * 40).tokens == 11
    assert slept == [12]
    keys, args = redis.args[0]
    assert keys == ["llm:calls:app", "llm:day:2026-12-30"]
    assert args[4:] == [14, 220_000, 450]


@pytest.mark.parametrize(
    ("reply", "message"), [([b"app_day", 40_000], "tomorrow"), ([b"app_tokens", 60], "later")]
)
def test_gives_up(settings: Settings, reply: list[Any], message: str) -> None:
    slept: list[float] = []
    quota = AppQuota(ScriptedRedis(*[reply] * 20), settings, sleep=slept.append)  # type: ignore[arg-type]
    with pytest.raises(QuotaExhausted, match=message):
        quota.take("p")
    assert sum(slept) <= 600


def test_a_reply_without_a_token_count_keeps_the_estimate(settings: Settings) -> None:
    quota = AppQuota(ScriptedRedis([b"", 0]), settings)  # type: ignore[arg-type]
    quota.settle(quota.take("p"), SimpleNamespace(usage=None))  # would need a pipeline
