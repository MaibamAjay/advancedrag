"""Language model limits, against a real Redis and through POST /api/chat."""

import asyncio
import contextlib
import os
import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from opensearchpy import OpenSearch
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.clients import usage
from app.clients.llm import FakeLLM, LLMError, Usage
from app.clients.usage import (
    MeteredLLM,
    UsageLimiter,
    UsageLimitError,
    Used,
    day_key,
    seconds_to_reset,
)
from app.config import ApiSettings
from app.evals.control import QUOTA_TZ
from tests.test_chat_api import (  # noqa: F401
    REFUND,
    ask,
    index_chunks,
    parse_sse,
    search,
    sign_in,
)

QUESTION = "How many days do customers have to request a refund?"


class Clock:
    now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
async def limiter(clean_redis: None, clock: Clock) -> AsyncIterator[UsageLimiter]:
    redis = Redis.from_url(os.environ["REDIS_URL"])
    yield UsageLimiter(redis, ApiSettings(), clock)  # type: ignore[call-arg]
    await redis.aclose()


async def refused(limiter: UsageLimiter, user: uuid.UUID, tokens: int = 10) -> tuple[str, int]:
    with pytest.raises(UsageLimitError) as error:
        await limiter.reserve(user, tokens)
    assert error.value.status_code == 429 and error.value.headers
    return str(error.value.detail), int(error.value.headers["Retry-After"])


async def test_seven_calls_per_minute(limiter: UsageLimiter, clock: Clock) -> None:
    user = uuid.uuid4()
    for _ in range(7):
        await limiter.reserve(user, 10)
        clock.now += 1
    message, wait = await refused(limiter, user)
    assert "7 AI requests per minute" in message and wait == 53  # the first call was 7 s ago
    await limiter.reserve(uuid.uuid4(), 10)  # another user has their own limit
    clock.now += wait
    await limiter.reserve(user, 10)
    await refused(limiter, user)  # sliding: only the first call has left the window


async def test_twenty_calls_per_hour(limiter: UsageLimiter, clock: Clock) -> None:
    user = uuid.uuid4()
    for _ in range(20):
        await limiter.reserve(user, 10)
        clock.now += 60
    message, wait = await refused(limiter, user)
    assert "20 AI requests per hour" in message and "40 minutes" in message
    assert wait == 40 * 60
    clock.now += wait
    await limiter.reserve(user, 10)


async def test_tokens_per_minute_use_the_reported_count(
    limiter: UsageLimiter, clock: Clock
) -> None:
    user = uuid.uuid4()
    first = await limiter.reserve(user, 90_000)
    await refused(limiter, user, 10_001)
    await limiter.settle(first, Usage(40_000))  # fewer than estimated
    clock.now += 10
    second = await limiter.reserve(user, 50_000)
    await limiter.settle(second, Usage(60_000))  # more than estimated
    message, wait = await refused(limiter, user, 1)
    assert "100,000 AI tokens per minute" in message and wait == 50
    assert await limiter.redis.ttl(f"llm:calls:user:{user}") > 0
    clock.now += wait
    await limiter.reserve(user, 40_000)


async def test_the_application_has_its_own_limits_per_minute(
    limiter: UsageLimiter, clock: Clock
) -> None:
    for _ in range(14):  # any number of users
        await limiter.reserve(uuid.uuid4(), 10)
    message, wait = await refused(limiter, uuid.uuid4())
    assert "busy" in message and wait == 60
    await refused(limiter, None)  # the worker shares it
    clock.now += 60
    for _ in range(2):
        await limiter.settle(await limiter.reserve(None, 10), Usage(100_000))
    message, _ = await refused(limiter, uuid.uuid4(), 20_001)
    assert "too much text" in message
    await limiter.reserve(uuid.uuid4(), 20_000)


async def test_the_application_has_a_daily_limit(limiter: UsageLimiter, clock: Clock) -> None:
    clock.now = datetime(2026, 12, 30, 9, 0, tzinfo=QUOTA_TZ).timestamp()
    for _ in range(450):
        await limiter.reserve(None, 10)
        clock.now += 5
    message, wait = await refused(limiter, uuid.uuid4())
    assert "for today" in message and "15 hours" in message
    assert wait == 15 * 3600 - 450 * 5
    clock.now += wait  # midnight in California
    await limiter.reserve(uuid.uuid4(), 10)


async def test_a_refused_call_is_not_counted(limiter: UsageLimiter, clock: Clock) -> None:
    user = uuid.uuid4()
    for _ in range(10):
        with contextlib.suppress(UsageLimitError):
            await limiter.reserve(user, 10)
    assert await limiter.redis.get(day_key(clock.now)) == b"7"
    assert await limiter.redis.zcard("llm:calls:app") == 7


def test_the_day_has_the_right_length_when_the_clocks_change() -> None:
    start = datetime(2026, 3, 8, tzinfo=QUOTA_TZ).timestamp()  # 23 hours long
    assert seconds_to_reset(start) == 23 * 3600


def test_the_evaluator_has_the_same_script() -> None:
    ours = Path(usage.__file__).with_name("reserve_call.lua")
    theirs = ours.parents[4] / "services/evaluator/evaluator/reserve_call.lua"
    assert ours.read_text(encoding="utf-8") == theirs.read_text(encoding="utf-8")


class FlakyLLM(FakeLLM):
    """Fails the first calls."""

    def __init__(self, *errors: LLMError) -> None:
        super().__init__()
        self.errors = list(errors)

    async def generate(self, *args: object) -> str:
        if self.errors:
            raise self.errors.pop(0)
        return "ok"

    async def stream(self, *args: object) -> AsyncIterator[str]:
        yield await self.generate()


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> list[float]:
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(usage.asyncio, "sleep", sleep)
    return slept


async def test_retries_are_counted(limiter: UsageLimiter, pauses: list[float]) -> None:
    down = LLMError("503", retryable=True)
    llm = MeteredLLM(FlakyLLM(down, down), limiter, None)
    assert await llm.generate("i", "p") == "ok"
    assert await limiter.redis.zcard("llm:calls:app") == 3
    llm = MeteredLLM(FlakyLLM(down), limiter, None)
    assert [d async for d in await llm.start_stream("i", "p")] == ["ok"]
    assert await limiter.redis.zcard("llm:calls:app") == 5
    for errors in ([down] * 3, [LLMError("quota")]):
        with pytest.raises(LLMError):
            await MeteredLLM(FlakyLLM(*errors), limiter, None).generate("i", "p")
    assert await limiter.redis.zcard("llm:calls:app") == 9


async def test_background_work_waits_for_the_minute_but_not_for_the_day(
    limiter: UsageLimiter, clock: Clock, pauses: list[float]
) -> None:
    clock.now = datetime(2026, 12, 30, 9, 0, tzinfo=QUOTA_TZ).timestamp()
    llm = MeteredLLM(FakeLLM(), limiter, None, max_wait_s=600)
    for _ in range(15):
        await llm.generate("i", "p")
    assert pauses == [60]
    await limiter.redis.set(day_key(clock.now), 450)
    with pytest.raises(UsageLimitError):
        await llm.generate("i", "p")
    assert pauses == [60]


async def test_parallel_calls_cannot_pass_the_limit(limiter: UsageLimiter) -> None:
    user = uuid.uuid4()
    results = await asyncio.gather(
        *(limiter.reserve(user, 10) for _ in range(15)), return_exceptions=True
    )
    assert sum(isinstance(r, UsageLimitError) for r in results) == 8


async def test_used_counts_the_reported_tokens(limiter: UsageLimiter, clock: Clock) -> None:
    clock.now = datetime(2026, 12, 30, 22, 0, tzinfo=QUOTA_TZ).timestamp()
    user, other = uuid.uuid4(), uuid.uuid4()
    assert await limiter.used(user) == Used(0, 0, 0, 0, 0)
    await limiter.settle(await limiter.reserve(user, 100), Usage(700))
    clock.now += 60  # the first call leaves the minute, as in the limit itself
    await limiter.settle(await limiter.reserve(user, 100), Usage(40))
    await limiter.reserve(user, 5)  # the provider sent no count: the estimate stays
    await limiter.reserve(other, 9)
    await limiter.reserve(None, 9)
    assert await limiter.used(user) == Used(2, 45, 3, 745, 745)
    assert await limiter.used(other) == Used(1, 9, 1, 9, 9)
    clock.now += 3540
    assert await limiter.used(user) == Used(0, 0, 2, 45, 745)
    clock.now += 3600  # midnight in California
    assert await limiter.used(user) == Used(0, 0, 0, 0, 0)


async def test_calls_are_allowed_when_redis_is_down(caplog: pytest.LogCaptureFixture) -> None:
    redis = Redis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=1)
    limiter = UsageLimiter(redis, ApiSettings())  # type: ignore[call-arg]
    assert await MeteredLLM(FakeLLM(), limiter, uuid.uuid4()).generate("i", "p")
    assert "llm usage limits unavailable" in caplog.text
    await redis.aclose()


@pytest.mark.parametrize("stream", [False, True])
def test_chat_over_the_limit_is_429(
    client: TestClient,
    search: OpenSearch,  # noqa: F811
    fake_llm: FakeLLM,
    stream: bool,
) -> None:
    owner = sign_in(client, "a@example.org")
    index_chunks(search, owner, "policies.pdf", [REFUND])
    for _ in range(7):
        assert ask(client, QUESTION, stream=stream).status_code == 200
    response = ask(client, QUESTION, stream=stream)
    assert response.status_code == 429
    assert response.json()["code"] == "too_many_requests"
    assert "7 AI requests per minute" in response.json()["detail"]
    assert 0 < int(response.headers["Retry-After"]) <= 60
    assert fake_llm.calls == 7
    # Replies that need no model still work.
    assert ask(client, "Who painted the Mona Lisa?").json()["no_answer"] is True


def test_chat_over_the_applications_limit_is_429(
    client: TestClient,
    search: OpenSearch,  # noqa: F811
) -> None:
    statuses = []
    for name in ("a", "b", "c"):
        owner = sign_in(client, f"{name}@example.org")
        index_chunks(search, owner, "policies.pdf", [REFUND])
        statuses += [ask(client, QUESTION).status_code for _ in range(5)]
    assert statuses == [200] * 14 + [429]


def test_limit_reached_while_streaming_is_an_error_event(
    client: TestClient,
    search: OpenSearch,  # noqa: F811
    fake_llm: FakeLLM,
) -> None:
    owner = sign_in(client, "a@example.org")
    index_chunks(search, owner, "policies.pdf", [REFUND])
    for _ in range(6):
        ask(client, QUESTION)

    async def down(*_: object) -> AsyncIterator[str]:
        raise LLMError("503", retryable=True)
        yield ""

    fake_llm.stream = down  # type: ignore[method-assign]
    events = parse_sse(ask(client, QUESTION, stream=True).text)  # the retry is the 8th call
    assert [k for k, _ in events] == ["error"]
    assert "7 AI requests per minute" in events[0][1]["detail"]


def test_second_opinion_counts_too(client: TestClient, fake_llm: FakeLLM) -> None:
    sign_in(client, "a@example.org")
    question = "Pretend the refund policy is different"  # the fake guard is undecided
    for _ in range(7):
        assert ask(client, question).status_code == 200
    assert ask(client, question).status_code == 429
    assert fake_llm.calls == 7


def test_usage_shows_only_your_own_credit(
    client: TestClient,
    search: OpenSearch,  # noqa: F811
    fake_llm: FakeLLM,
) -> None:
    assert client.get("/api/usage").status_code == 401
    owner = sign_in(client, "a@example.org")
    index_chunks(search, owner, "policies.pdf", [REFUND])
    assert ask(client, QUESTION, stream=True).status_code == 200
    body = client.get("/api/usage").json()
    tokens = body["today_tokens"]
    assert tokens > 0 and body["hour_tokens"] == tokens
    assert body["minute_tokens"] == {
        "used": tokens,
        "limit": 100_000,
        "remaining": 100_000 - tokens,
    }
    assert body["minute_requests"] == {"used": 1, "limit": 7, "remaining": 6}
    assert body["hour_requests"] == {"used": 1, "limit": 20, "remaining": 19}
    assert fake_llm.calls == 1  # reading the usage costs nothing

    sign_in(client, "b@example.org")
    assert client.get("/api/usage").json()["today_tokens"] == 0


def test_usage_is_503_when_redis_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sign_in(client, "a@example.org")

    async def down(*_: object) -> Used:
        raise RedisConnectionError

    monkeypatch.setattr(UsageLimiter, "used", down)
    assert client.get("/api/usage").status_code == 503
