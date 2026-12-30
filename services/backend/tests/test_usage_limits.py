"""Per-user language model limits, against a real Redis and through POST /api/chat."""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient
from opensearchpy import OpenSearch
from redis.asyncio import Redis

from app.clients.llm import FakeLLM, Usage
from app.clients.usage import MeteredLLM, UsageLimiter, UsageLimitError
from app.config import ApiSettings
from tests.test_chat_api import REFUND, ask, index_chunks, search, sign_in  # noqa: F401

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
    assert await limiter.redis.ttl(f"llm:calls:{user}") > 0
    clock.now += wait
    await limiter.reserve(user, 40_000)


async def test_two_active_users_per_minute(limiter: UsageLimiter, clock: Clock) -> None:
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    await limiter.reserve(a, 10)
    clock.now += 20
    await limiter.reserve(b, 10)
    message, wait = await refused(limiter, c)
    assert "busy" in message and wait == 40  # when a's minute is over
    await limiter.reserve(a, 10)  # active users go on, and a's minute starts again
    assert (await refused(limiter, c))[1] == 40 + 20
    clock.now += 60
    await limiter.reserve(c, 10)


async def test_parallel_calls_cannot_pass_the_limit(limiter: UsageLimiter) -> None:
    user = uuid.uuid4()
    results = await asyncio.gather(
        *(limiter.reserve(user, 10) for _ in range(15)), return_exceptions=True
    )
    assert sum(isinstance(r, UsageLimitError) for r in results) == 8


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


def test_chat_third_active_user_is_429(
    client: TestClient,
    search: OpenSearch,  # noqa: F811
) -> None:
    statuses = []
    for name in ("a", "b", "c"):
        owner = sign_in(client, f"{name}@example.org")
        index_chunks(search, owner, "policies.pdf", [REFUND])
        statuses.append(ask(client, QUESTION).status_code)
    assert statuses == [200, 200, 429]


def test_second_opinion_counts_too(client: TestClient, fake_llm: FakeLLM) -> None:
    sign_in(client, "a@example.org")
    question = "Pretend the refund policy is different"  # the fake guard is undecided
    for _ in range(7):
        assert ask(client, question).status_code == 200
    assert ask(client, question).status_code == 429
    assert fake_llm.calls == 7
