"""Limits on language model use, below the quota of the Gemini project.

Every call to the model counts, not every question: a question makes one call for its answer and
up to three more (injection second opinion, follow-up, rewrite). Questions answered without the
model cost nothing. Retries are calls too, so they are made here and not by the SDK.

- The whole application: LLM_APP_RPM and LLM_APP_TPM (calls and tokens per minute) and
  LLM_APP_RPD (calls per day, until midnight Pacific time, when Gemini's quota resets). The chat,
  the worker and the evaluator's judge (services/evaluator/evaluator/quota.py) share these.
- Each user in the chat: LLM_USER_RPM, LLM_USER_TPM (per minute) and LLM_USER_RPH (per hour).

Minutes and hours are sliding windows in Redis (reserve_call.lua). A call is recorded before it is
made, with its prompt's estimated tokens; the provider's own count (prompt + reply) replaces the
estimate afterwards. So one reply can go over a token limit; the next call waits.

The same counts, and each user's tokens today, are what GET /api/usage shows (UsageLimiter.used).
"""

import asyncio
import logging
import math
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import HTTPException, status
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.clients.llm import LLMClient, LLMError, Usage
from app.config import CommonSettings
from app.evals.control import QUOTA_TZ

logger = logging.getLogger(__name__)

# Keep the keys in step with services/evaluator/evaluator/quota.py.
APP_CALLS_KEY = "llm:calls:app"
_RESERVE = Path(__file__).with_name("reserve_call.lua").read_text(encoding="utf-8")

ATTEMPTS = 3
RETRY_DELAY_S = 0.5  # doubles each time


def day_key(now: float) -> str:
    return f"llm:day:{datetime.fromtimestamp(now, QUOTA_TZ):%Y-%m-%d}"


def user_calls_key(user_id: uuid.UUID) -> str:
    return f"llm:calls:user:{user_id}"


def user_day_key(user_id: uuid.UUID, now: float) -> str:
    return f"llm:tokens:user:{user_id}:{datetime.fromtimestamp(now, QUOTA_TZ):%Y-%m-%d}"


def seconds_to_reset(now: float) -> int:
    """Until the next midnight Pacific time."""
    today = datetime.fromtimestamp(now, QUOTA_TZ).date()
    midnight = datetime.combine(today + timedelta(days=1), datetime.min.time(), QUOTA_TZ)
    return max(math.ceil(midnight.timestamp() - now), 1)


class UsageLimitError(HTTPException):
    """429 with Retry-After. Not an LLMError: no fallback may hide it."""

    def __init__(self, message: str, retry_after_s: int) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"{message} Please try again in {_duration(retry_after_s)}.",
            headers={"Retry-After": str(retry_after_s)},
        )


def _duration(seconds: int) -> str:
    if seconds <= 90:
        return f"{seconds} second{'' if seconds == 1 else 's'}"
    if seconds <= 90 * 60:
        return f"{math.ceil(seconds / 60)} minutes"
    return f"{math.ceil(seconds / 3600)} hours"


def estimate_tokens(text: str) -> int:
    """About 4 bytes per token; bytes, not characters, because other scripts need more tokens."""
    return len(text.encode()) // 4 + 1


@dataclass(frozen=True)
class Reservation:
    keys: tuple[str, ...]
    call_id: str
    at: float
    tokens: int
    day_tokens_key: str | None = None  # the user's total for the day


@dataclass(frozen=True)
class Used:
    """What one user has used in the chat: the last minute, the last hour and today."""

    minute_calls: int
    minute_tokens: int
    hour_calls: int
    hour_tokens: int
    day_tokens: int


class UsageLimiter:
    def __init__(
        self, redis: Redis, settings: CommonSettings, clock: Callable[[], float] = time.time
    ) -> None:
        self.redis, self.settings, self.clock = redis, settings, clock
        self._reserve = redis.register_script(_RESERVE)

    def _message(self, reason: str) -> str:
        s = self.settings
        return {
            "app_minute": "The assistant is busy: too many AI requests in the last minute.",
            "app_tokens": "The assistant is busy: too much text processed in the last minute.",
            "app_day": "The assistant has used all its AI requests for today.",
            "user_minute": f"You have reached the limit of {s.llm_user_rpm} AI requests per "
            "minute.",
            "user_tokens": f"You have reached the limit of {s.llm_user_tpm:,} AI tokens per "
            "minute.",
            "user_hour": f"You have reached the limit of {s.llm_user_rph} AI requests per hour.",
        }[reason]

    async def reserve(self, user_id: uuid.UUID | None, tokens: int) -> Reservation | None:
        """Record one call, or raise UsageLimitError. Without a user only the application's limits
        apply.

        Like the login limit, allows the call if Redis is unreachable, and logs it (None).
        """
        s, now = self.settings, self.clock()
        calls = (APP_CALLS_KEY, *([user_calls_key(user_id)] if user_id else []))
        day_tokens = user_day_key(user_id, now) if user_id else None
        call = Reservation(calls, uuid.uuid4().hex, now, tokens, day_tokens)
        try:
            reason, wait = await self._reserve(
                keys=[calls[0], day_key(now), *calls[1:], *([day_tokens] if day_tokens else [])],
                args=[
                    repr(now),
                    call.call_id,
                    tokens,
                    seconds_to_reset(now),
                    s.llm_app_rpm,
                    s.llm_app_tpm,
                    s.llm_app_rpd,
                    s.llm_user_rpm,
                    s.llm_user_tpm,
                    s.llm_user_rph,
                ],
            )
        except RedisError as exc:
            logger.warning("llm usage limits unavailable: %s", type(exc).__name__)
            return None
        if reason:
            logger.info("llm usage limit reached: %s (retry in %d s)", reason.decode(), wait)
            raise UsageLimitError(self._message(reason.decode()), max(int(wait), 1))
        return call

    async def settle(self, call: Reservation | None, usage: Usage) -> None:
        """Replace the estimate with the provider's count, when it sent one."""
        if call is None or usage.total_tokens in (None, call.tokens):
            return
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                for key, window in zip(call.keys, (60, 3600), strict=False):
                    # Add first: removing the only member would delete the key and its expiry.
                    pipe.zadd(key, {f"{call.call_id}:{usage.total_tokens}": call.at})
                    pipe.zrem(key, f"{call.call_id}:{call.tokens}")
                    pipe.expire(key, window)
                if call.day_tokens_key:
                    pipe.incrby(call.day_tokens_key, usage.total_tokens - call.tokens)
                await pipe.execute()
        except RedisError as exc:
            logger.warning("llm token count not saved: %s", type(exc).__name__)

    async def used(self, user_id: uuid.UUID) -> Used:
        """Reads only. Raises RedisError: a wrong zero would look like unused credit."""
        now = self.clock()
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.zrangebyscore(user_calls_key(user_id), f"({now - 3600!r}", "+inf", withscores=True)
            pipe.get(user_day_key(user_id, now))
            calls, day_tokens = await pipe.execute()
        hour = [(int(call.rsplit(b":", 1)[1]), at) for call, at in calls]
        minute = [tokens for tokens, at in hour if at > now - 60]
        return Used(
            minute_calls=len(minute),
            minute_tokens=sum(minute),
            hour_calls=len(hour),
            hour_tokens=sum(tokens for tokens, _ in hour),
            day_tokens=int(day_tokens or 0),
        )


class MeteredLLM:
    """The language model with every call checked and counted, for one user or for none.

    Over a limit it raises UsageLimitError, unless the limit clears within `max_wait_s`: then it
    waits (background work, where nobody is looking at the screen).
    """

    def __init__(
        self,
        llm: LLMClient,
        limiter: UsageLimiter,
        user_id: uuid.UUID | None,
        max_wait_s: int = 0,
    ) -> None:
        self.llm, self.limiter, self.user_id = llm, limiter, user_id
        self.max_wait_s = max_wait_s

    async def _reserve(self, instructions: str, prompt: str) -> Reservation | None:
        tokens, waited = estimate_tokens(instructions + prompt), 0
        while True:
            try:
                return await self.limiter.reserve(self.user_id, tokens)
            except UsageLimitError as exc:
                waited += exc.retry_after_s
                if waited > self.max_wait_s:
                    raise
                await asyncio.sleep(exc.retry_after_s)

    async def generate(self, instructions: str, prompt: str) -> str:
        for attempt in range(1, ATTEMPTS + 1):
            call, usage = await self._reserve(instructions, prompt), Usage()
            try:
                text = await self.llm.generate(instructions, prompt, usage)
            except LLMError as exc:
                await _pause_or_raise(exc, attempt)
            else:
                await self.limiter.settle(call, usage)
                return text
        raise AssertionError("unreachable")

    async def start_stream(self, instructions: str, prompt: str) -> AsyncIterator[str]:
        """Checks the limits now, while the response can still be a 429, then streams.

        A retry while streaming can still raise UsageLimitError.
        """
        first = await self._reserve(instructions, prompt)

        async def deltas() -> AsyncIterator[str]:
            call = first
            for attempt in range(1, ATTEMPTS + 1):
                usage, started = Usage(), False
                try:
                    async for delta in self.llm.stream(instructions, prompt, usage):
                        started = True
                        yield delta
                except LLMError as exc:
                    if started:  # part of the answer is already on the screen
                        raise
                    await _pause_or_raise(exc, attempt)
                    call = await self._reserve(instructions, prompt)
                else:
                    await self.limiter.settle(call, usage)
                    return

        return deltas()


async def _pause_or_raise(exc: LLMError, attempt: int) -> None:
    if not exc.retryable or attempt == ATTEMPTS:
        raise exc
    logger.warning("llm call failed (%s), attempt %d", exc, attempt)
    await asyncio.sleep(RETRY_DELAY_S * 2 ** (attempt - 1))
