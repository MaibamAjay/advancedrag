"""Limits on each user's language model use, so that a few people can share one small quota.

Every call to the model counts, not every question: a question makes one call for its answer and
up to three more (injection second opinion, follow-up, rewrite). Questions answered without the
model cost nothing. Four limits, all over sliding windows in Redis:
- LLM_MAX_ACTIVE_USERS: people whose calls fall in the same minute,
- LLM_USER_RPM and LLM_USER_TPM: one user's calls and tokens (prompt + reply) per minute,
- LLM_USER_RPH: one user's calls per hour.

A call is recorded before it is made, with its prompt's estimated tokens; the provider's own count
replaces the estimate afterwards. So one reply can go over the token limit; the next call waits.
"""

import logging
import math
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from fastapi import HTTPException, status
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.clients.llm import LLMClient, Usage
from app.config import ApiSettings

logger = logging.getLogger(__name__)

HOUR_S = 3600
ACTIVE_KEY = "llm:active"  # sorted set: user id -> time of their latest call

# Checks every limit and records the call in one step, so parallel questions cannot slip past.
# The user's calls are a sorted set: "<call id>:<tokens>" -> time.
# Returns {"", 0}, or the limit that takes longest to clear and the seconds until it does.
_RESERVE = """
local calls_key, active_key = KEYS[1], KEYS[2]
local now, user, call_id = tonumber(ARGV[1]), ARGV[2], ARGV[3]
local tokens, max_users = tonumber(ARGV[4]), tonumber(ARGV[5])
local rpm, tpm, rph = tonumber(ARGV[6]), tonumber(ARGV[7]), tonumber(ARGV[8])

redis.call('ZREMRANGEBYSCORE', calls_key, '-inf', now - 3600)
redis.call('ZREMRANGEBYSCORE', active_key, '-inf', now - 60)

local reason, wait = '', 0
local function blocked(name, free_at)
  if free_at - now > wait then reason, wait = name, free_at - now end
end

local flat = redis.call('ZRANGE', calls_key, 0, -1, 'WITHSCORES')
local hour, minute, used = {}, {}, 0
for i = 1, #flat, 2 do
  local at = tonumber(flat[i + 1])
  hour[#hour + 1] = at
  if at > now - 60 then
    local spent = tonumber(string.match(flat[i], ':(%d+)$'))
    minute[#minute + 1] = {at = at, tokens = spent}
    used = used + spent
  end
end

if #hour >= rph then blocked('hour', hour[#hour - rph + 1] + 3600) end
if #minute >= rpm then blocked('minute', minute[#minute - rpm + 1].at + 60) end
if used + tokens > tpm then
  local left, free_at = used, now + 60
  for _, call in ipairs(minute) do
    left = left - call.tokens
    free_at = call.at + 60
    if left + tokens <= tpm then break end
  end
  blocked('tokens', free_at)
end
if not redis.call('ZSCORE', active_key, user) then
  local active = redis.call('ZRANGE', active_key, 0, -1, 'WITHSCORES')
  local n = #active / 2
  if n >= max_users then
    blocked('users', tonumber(active[2 * (n - max_users + 1)]) + 60)
  end
end
if reason ~= '' then return {reason, math.ceil(wait)} end

redis.call('ZADD', calls_key, ARGV[1], call_id .. ':' .. ARGV[4])
redis.call('EXPIRE', calls_key, 3600)
redis.call('ZADD', active_key, ARGV[1], user)
redis.call('EXPIRE', active_key, 60)
return {'', 0}
"""


class UsageLimitError(HTTPException):
    """429 with Retry-After. Not an LLMError: no fallback may hide it."""

    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"{message} Please try again in {_duration(retry_after_s)}.",
            headers={"Retry-After": str(retry_after_s)},
        )


def _duration(seconds: int) -> str:
    if seconds <= 90:
        return f"{seconds} second{'' if seconds == 1 else 's'}"
    return f"{math.ceil(seconds / 60)} minutes"


def estimate_tokens(text: str) -> int:
    """About 4 bytes per token; bytes, not characters, because other scripts need more tokens."""
    return len(text.encode()) // 4 + 1


@dataclass(frozen=True)
class Reservation:
    key: str
    call_id: str
    at: float
    tokens: int


class UsageLimiter:
    def __init__(
        self, redis: Redis, settings: ApiSettings, clock: Callable[[], float] = time.time
    ) -> None:
        self.redis, self.settings, self.clock = redis, settings, clock
        self._reserve = redis.register_script(_RESERVE)

    def _message(self, reason: str) -> str:
        s = self.settings
        return {
            "users": "The assistant is busy with other people's questions.",
            "minute": f"You have reached the limit of {s.llm_user_rpm} AI requests per minute.",
            "tokens": f"You have reached the limit of {s.llm_user_tpm:,} AI tokens per minute.",
            "hour": f"You have reached the limit of {s.llm_user_rph} AI requests per hour.",
        }[reason]

    async def reserve(self, user_id: uuid.UUID, tokens: int) -> Reservation | None:
        """Record one call, or raise UsageLimitError.

        Like the login limit, allows the call if Redis is unreachable, and logs it (None).
        """
        s = self.settings
        call = Reservation(f"llm:calls:{user_id}", uuid.uuid4().hex, self.clock(), tokens)
        try:
            reason, wait = await self._reserve(
                keys=[call.key, ACTIVE_KEY],
                args=[
                    repr(call.at),
                    str(user_id),
                    call.call_id,
                    tokens,
                    s.llm_max_active_users,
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
        if call is None or usage.total_tokens is None:
            return
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                # Add first: removing the only member would delete the key and its expiry.
                pipe.zadd(call.key, {f"{call.call_id}:{usage.total_tokens}": call.at})
                if usage.total_tokens != call.tokens:
                    pipe.zrem(call.key, f"{call.call_id}:{call.tokens}")
                pipe.expire(call.key, HOUR_S)
                await pipe.execute()
        except RedisError as exc:
            logger.warning("llm token count not saved: %s", type(exc).__name__)


class MeteredLLM:
    """The language model as one user may use it: every call is checked and counted."""

    def __init__(self, llm: LLMClient, limiter: UsageLimiter, user_id: uuid.UUID) -> None:
        self.llm, self.limiter, self.user_id = llm, limiter, user_id

    async def _reserve(self, instructions: str, prompt: str) -> Reservation | None:
        return await self.limiter.reserve(self.user_id, estimate_tokens(instructions + prompt))

    async def generate(self, instructions: str, prompt: str) -> str:
        call, usage = await self._reserve(instructions, prompt), Usage()
        text = await self.llm.generate(instructions, prompt, usage)
        await self.limiter.settle(call, usage)
        return text

    async def start_stream(self, instructions: str, prompt: str) -> AsyncIterator[str]:
        """Checks the limits now, while the response can still be a 429, then streams."""
        call = await self._reserve(instructions, prompt)

        async def deltas() -> AsyncIterator[str]:
            usage = Usage()
            async for delta in self.llm.stream(instructions, prompt, usage):
                yield delta
            await self.limiter.settle(call, usage)

        return deltas()
