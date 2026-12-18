"""Async Redis client factory (used by the API for health checks and, later, rate limits)."""

from redis.asyncio import Redis

SOCKET_TIMEOUT_S = 5


def make_async_redis(redis_url: str) -> Redis:
    return Redis.from_url(
        redis_url,
        socket_timeout=SOCKET_TIMEOUT_S,
        socket_connect_timeout=SOCKET_TIMEOUT_S,
    )
