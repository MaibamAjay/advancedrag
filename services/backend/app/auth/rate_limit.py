"""Login rate limit: N attempts per minute per (email, client IP), counted in Redis."""

import hashlib
import logging

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

WINDOW_S = 60


def _key(email: str, client_ip: str) -> str:
    # Hash so raw email addresses are not stored as Redis keys.
    digest = hashlib.sha256(f"{email}|{client_ip}".encode()).hexdigest()
    return f"ratelimit:login:{digest}"


async def login_attempt_allowed(redis: Redis, email: str, client_ip: str, limit: int) -> bool:
    """Count this attempt; False once the limit for the current window is exceeded.

    Fails open (allows the attempt) if Redis is unreachable, and logs it.
    """
    key = _key(email, client_ip)
    try:
        async with redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, WINDOW_S, nx=True)
            count, _ = await pipe.execute()
    except RedisError as exc:
        logger.warning("login rate limit unavailable: %s", type(exc).__name__)
        return True
    return int(count) <= limit
