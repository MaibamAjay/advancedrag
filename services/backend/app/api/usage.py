"""GET /api/usage: the signed-in user's tokens and model calls in the chat, and what is left.

The numbers are the ones the limits are checked against (app/clients/usage.py). Minutes and hours
are sliding windows, so credit comes back bit by bit, not all at once.
"""

import logging

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel
from redis.exceptions import RedisError

from app.auth.deps import CurrentUser, SettingsDep
from app.clients.usage import UsageLimiter

logger = logging.getLogger(__name__)

router = APIRouter(tags=["usage"])


class Credit(BaseModel):
    used: int  # can be over the limit: a reply's length is only known afterwards
    limit: int
    remaining: int


class UsageResponse(BaseModel):
    minute_tokens: Credit
    minute_requests: Credit
    hour_requests: Credit
    # No limit on these two.
    hour_tokens: int
    today_tokens: int  # since midnight Pacific time, like the application's daily limit


def _credit(used: int, limit: int) -> Credit:
    return Credit(used=used, limit=limit, remaining=max(limit - used, 0))


@router.get("/usage")
async def usage(request: Request, user: CurrentUser, settings: SettingsDep) -> UsageResponse:
    limiter: UsageLimiter = request.app.state.usage_limiter
    try:
        used = await limiter.used(user.id)
    except RedisError as exc:
        logger.warning("llm usage not readable: %s", type(exc).__name__)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Usage is not available right now"
        ) from None
    return UsageResponse(
        minute_tokens=_credit(used.minute_tokens, settings.llm_user_tpm),
        minute_requests=_credit(used.minute_calls, settings.llm_user_rpm),
        hour_requests=_credit(used.hour_calls, settings.llm_user_rph),
        hour_tokens=used.hour_tokens,
        today_tokens=used.day_tokens,
    )
