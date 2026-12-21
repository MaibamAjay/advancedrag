"""What the API and the `evaluator` service share through Redis.

Keep in step with services/evaluator/evaluator/control.py.
- `eval:golden`: the golden set's categories, published by the evaluator when it starts.
  Missing means the evaluator is not running, so no run can start.
- `eval:calls:<date>`: Gemini calls the evaluator made that day (Pacific time, when
  Gemini's daily quota resets), counted for the daily cap.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError
from redis.asyncio import Redis

GOLDEN_KEY = "eval:golden"
QUOTA_TZ = ZoneInfo("America/Los_Angeles")


class GoldenCategory(BaseModel):
    name: str
    cases: int
    answerable: int


class GoldenInfo(BaseModel):
    categories: list[GoldenCategory]
    judge_calls_per_case: int
    judge_model: str | None


def calls_key(now: datetime | None = None) -> str:
    return f"eval:calls:{(now or datetime.now(QUOTA_TZ)).astimezone(QUOTA_TZ):%Y-%m-%d}"


async def read_golden(redis: Redis) -> GoldenInfo | None:
    raw = await redis.get(GOLDEN_KEY)
    if raw is None:
        return None
    try:
        return GoldenInfo.model_validate_json(raw)
    except ValidationError:
        return None


async def calls_today(redis: Redis) -> int:
    raw = await redis.get(calls_key())
    return int(raw) if raw is not None else 0
