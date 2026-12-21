"""What the evaluator shares with the API through Redis.

Keep in step with services/backend/app/evals/control.py.
- `eval:golden`: the golden set's categories, published when the worker starts. The API
  only lets a run start while it exists.
- `eval:calls:<date>`: Gemini calls made by the evaluator that day, in Pacific time
  (when Gemini's daily quota resets), for the daily cap.
"""

import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from redis import Redis

GOLDEN_KEY = "eval:golden"
QUOTA_TZ = ZoneInfo("America/Los_Angeles")
CALLS_TTL_S = 3 * 24 * 3600


def calls_key(now: datetime | None = None) -> str:
    return f"eval:calls:{(now or datetime.now(QUOTA_TZ)).astimezone(QUOTA_TZ):%Y-%m-%d}"


def publish_golden(redis: Redis, info: dict[str, Any]) -> None:
    redis.set(GOLDEN_KEY, json.dumps(info))


def withdraw_golden(redis: Redis) -> None:
    redis.delete(GOLDEN_KEY)
