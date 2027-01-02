"""The application's limits on Gemini calls, for the judge.

The chat, the ingest worker and the judge share one Gemini quota, so they share these limits
through Redis. Keep the keys in step with services/backend/app/clients/usage.py, and
reserve_call.lua with the file next to it.
"""

import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from redis import Redis

from evaluator.config import Settings
from evaluator.control import QUOTA_TZ

APP_CALLS_KEY = "llm:calls:app"
_RESERVE = Path(__file__).with_name("reserve_call.lua").read_text(encoding="utf-8")
MAX_WAIT_S = 600  # per call; the limits per minute clear sooner, the daily one usually does not


class QuotaExhausted(Exception):
    """The application may not call Gemini again soon."""


@dataclass(frozen=True)
class Reservation:
    call_id: str
    at: float
    tokens: int


class AppQuota:
    def __init__(
        self,
        redis: Redis,
        settings: Settings,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.redis, self.settings, self.sleep, self.clock = redis, settings, sleep, clock
        self._reserve = redis.register_script(_RESERVE)

    def take(self, prompt: str) -> Reservation:
        """Record one call, waiting for the limits per minute; QuotaExhausted for the daily one."""
        s, tokens, waited = self.settings, len(prompt.encode()) // 4 + 1, 0
        while True:
            now = self.clock()
            local = datetime.fromtimestamp(now, QUOTA_TZ)
            midnight = datetime.combine(
                local.date() + timedelta(days=1), datetime.min.time(), QUOTA_TZ
            )
            call = Reservation(uuid.uuid4().hex, now, tokens)
            reason, wait = self._reserve(
                keys=[APP_CALLS_KEY, f"llm:day:{local:%Y-%m-%d}"],
                args=[
                    repr(now),
                    call.call_id,
                    tokens,
                    max(math.ceil(midnight.timestamp() - now), 1),
                    s.llm_app_rpm,
                    s.llm_app_tpm,
                    s.llm_app_rpd,
                ],
            )
            if not reason:
                return call
            wait = max(int(wait), 1)
            waited += wait
            if waited > MAX_WAIT_S:
                if reason == b"app_day":
                    raise QuotaExhausted(
                        f"The app's daily limit of {s.llm_app_rpd} Gemini calls was reached. "
                        "Resume tomorrow."
                    )
                raise QuotaExhausted("The app's Gemini limits per minute stay full. Resume later.")
            self.sleep(wait)

    def settle(self, call: Reservation, response: Any) -> None:
        """Replace the estimated tokens with Gemini's own count, when it sent one."""
        total = getattr(getattr(response, "usage", None), "total_tokens", None)
        if not isinstance(total, int) or total == call.tokens:
            return
        with self.redis.pipeline(transaction=True) as pipe:
            # Add first: removing the only member would delete the key and its expiry.
            pipe.zadd(APP_CALLS_KEY, {f"{call.call_id}:{total}": call.at})
            pipe.zrem(APP_CALLS_KEY, f"{call.call_id}:{call.tokens}")
            pipe.expire(APP_CALLS_KEY, 60)
            pipe.execute()
