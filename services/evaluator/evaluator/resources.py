"""Shared clients for the worker process (one Postgres engine, one Redis client)."""

import logging
from functools import lru_cache

from redis import Redis

from evaluator.config import get_settings
from evaluator.control import publish_golden, withdraw_golden
from evaluator.golden import golden_info, load_cases
from evaluator.scoring import JUDGE_CALLS_PER_CASE
from evaluator.store import Store, make_engine

logger = logging.getLogger(__name__)


@lru_cache
def get_store() -> Store:
    return Store(make_engine(get_settings().database_url))


@lru_cache
def get_redis() -> Redis:
    return Redis.from_url(get_settings().redis_url, socket_timeout=5, socket_connect_timeout=5)


def announce() -> None:
    """Publish the golden set for the panel and release runs cut short by a restart."""
    settings = get_settings()
    cases = load_cases(settings.golden_path)
    publish_golden(get_redis(), golden_info(cases, JUDGE_CALLS_PER_CASE, settings.judge_model))
    stopped = get_store().stop_interrupted()
    logger.info(
        "evaluator ready: %d golden cases, judge %s, %d interrupted run(s) marked stopped",
        len(cases),
        settings.judge_model or "(not set)",
        stopped,
    )


def withdraw() -> None:
    try:
        withdraw_golden(get_redis())
    except Exception:  # shutting down: Redis may already be gone
        logger.warning("could not withdraw the golden set from Redis")
