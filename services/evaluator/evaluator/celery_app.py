"""Celery worker for evaluation runs, on its own queue `eval`.

Start with: celery -A evaluator.celery_app worker -Q eval --concurrency=1
At startup it publishes the golden set's categories to Redis (the API's sign that the
evaluator is up) and marks runs left `running` by a restart as `stopped`.
"""

import logging
import os
from typing import Any

# Before DeepEval is imported anywhere: no usage data, no .env files read from the cwd.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")

from celery import Celery  # noqa: E402
from celery.signals import setup_logging, worker_ready, worker_shutdown  # noqa: E402

from evaluator.config import get_settings  # noqa: E402

settings = get_settings()

celery_app = Celery("evaluator", broker=settings.redis_url, include=["evaluator.tasks"])
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    task_default_queue="eval",
    worker_prefetch_multiplier=1,
    task_acks_late=False,  # a run interrupted by a restart is marked stopped, then resumed
    task_ignore_result=True,  # status lives in Postgres
    task_time_limit=4 * 3600,
    broker_connection_retry_on_startup=True,
)


@setup_logging.connect
def _configure_logging(**_: Any) -> None:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@worker_ready.connect
def _announce(**_: Any) -> None:
    from evaluator.resources import announce

    announce()


@worker_shutdown.connect
def _withdraw(**_: Any) -> None:
    from evaluator.resources import withdraw

    withdraw()
