"""Celery tasks. The API sends `evaluator.tasks.run_offline_eval` by name (queue `eval`)."""

import logging
import uuid

from evaluator.celery_app import celery_app
from evaluator.config import get_settings
from evaluator.resources import get_redis, get_store
from evaluator.runner import run_offline

logger = logging.getLogger(__name__)


@celery_app.task(name="evaluator.tasks.run_offline_eval", bind=True)
def run_offline_eval(self, run_id: str) -> str:  # type: ignore[no-untyped-def]
    request_id = getattr(self.request, "request_id", None)
    logger.info("eval run %s received (request id %s)", run_id, request_id)
    return run_offline(uuid.UUID(run_id), get_settings(), get_store(), get_redis())
