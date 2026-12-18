"""Celery application for the ingestion worker.

Start with: celery -A app.worker.celery_app worker --concurrency=1
Docling and both encoders load once per worker process (worker_process_init).
"""

from typing import Any

from celery import Celery, Task
from celery.signals import setup_logging, task_postrun, task_prerun, worker_process_init

from app.config import get_worker_settings
from app.logs import configure_logging, request_id_var

settings = get_worker_settings()

celery_app = Celery(
    "rag",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.worker.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_time_limit=1800,  # Docling with OCR is slow on CPU
    task_soft_time_limit=1740,
    task_reject_on_worker_lost=True,
    task_ignore_result=True,  # status lives in Postgres
    broker_connection_retry_on_startup=True,
    result_expires=86400,
)


@setup_logging.connect
def _configure_logging(**_: Any) -> None:
    """JSON lines, like the API (connecting this stops Celery from configuring logging)."""
    configure_logging(settings.log_level)


@worker_process_init.connect
def _load_resources(**_: Any) -> None:
    from app.worker.resources import init_resources

    init_resources()


@task_prerun.connect
def _bind_request_id(task: Task | None = None, task_id: str | None = None, **_: Any) -> None:
    request_id = getattr(task.request, "request_id", None) if task is not None else None
    request_id_var.set(request_id or task_id)


@task_postrun.connect
def _clear_request_id(**_: Any) -> None:
    request_id_var.set(None)
