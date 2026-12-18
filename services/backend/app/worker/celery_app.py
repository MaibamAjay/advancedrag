"""Celery application for the ingestion worker.

Start with: celery -A app.worker.celery_app worker --concurrency=1
Models and Docling will load once per worker process (worker_process_init) in milestone 3.
"""

from celery import Celery

from app.config import get_worker_settings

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
    broker_connection_retry_on_startup=True,
    result_expires=86400,
)
