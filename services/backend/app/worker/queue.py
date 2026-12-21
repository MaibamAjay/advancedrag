"""Enqueue jobs from the API without importing worker or evaluator code.

The job carries only the document id; the request id travels as a message header
so worker log lines can be matched to the upload request.
"""

import uuid
from typing import Protocol

from celery import Celery

INGEST_TASK = "app.worker.tasks.ingest_document"
# Run by the separate `evaluator` service (DeepEval), on its own queue.
EVAL_TASK = "evaluator.tasks.run_offline_eval"
EVAL_QUEUE = "eval"


class JobQueue(Protocol):
    def enqueue_ingest(self, document_id: uuid.UUID, request_id: str | None) -> None: ...

    def enqueue_eval(self, run_id: uuid.UUID, request_id: str | None) -> None: ...


class CeleryJobQueue:
    def __init__(self, redis_url: str) -> None:
        self.app = Celery("rag-api", broker=redis_url)
        self.app.conf.update(
            task_serializer="json",
            accept_content=["json"],
            broker_connection_timeout=5,
            broker_connection_max_retries=2,
        )

    def enqueue_ingest(self, document_id: uuid.UUID, request_id: str | None) -> None:
        self.app.send_task(
            INGEST_TASK,
            args=[str(document_id)],
            headers={"request_id": request_id} if request_id else None,
            retry=True,
            retry_policy={"max_retries": 2, "interval_start": 0.2, "interval_step": 0.5},
        )

    def enqueue_eval(self, run_id: uuid.UUID, request_id: str | None) -> None:
        self.app.send_task(
            EVAL_TASK,
            args=[str(run_id)],
            queue=EVAL_QUEUE,
            headers={"request_id": request_id} if request_id else None,
            retry=True,
            retry_policy={"max_retries": 2, "interval_start": 0.2, "interval_step": 0.5},
        )
