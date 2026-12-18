"""Celery tasks. One task: ingest_document(document_id)."""

import logging
import uuid

from billiard.exceptions import SoftTimeLimitExceeded
from celery import Task
from opensearchpy.exceptions import ConnectionError as SearchConnectionError
from opensearchpy.exceptions import ConnectionTimeout
from sqlalchemy.exc import OperationalError

from app.rag.parsing import ParseError
from app.worker.celery_app import celery_app
from app.worker.ingest import mark_failed
from app.worker.queue import INGEST_TASK
from app.worker.resources import get_resources

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
# Infrastructure hiccups worth retrying; anything else fails the document at once.
TRANSIENT_ERRORS = (SearchConnectionError, ConnectionTimeout, OperationalError, OSError)


def _backoff_seconds(retries: int) -> int:
    return min(10 * 2**retries, 300)  # 10s, 20s, 40s


@celery_app.task(bind=True, name=INGEST_TASK, max_retries=MAX_RETRIES)
def ingest_document(self: Task, document_id: str) -> None:
    from app.worker.ingest import ingest

    doc_id = uuid.UUID(document_id)
    resources = get_resources()
    try:
        ingest(doc_id, resources)
    except ParseError as exc:
        logger.warning("document %s could not be parsed: %s", doc_id, exc)
        mark_failed(resources.sessions, doc_id, str(exc))
    except FileNotFoundError:
        logger.error("document %s: stored file is missing", doc_id)
        mark_failed(resources.sessions, doc_id, "The uploaded file is missing. Upload it again.")
    except SoftTimeLimitExceeded:
        logger.error("document %s hit the time limit", doc_id)
        mark_failed(resources.sessions, doc_id, "Processing took too long and was stopped.")
    except TRANSIENT_ERRORS as exc:
        if self.request.retries < MAX_RETRIES:
            delay = _backoff_seconds(self.request.retries)
            logger.warning(
                "document %s: %s, retry %d in %ds",
                doc_id,
                type(exc).__name__,
                self.request.retries + 1,
                delay,
            )
            raise self.retry(exc=exc, countdown=delay) from None
        logger.exception("document %s failed after %d retries", doc_id, MAX_RETRIES)
        mark_failed(resources.sessions, doc_id, f"Processing failed ({type(exc).__name__}).")
    except Exception as exc:
        logger.exception("document %s failed", doc_id)
        mark_failed(resources.sessions, doc_id, f"Processing failed ({type(exc).__name__}).")
