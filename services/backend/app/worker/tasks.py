"""Celery tasks: ingest_document(document_id), then generate_topics(document_id)."""

import logging
import uuid

from billiard.exceptions import SoftTimeLimitExceeded
from celery import Task
from opensearchpy.exceptions import ConnectionError as SearchConnectionError
from opensearchpy.exceptions import ConnectionTimeout
from sqlalchemy.exc import OperationalError

from app.clients.llm import LLMError
from app.clients.usage import UsageLimitError
from app.logs import request_id_var
from app.rag.parsing import ParseError
from app.rag.topics import TopicError
from app.worker.celery_app import celery_app
from app.worker.ingest import mark_failed
from app.worker.queue import INGEST_TASK
from app.worker.resources import get_resources
from app.worker.topics import TopicsUnavailable, index_topics, set_topic_status

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
# Infrastructure hiccups worth retrying; anything else fails the document at once.
TRANSIENT_ERRORS = (SearchConnectionError, ConnectionTimeout, OperationalError, OSError)


def _backoff_seconds(retries: int) -> int:
    return min(10 * 2**retries, 300)  # 10s, 20s, 40s


def _queue_topics(document_id: uuid.UUID) -> None:
    """The document is ready either way: without topics only the topical guardrail is skipped."""
    try:
        generate_topics.apply_async(
            args=[str(document_id)], headers={"request_id": request_id_var.get()}
        )
    except Exception as exc:
        logger.error("document %s: topics not queued (%s)", document_id, type(exc).__name__)


@celery_app.task(bind=True, name=INGEST_TASK, max_retries=MAX_RETRIES)
def ingest_document(self: Task, document_id: str) -> None:
    from app.worker.ingest import ingest

    doc_id = uuid.UUID(document_id)
    resources = get_resources()
    try:
        if ingest(doc_id, resources) is not None:
            _queue_topics(doc_id)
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


@celery_app.task(bind=True, max_retries=MAX_RETRIES)
def generate_topics(self: Task, document_id: str) -> None:
    """Sample questions for the topical guardrail. Never changes the document's own status."""
    doc_id = uuid.UUID(document_id)
    resources = get_resources()
    try:
        index_topics(doc_id, resources)
    except TopicsUnavailable as exc:
        logger.warning("document %s: no topical guardrail, %s", doc_id, exc)
        set_topic_status(resources, doc_id, "failed")
    except UsageLimitError as exc:  # the daily limit: retrying today would not help
        logger.error(
            "document %s: no topical guardrail, %s Then run `python -m app.worker.topics`",
            doc_id,
            exc.detail,
        )
        set_topic_status(resources, doc_id, "failed")
    except (LLMError, TopicError, *TRANSIENT_ERRORS) as exc:
        if self.request.retries < MAX_RETRIES:
            delay = 60 * 2**self.request.retries  # outlasts a per-minute quota
            logger.warning("document %s: topics failed (%s), retry in %ds", doc_id, exc, delay)
            raise self.retry(exc=exc, countdown=delay) from None
        logger.error("document %s: topics failed after %d retries", doc_id, MAX_RETRIES)
        set_topic_status(resources, doc_id, "failed")
    except Exception:
        logger.exception("document %s: topics failed", doc_id)
        set_topic_status(resources, doc_id, "failed")
