"""ingest_document's error handling: what is retried and what fails the document at once."""

import uuid
from types import SimpleNamespace

import pytest
from opensearchpy.exceptions import ConnectionError as SearchConnectionError

import app.worker.tasks as tasks
from app.rag.parsing import ParseError

DOC_ID = uuid.uuid4()


@pytest.fixture
def failed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[uuid.UUID, str]]:
    marked: list[tuple[uuid.UUID, str]] = []
    monkeypatch.setattr(tasks, "get_resources", lambda: SimpleNamespace(sessions=None))
    monkeypatch.setattr(tasks, "mark_failed", lambda _s, doc_id, msg: marked.append((doc_id, msg)))
    return marked


def run_with(monkeypatch: pytest.MonkeyPatch, error: Exception, retries: int = 0) -> None:
    def raise_error(*_args: object) -> None:
        raise error

    monkeypatch.setattr("app.worker.ingest.ingest", raise_error)
    tasks.ingest_document.push_request(retries=retries)
    try:
        tasks.ingest_document.run(str(DOC_ID))
    finally:
        tasks.ingest_document.pop_request()


def test_transient_error_is_retried_not_failed(
    monkeypatch: pytest.MonkeyPatch, failed: list
) -> None:
    # Called directly (outside a worker) Celery's retry() re-raises the original error.
    with pytest.raises(SearchConnectionError):
        run_with(monkeypatch, SearchConnectionError("N/A", "connection refused", None), retries=0)
    assert failed == []


def test_transient_error_after_last_retry_fails_the_document(
    monkeypatch: pytest.MonkeyPatch, failed: list
) -> None:
    run_with(
        monkeypatch,
        SearchConnectionError("N/A", "connection refused", None),
        retries=tasks.MAX_RETRIES,
    )
    assert failed == [(DOC_ID, "Processing failed (ConnectionError).")]


def test_parse_error_fails_at_once_with_its_message(
    monkeypatch: pytest.MonkeyPatch, failed: list
) -> None:
    run_with(monkeypatch, ParseError("Could not read the file."))
    assert failed == [(DOC_ID, "Could not read the file.")]


def test_missing_file_is_not_retried(monkeypatch: pytest.MonkeyPatch, failed: list) -> None:
    run_with(monkeypatch, FileNotFoundError("gone"))
    assert failed == [(DOC_ID, "The uploaded file is missing. Upload it again.")]


def test_unexpected_error_fails_without_retry(
    monkeypatch: pytest.MonkeyPatch, failed: list
) -> None:
    run_with(monkeypatch, ValueError("boom"))
    assert failed == [(DOC_ID, "Processing failed (ValueError).")]


def test_backoff_grows() -> None:
    assert [tasks._backoff_seconds(n) for n in range(3)] == [10, 20, 40]
