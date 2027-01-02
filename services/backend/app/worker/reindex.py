"""Queue every document again, to fill a new search index: `python -m app.worker.reindex`.

Each document is parsed and embedded from its stored file, and its sample questions are written
again, which uses LLM calls (see LLM_APP_RPD).
"""

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.config import get_worker_settings
from app.db.models import Document


def queue_all() -> int:
    from app.worker.tasks import ingest_document

    engine = create_engine(get_worker_settings().database_url)
    with Session(engine) as session:
        ids = session.scalars(
            select(Document.id).where(Document.status == "ready").order_by(Document.created_at)
        ).all()
    engine.dispose()
    for document_id in ids:
        ingest_document.delay(str(document_id))
    return len(ids)


if __name__ == "__main__":
    print(f"queued {queue_all()} documents")
