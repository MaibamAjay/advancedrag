"""/api/documents: upload, list, get, delete. Every query is filtered by owner."""

import hashlib
import logging
import uuid
from datetime import datetime
from pathlib import PurePath
from typing import Annotated, BinaryIO, Literal
from urllib.parse import quote

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile, status
from opensearchpy import AsyncOpenSearch
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from app.auth.deps import CurrentUser, SettingsDep
from app.db.models import Document
from app.db.session import SessionDep
from app.logs import request_id_var
from app.rag.formats import SUPPORTED_TYPES, content_type_for
from app.storage.base import Storage
from app.worker.queue import JobQueue

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

READ_CHUNK = 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024
MAX_FILENAME_CHARS = 255

DocumentStatus = Literal["queued", "processing", "ready", "failed"]


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    status: DocumentStatus
    error: str | None
    page_count: int | None
    chunk_count: int | None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]


def _clean_filename(raw: str | None) -> str:
    name = PurePath((raw or "").replace("\\", "/")).name
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if len(name) > MAX_FILENAME_CHARS:
        suffix = PurePath(name).suffix[:20]
        name = name[: MAX_FILENAME_CHARS - len(suffix)] + suffix
    return name or "document"


def _hash_and_size(stream: BinaryIO) -> tuple[str, int]:
    stream.seek(0)
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(READ_CHUNK):
        digest.update(block)
        size += len(block)
    stream.seek(0)
    return digest.hexdigest(), size


async def _owned_document(
    session: SessionDep, user: CurrentUser, document_id: uuid.UUID
) -> Document:
    doc = await session.scalar(
        select(Document).where(Document.id == document_id, Document.owner_id == user.id)
    )
    if doc is None:  # another user's document is "not found", never "forbidden"
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return doc


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    user: CurrentUser,
    session: SessionDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File()],
) -> DocumentResponse:
    limit = settings.max_upload_mb * 1024 * 1024
    too_large = HTTPException(
        status.HTTP_413_CONTENT_TOO_LARGE, f"The file is larger than {settings.max_upload_mb} MB"
    )
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + MULTIPART_OVERHEAD:
        raise too_large

    filename = _clean_filename(file.filename)
    content_type = content_type_for(filename)
    if content_type is None:
        allowed = ", ".join(sorted(SUPPORTED_TYPES))
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Unsupported file type. Allowed: {allowed}"
        )

    sha256, size = await run_in_threadpool(_hash_and_size, file.file)
    if size == 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The file is empty")
    if size > limit:
        raise too_large

    duplicate = await session.scalar(
        select(Document.id).where(Document.owner_id == user.id, Document.sha256 == sha256)
    )
    if duplicate is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "You have already uploaded this file")

    document_id = uuid.uuid4()
    storage: Storage = request.app.state.storage
    storage_key = f"{user.id}/{document_id}{PurePath(filename).suffix.lower()}"
    await run_in_threadpool(storage.save, storage_key, file.file)

    doc = Document(
        id=document_id,
        owner_id=user.id,
        filename=filename,
        content_type=content_type,
        size_bytes=size,
        storage_key=storage_key,
        sha256=sha256,
        status="queued",
    )
    session.add(doc)
    try:
        await session.commit()
    except IntegrityError:  # the same file uploaded twice at once
        await session.rollback()
        await run_in_threadpool(storage.delete, storage_key)
        raise HTTPException(
            status.HTTP_409_CONFLICT, "You have already uploaded this file"
        ) from None
    await session.refresh(doc)

    queue: JobQueue = request.app.state.job_queue
    try:
        await run_in_threadpool(queue.enqueue_ingest, document_id, request_id_var.get())
    except Exception as exc:
        logger.error("could not enqueue document %s: %s", document_id, type(exc).__name__)
        doc.status, doc.error = "failed", "Could not start processing. Delete and upload it again."
        await session.commit()
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Processing is unavailable right now"
        ) from None

    logger.info("document %s uploaded (%d bytes, %s)", document_id, size, content_type)
    return DocumentResponse.model_validate(doc)


@router.get("")
async def list_documents(user: CurrentUser, session: SessionDep) -> DocumentListResponse:
    rows = await session.scalars(
        select(Document)
        .where(Document.owner_id == user.id)
        .order_by(Document.created_at.desc(), Document.id)
    )
    return DocumentListResponse(documents=[DocumentResponse.model_validate(d) for d in rows])


@router.get("/{document_id}")
async def get_document(
    document_id: uuid.UUID, user: CurrentUser, session: SessionDep
) -> DocumentResponse:
    return DocumentResponse.model_validate(await _owned_document(session, user, document_id))


@router.get("/{document_id}/file", response_class=Response)
async def download_document(
    document_id: uuid.UUID, request: Request, user: CurrentUser, session: SessionDep
) -> Response:
    """The original file. PDFs open inline (citations link to `#page=N`); other types download.

    User files never run as active content on our origin: `sandbox` CSP and nosniff.
    """
    doc = await _owned_document(session, user, document_id)
    storage: Storage = request.app.state.storage
    try:
        data = await run_in_threadpool(storage.read, doc.storage_key)
    except FileNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "File not found") from None
    disposition = "inline" if doc.content_type == "application/pdf" else "attachment"
    return Response(
        content=data,
        media_type=doc.content_type,
        headers={
            "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(doc.filename)}",
            "Content-Security-Policy": "sandbox",
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    request: Request,
    user: CurrentUser,
    session: SessionDep,
    settings: SettingsDep,
) -> Response:
    doc = await _owned_document(session, user, document_id)
    search: AsyncOpenSearch = request.app.state.opensearch
    await search.delete_by_query(
        index=f"{settings.opensearch_index},{settings.topics_index}",
        body={
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"document_id": str(doc.id)}},
                        {"term": {"owner_id": str(user.id)}},
                    ]
                }
            }
        },
        params={"refresh": "true", "conflicts": "proceed"},
    )
    storage: Storage = request.app.state.storage
    await run_in_threadpool(storage.delete, doc.storage_key)
    await session.delete(doc)
    await session.commit()
    logger.info("document %s deleted", document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
