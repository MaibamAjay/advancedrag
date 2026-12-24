"""SQLAlchemy models. Chunks are not stored here; they live in OpenSearch.

Enum-like columns are VARCHAR with CHECK constraints (not Postgres ENUM types),
so adding a value later is a one-line migration.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

SSO_PROVIDERS = ("google", "microsoft")
DOCUMENT_STATUSES = ("queued", "processing", "ready", "failed")
TOPIC_STATUSES = ("pending", "ready", "failed")
EVAL_MODES = ("offline", "online")
# stopped: out of budget or quota, or the evaluator restarted; it can be resumed.
EVAL_RUN_STATUSES = ("queued", "running", "succeeded", "stopped", "failed")
ACTIVE_EVAL_STATUSES = ("queued", "running")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    # Null for SSO-only users.
    password_hash: Mapped[str | None] = mapped_column(String(255))
    display_name: Mapped[str | None] = mapped_column(String(200))
    # Granted only with the `python -m app.admin` CLI, never through the API.
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    identities: Mapped[list["UserIdentity"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )


class UserIdentity(Base):
    """A linked SSO identity: the pair (provider, subject) identifies the person."""

    __tablename__ = "user_identities"
    __table_args__ = (
        UniqueConstraint("provider", "subject", name="uq_user_identities_provider_subject"),
        CheckConstraint(_in("provider", SSO_PROVIDERS), name="provider"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    provider: Mapped[str] = mapped_column(String(20))
    subject: Mapped[str] = mapped_column(String(255))
    # Microsoft `tid`, null for Google.
    tenant_id: Mapped[str | None] = mapped_column(String(64))
    email: Mapped[str | None] = mapped_column(String(320))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    user: Mapped[User] = relationship(back_populates="identities")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        # Re-uploads of the same file by the same user are detected.
        UniqueConstraint("owner_id", "sha256", name="uq_documents_owner_id_sha256"),
        CheckConstraint(_in("status", DOCUMENT_STATUSES), name="status"),
        CheckConstraint(_in("topic_status", TOPIC_STATUSES), name="topic_status"),
        Index("ix_documents_owner_id_created_at", "owner_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(127))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    storage_key: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default="queued", server_default="queued")
    error: Mapped[str | None] = mapped_column(Text)
    page_count: Mapped[int | None] = mapped_column(Integer)
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    # Sample questions for the topical guardrail; null: ingested before it existed.
    topic_status: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class EvalRun(Base):
    """One evaluation run. The `evaluator` service fills in progress, scores and summary."""

    __tablename__ = "eval_runs"
    __table_args__ = (
        CheckConstraint(_in("mode", EVAL_MODES), name="mode"),
        CheckConstraint(_in("status", EVAL_RUN_STATUSES), name="status"),
        Index("ix_eval_runs_mode_created_at", "mode", "created_at"),
        # One active run per mode: a second click cannot start a parallel run.
        Index(
            "uq_eval_runs_active_mode",
            "mode",
            unique=True,
            postgresql_where=text(_in("status", ACTIVE_EVAL_STATUSES)),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    mode: Mapped[str] = mapped_column(String(10))
    status: Mapped[str] = mapped_column(String(20), default="queued", server_default="queued")
    # None: the whole golden set. A list: only these categories.
    categories: Mapped[list[str] | None] = mapped_column(JSONB(none_as_null=True))
    # Null for imported runs, or when the admin was deleted.
    triggered_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    judge_model: Mapped[str | None] = mapped_column(String(100))
    max_calls: Mapped[int] = mapped_column(Integer)  # Gemini calls per execution (resume: again)
    cases_total: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    cases_done: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    chat_calls: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    judge_calls: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvalResult(Base):
    """One golden case in a run: the app's answer first, the scores once judged."""

    __tablename__ = "eval_results"
    __table_args__ = (UniqueConstraint("run_id", "case_id", name="uq_eval_results_run_id_case_id"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("eval_runs.id", ondelete="CASCADE"))
    case_id: Mapped[str] = mapped_column(String(50))
    category: Mapped[str] = mapped_column(String(30))
    answerable: Mapped[bool] = mapped_column(Boolean)
    response: Mapped[dict[str, Any]] = mapped_column(JSONB)  # the /api/chat response (debug)
    outcome: Mapped[str | None] = mapped_column(String(30))  # null until scored
    refused: Mapped[bool | None] = mapped_column(Boolean)
    hit: Mapped[bool | None] = mapped_column(Boolean)
    scores: Mapped[dict[str, float] | None] = mapped_column(JSONB(none_as_null=True))
    errors: Mapped[dict[str, str] | None] = mapped_column(JSONB(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
