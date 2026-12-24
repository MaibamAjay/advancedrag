"""Whether a document's sample questions (topical guardrail) are written.

Revision ID: 004
Revises: 003
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "004"
down_revision: str | None = "003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Null: ingested before the topical guardrail existed.
    op.add_column("documents", sa.Column("topic_status", sa.String(length=20), nullable=True))
    op.create_check_constraint(
        op.f("ck_documents_topic_status"),
        "documents",
        "topic_status IN ('pending', 'ready', 'failed')",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_documents_topic_status"), "documents", type_="check")
    op.drop_column("documents", "topic_status")
