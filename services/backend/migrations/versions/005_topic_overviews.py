"""Sample questions now come with an overview and unrelated questions: write them again.

Revision ID: 005
Revises: 004
Create Date: 2026-12-26
"""

from collections.abc import Sequence

from alembic import op

revision: str = "005"
down_revision: str | None = "004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Null: no topical guardrail until `python -m app.worker.topics` has run.
    op.execute("UPDATE documents SET topic_status = NULL WHERE topic_status = 'ready'")


def downgrade() -> None:
    pass  # the older check reads the same status and needs no data change
