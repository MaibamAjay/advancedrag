"""Evaluation runs and their per-case results (written by the `evaluator` service).

Revision ID: 003
Revises: 002
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "003"
down_revision: str | None = "002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "eval_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("mode", sa.String(length=10), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="queued", nullable=False),
        sa.Column("categories", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("triggered_by", sa.Uuid(), nullable=True),
        sa.Column("judge_model", sa.String(length=100), nullable=True),
        sa.Column("max_calls", sa.Integer(), nullable=False),
        sa.Column("cases_total", sa.Integer(), server_default="0", nullable=False),
        sa.Column("cases_done", sa.Integer(), server_default="0", nullable=False),
        sa.Column("chat_calls", sa.Integer(), server_default="0", nullable=False),
        sa.Column("judge_calls", sa.Integer(), server_default="0", nullable=False),
        sa.Column("summary", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("mode IN ('offline', 'online')", name=op.f("ck_eval_runs_mode")),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'stopped', 'failed')",
            name=op.f("ck_eval_runs_status"),
        ),
        sa.ForeignKeyConstraint(
            ["triggered_by"],
            ["users.id"],
            name=op.f("fk_eval_runs_triggered_by_users"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_eval_runs")),
    )
    op.create_index("ix_eval_runs_mode_created_at", "eval_runs", ["mode", "created_at"])
    op.create_index(
        "uq_eval_runs_active_mode",
        "eval_runs",
        ["mode"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.create_table(
        "eval_results",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("case_id", sa.String(length=50), nullable=False),
        sa.Column("category", sa.String(length=30), nullable=False),
        sa.Column("answerable", sa.Boolean(), nullable=False),
        sa.Column("response", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("outcome", sa.String(length=30), nullable=True),
        sa.Column("refused", sa.Boolean(), nullable=True),
        sa.Column("hit", sa.Boolean(), nullable=True),
        sa.Column("scores", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("errors", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("scored_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["eval_runs.id"],
            name=op.f("fk_eval_results_run_id_eval_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_eval_results")),
        sa.UniqueConstraint("run_id", "case_id", name="uq_eval_results_run_id_case_id"),
    )


def downgrade() -> None:
    op.drop_table("eval_results")
    op.drop_index("uq_eval_runs_active_mode", table_name="eval_runs")
    op.drop_index("ix_eval_runs_mode_created_at", table_name="eval_runs")
    op.drop_table("eval_runs")
