"""eval_runs and eval_results in Postgres (the backend's Alembic migration 003 owns them)."""

import json
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, create_engine, text

from evaluator.golden import Case


def make_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True, pool_size=2, max_overflow=0)


def _json(value: Any) -> str | None:
    return None if value is None else json.dumps(value)


class Store:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def get_run(self, run_id: uuid.UUID) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                text("SELECT * FROM eval_runs WHERE id = :id"), {"id": run_id}
            ).mappings()
            found = row.first()
        return dict(found) if found else None

    def start(self, run_id: uuid.UUID, judge_model: str, cases_total: int) -> bool:
        """queued -> running; False if the run was not queued (e.g. a duplicate message)."""
        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    "UPDATE eval_runs SET status = 'running', error = NULL, "
                    "judge_model = :judge_model, cases_total = :cases_total, "
                    "started_at = COALESCE(started_at, now()) "
                    "WHERE id = :id AND status = 'queued' RETURNING id"
                ),
                {"id": run_id, "judge_model": judge_model, "cases_total": cases_total},
            ).first()
        return row is not None

    def results(self, run_id: uuid.UUID) -> dict[str, dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                text("SELECT case_id, response, outcome FROM eval_results WHERE run_id = :id"),
                {"id": run_id},
            ).mappings()
            return {r["case_id"]: dict(r) for r in rows}

    def save_answer(self, run_id: uuid.UUID, case: Case, response: dict[str, Any]) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO eval_results "
                    "(id, run_id, case_id, category, answerable, response) "
                    "VALUES (:id, :run_id, :case_id, :category, :answerable, "
                    "CAST(:response AS jsonb)) "
                    "ON CONFLICT (run_id, case_id) DO UPDATE SET response = EXCLUDED.response"
                ),
                {
                    "id": uuid.uuid4(),
                    "run_id": run_id,
                    "case_id": case.id,
                    "category": case.category,
                    "answerable": case.answerable,
                    "response": json.dumps(response),
                },
            )

    def save_score(self, run_id: uuid.UUID, record: dict[str, Any]) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE eval_results SET outcome = :outcome, refused = :refused, hit = :hit, "
                    "scores = CAST(:scores AS jsonb), errors = CAST(:errors AS jsonb), "
                    "scored_at = now() WHERE run_id = :run_id AND case_id = :case_id"
                ),
                {
                    "run_id": run_id,
                    "case_id": record["case_id"],
                    "outcome": record["outcome"],
                    "refused": record["refused"],
                    "hit": record["hit"],
                    "scores": _json(record["scores"]),
                    "errors": _json(record["errors"] or None),
                },
            )

    def progress(
        self, run_id: uuid.UUID, cases_done: int, chat_calls: int, judge_calls: int
    ) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE eval_runs SET cases_done = :done, chat_calls = :chat, "
                    "judge_calls = :judge WHERE id = :id"
                ),
                {"id": run_id, "done": cases_done, "chat": chat_calls, "judge": judge_calls},
            )

    def scored_records(self, run_id: uuid.UUID) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT case_id, category, answerable, outcome, refused, hit, scores, errors "
                    "FROM eval_results WHERE run_id = :id AND outcome IS NOT NULL"
                ),
                {"id": run_id},
            ).mappings()
            return [
                {**dict(r), "scores": r["scores"] or {}, "errors": r["errors"] or {}} for r in rows
            ]

    def finish(
        self, run_id: uuid.UUID, status: str, summary: dict[str, Any] | None, error: str | None
    ) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE eval_runs SET status = :status, summary = CAST(:summary AS jsonb), "
                    "error = :error, finished_at = now() WHERE id = :id"
                ),
                {"id": run_id, "status": status, "summary": _json(summary), "error": error},
            )

    def stop_interrupted(self) -> int:
        """At startup: runs left `running` by a restart become `stopped`, so they can resume."""
        with self.engine.begin() as conn:
            result = conn.execute(
                text(
                    "UPDATE eval_runs SET status = 'stopped', finished_at = now(), "
                    "error = 'The evaluator restarted during the run. Resume it.' "
                    "WHERE status = 'running'"
                )
            )
            return result.rowcount

    def import_run(
        self,
        *,
        categories: list[str] | None,
        judge_model: str | None,
        max_calls: int,
        chat_calls: int,
        judge_calls: int,
        finished_at: datetime,
        summary: dict[str, Any],
        status: str,
        error: str | None,
        rows: list[tuple[Case, dict[str, Any], dict[str, Any] | None]],
    ) -> uuid.UUID:
        """One finished run from a results file (no `triggered_by`: shown as imported)."""
        run_id = uuid.uuid4()
        scored = [r for r in rows if r[2] is not None]
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO eval_runs (id, mode, status, categories, judge_model, max_calls, "
                    "cases_total, cases_done, chat_calls, judge_calls, summary, error, "
                    "created_at, started_at, finished_at) VALUES (:id, 'offline', :status, "
                    "CAST(:categories AS jsonb), :judge_model, :max_calls, :total, :done, "
                    ":chat, :judge, CAST(:summary AS jsonb), :error, :finished, NULL, "
                    ":finished)"
                ),
                {
                    "id": run_id,
                    "status": status,
                    "categories": _json(categories),
                    "judge_model": judge_model,
                    "max_calls": max_calls,
                    "total": len(rows),
                    "done": len(scored),
                    "chat": chat_calls,
                    "judge": judge_calls,
                    "summary": json.dumps(summary),
                    "error": error,
                    "finished": finished_at,
                },
            )
        for case, response, record in rows:
            self.save_answer(run_id, case, response)
            if record is not None:
                self.save_score(run_id, record)
        return run_id
