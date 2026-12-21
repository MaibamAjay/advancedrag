"""Import a results file of the earlier eval/run_offline_eval.py script as a finished run.

    docker compose exec evaluator python -m evaluator.import_results \
        /data/eval/results/offline-20261221-134434.jsonl

Costs no Gemini calls. The run shows on the admin panel as "imported". The summary file
next to it (`.summary.json`) gives the judge model and the call counts when present.
The start time is unknown (the file name is in the host's local time, which the container
does not know), so only the finish time (the file's modification time) is recorded.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluator.config import get_settings
from evaluator.golden import load_cases
from evaluator.resources import get_store
from evaluator.scoring import summarize

STATUS_OF_OUTCOME = {"answered", "false_refusal", "correct_refusal", "answered_unanswerable"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluator.import_results")
    parser.add_argument("results", type=Path)
    args = parser.parse_args(argv)

    settings = get_settings()
    cases = {c.id: c for c in load_cases(settings.golden_path)}
    answers: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for line in args.results.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] not in cases:
            raise SystemExit(f"case {row['id']!r} is not in {settings.golden_path}")
        if row["type"] == "answer":
            answers[row["id"]] = row["response"]
        elif row["outcome"] in STATUS_OF_OUTCOME:
            records[row["id"]] = {
                "case_id": row["id"],
                "category": row["category"],
                "answerable": row["answerable"],
                "outcome": row["outcome"],
                "refused": row["refused"],
                "hit": row.get("hit"),
                "scores": row["scores"],
                "errors": row["errors"],
            }
    if not answers:
        raise SystemExit("no answers in the file")

    summary_file = args.results.with_suffix(".summary.json")
    extra = json.loads(summary_file.read_text("utf-8")) if summary_file.exists() else {}
    calls = extra.get("gemini_calls", {})
    finished = datetime.fromtimestamp(
        (summary_file if summary_file.exists() else args.results).stat().st_mtime, UTC
    )
    covered = {cases[i].category for i in answers}
    every = {c.category for c in cases.values()}
    whole_set = set(answers) == set(cases)
    stopped = extra.get("stopped")

    run_id = get_store().import_run(
        categories=None if whole_set else sorted(covered & every),
        judge_model=extra.get("judge_model"),
        max_calls=300,
        chat_calls=calls.get("chat", 0),
        judge_calls=calls.get("judge", 0),
        finished_at=finished,
        summary=summarize(list(records.values())),
        status="stopped" if stopped or len(records) < len(answers) else "succeeded",
        error=stopped,
        rows=[(cases[i], answers[i], records.get(i)) for i in answers],
    )
    print(f"imported run {run_id}: {len(answers)} answers, {len(records)} scored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
