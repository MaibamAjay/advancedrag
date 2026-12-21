"""The golden set (eval/golden.jsonl): load, select by category, describe for the API."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Uploaded for the eval user before a run; golden answers come from these two.
DOCUMENTS = ("sample.pdf", "distractor.md")


@dataclass(frozen=True)
class Source:
    document: str
    page: int | None


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    answerable: bool
    question: str
    expected_output: str
    expected_sources: tuple[Source, ...]


def load_cases(path: Path) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cases.append(
            Case(
                id=row["id"],
                category=row["category"],
                answerable=row["answerable"],
                question=row["question"],
                expected_output=row["expected_output"],
                expected_sources=tuple(
                    Source(s["document"], s["page"]) for s in row["expected_sources"]
                ),
            )
        )
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case ids")
    return cases


def select(cases: list[Case], categories: list[str] | None) -> list[Case]:
    return cases if categories is None else [c for c in cases if c.category in categories]


def golden_info(cases: list[Case], judge_calls_per_case: int, judge_model: str) -> dict[str, Any]:
    """Categories in file order, with case counts: what the panel needs for its estimate."""
    categories: dict[str, dict[str, Any]] = {}
    for case in cases:
        entry = categories.setdefault(
            case.category, {"name": case.category, "cases": 0, "answerable": 0}
        )
        entry["cases"] += 1
        entry["answerable"] += case.answerable
    return {
        "categories": list(categories.values()),
        "judge_calls_per_case": judge_calls_per_case,
        "judge_model": judge_model or None,
    }
