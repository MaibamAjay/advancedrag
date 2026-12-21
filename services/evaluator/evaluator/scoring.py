"""Score one golden case with DeepEval, and summarize a run.

Answerable cases: context recall and precision (retrieved chunks vs reference answer),
faithfulness, answer relevance and answer correctness (GEval). An answerable case that
got the no-answer reply scores 0 for relevance and correctness without a judge call.
Unanswerable cases use no judge: they pass when the answer is the no-answer reply.
"""

import re
from collections import defaultdict
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evaluator.golden import Case, Source
from evaluator.judge import GeminiJudge, StopRun

NO_ANSWER = "I couldn't find information about this in your documents."  # app.rag.generation
CITATIONS = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
# Keys of app.evals.metrics MODE_METRICS["offline"].
METRICS = (
    "context_recall",
    "context_precision",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
)
# recall 1, precision 1, faithfulness 3, relevance 2, correctness 1 (reasons are off).
JUDGE_CALLS_PER_CASE = 8
CORRECTNESS_STEPS = [
    "Check whether any fact in 'actual output' contradicts a fact in 'expected output'.",
    "Penalize heavily when facts in 'expected output' that answer the question are missing.",
    "Extra details are fine if they do not contradict 'expected output'.",
    "When 'expected output' says the documents do not state something, 'actual output' "
    "must not invent it.",
]


def make_metrics(judge: GeminiJudge) -> dict[str, Any]:
    common: dict[str, Any] = {
        "model": judge,
        "include_reason": False,  # one call less per metric
        "async_mode": False,  # one call at a time
        "eval_mode": "llm",
    }
    return {
        "context_recall": ContextualRecallMetric(**common),
        "context_precision": ContextualPrecisionMetric(**common),
        "faithfulness": FaithfulnessMetric(**common),
        "answer_relevancy": AnswerRelevancyMetric(**common),
        "answer_correctness": GEval(
            name="Answer correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=CORRECTNESS_STEPS,  # given: no extra call to write them
            model=judge,
            async_mode=False,
        ),
    }


def is_hit(chunk: dict[str, Any], source: Source) -> bool:
    """The chunk is from the expected document and covers the expected page."""
    if chunk["filename"] != source.document:
        return False
    if source.page is None:
        return True
    start, end = chunk["page_from"], chunk["page_to"]
    return start is not None and start <= source.page <= (end or start)


def score_case(case: Case, response: dict[str, Any], judge: GeminiJudge, k: int) -> dict[str, Any]:
    chunks = response.get("debug") or []
    answer = CITATIONS.sub("", response["answer"]).strip()
    refused = bool(response["no_answer"]) or answer == NO_ANSWER
    record: dict[str, Any] = {
        "case_id": case.id,
        "category": case.category,
        "answerable": case.answerable,
        "refused": refused,
        "hit": None,
        "scores": {},
        "errors": {},
    }
    if not case.answerable:
        record["outcome"] = "correct_refusal" if refused else "answered_unanswerable"
        return record

    top = chunks[:k]
    record["hit"] = any(is_hit(c, s) for s in case.expected_sources for c in top)
    test = LLMTestCase(
        input=case.question,
        actual_output=answer,
        expected_output=case.expected_output,
        retrieval_context=[c["text"] for c in chunks] or None,
    )
    plan = ["context_recall", "context_precision"] if chunks else []
    if refused:
        record["outcome"] = "false_refusal"
        record["scores"].update(answer_relevancy=0.0, answer_correctness=0.0)
    else:
        record["outcome"] = "answered"
        plan += (["faithfulness"] if chunks else []) + ["answer_relevancy", "answer_correctness"]

    metrics = make_metrics(judge)
    for key in plan:
        try:
            metrics[key].measure(test, _show_indicator=False)
            record["scores"][key] = round(float(metrics[key].score), 4)
        except StopRun:
            raise
        except Exception as exc:  # one metric failing must not stop the run
            if judge.stopped:
                raise StopRun(judge.stopped) from None
            record["errors"][key] = f"{type(exc).__name__}: {exc}"[:300]
    return record


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The run summary stored in eval_runs.summary (read by the API's RunSummary)."""
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    hits = [r["hit"] for r in answerable if r["hit"] is not None]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_category[r["category"]].append(r)

    def metric_means(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out = {}
        for m in METRICS:
            values = [r["scores"][m] for r in rows if m in (r["scores"] or {})]
            out[m] = {"mean": _mean(values), "n": len(values)}
        return out

    return {
        "cases": len(records),
        "hit_rate": _mean([float(h) for h in hits]),
        "metrics": metric_means(records),
        "correct_refusals": {
            "count": sum(r["refused"] for r in unanswerable),
            "total": len(unanswerable),
        },
        "false_refusals": {
            "count": sum(r["refused"] for r in answerable),
            "total": len(answerable),
        },
        "metric_errors": sum(len(r["errors"] or {}) for r in records),
        "by_category": {
            name: {"cases": len(rows), "metrics": metric_means(rows)}
            for name, rows in by_category.items()
        },
    }
