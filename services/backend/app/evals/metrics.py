"""The evaluation metrics the admin dashboard tracks, offline (golden set) and online (live chats).

Only the catalogue exists so far: no scores are computed yet. The DeepEval metric each
slot will use is named here so the later work only has to fill in the values.

Online chats have no reference answer (DeepEval `expected_output`), so context recall,
context precision and answer correctness run offline only. Online uses reference-free
checks instead: contextual relevancy, and the no-answer rate (counted, no LLM judge).
"""

from dataclasses import dataclass
from typing import Literal

MetricKey = Literal[
    "context_recall",
    "context_precision",
    "contextual_relevancy",
    "no_answer_rate",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
]
Stage = Literal["retriever", "generator"]
EvalMode = Literal["offline", "online"]


@dataclass(frozen=True)
class MetricSpec:
    key: MetricKey
    label: str
    stage: Stage
    deepeval_metric: str | None  # None: computed without DeepEval
    description: str
    higher_is_better: bool = True


_ALL: tuple[MetricSpec, ...] = (
    MetricSpec(
        "context_recall",
        "Context recall",
        "retriever",
        "ContextualRecallMetric",
        "Share of the facts in the reference answer that the retrieved passages contain.",
    ),
    MetricSpec(
        "context_precision",
        "Context precision",
        "retriever",
        "ContextualPrecisionMetric",
        "Whether the relevant passages are ranked above the irrelevant ones.",
    ),
    MetricSpec(
        "contextual_relevancy",
        "Contextual relevancy",
        "retriever",
        "ContextualRelevancyMetric",
        "Share of the retrieved text that is relevant to the question. Needs no reference answer.",
    ),
    MetricSpec(
        "no_answer_rate",
        "No-answer rate",
        "retriever",
        None,
        "Share of chats where retrieval found nothing close enough and no answer was generated. "
        "Lower is better, unless the questions are outside the documents.",
        higher_is_better=False,
    ),
    MetricSpec(
        "faithfulness",
        "Faithfulness",
        "generator",
        "FaithfulnessMetric",
        "Share of the answer's claims that the retrieved passages support.",
    ),
    MetricSpec(
        "answer_relevancy",
        "Answer relevance",
        "generator",
        "AnswerRelevancyMetric",
        "Share of the answer's statements that address the question.",
    ),
    MetricSpec(
        "answer_correctness",
        "Answer correctness",
        "generator",
        "GEval (correctness criteria)",
        "How well the answer matches the reference answer, judged by an LLM.",
    ),
)

_BY_KEY: dict[MetricKey, MetricSpec] = {m.key: m for m in _ALL}

MODE_METRICS: dict[EvalMode, tuple[MetricSpec, ...]] = {
    # Golden set: reference answers exist, so every reference-based metric runs.
    "offline": tuple(
        _BY_KEY[k]
        for k in (
            "context_recall",
            "context_precision",
            "faithfulness",
            "answer_relevancy",
            "answer_correctness",
        )
    ),
    # Live chats: reference-free checks only. Chats stopped by the no-answer guard are
    # counted in the no-answer rate and not scored by the judges.
    "online": tuple(
        _BY_KEY[k]
        for k in ("contextual_relevancy", "no_answer_rate", "faithfulness", "answer_relevancy")
    ),
}
