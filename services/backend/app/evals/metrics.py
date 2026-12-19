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
        "Reference-answer facts found in the retrieved passages.",
    ),
    MetricSpec(
        "context_precision",
        "Context precision",
        "retriever",
        "ContextualPrecisionMetric",
        "Relevant passages ranked above irrelevant ones.",
    ),
    MetricSpec(
        "contextual_relevancy",
        "Contextual relevancy",
        "retriever",
        "ContextualRelevancyMetric",
        "Retrieved text relevant to the question.",
    ),
    MetricSpec(
        "no_answer_rate",
        "No-answer rate",
        "retriever",
        None,
        "Chats with no close passage, so no answer. Lower is better.",
        higher_is_better=False,
    ),
    MetricSpec(
        "faithfulness",
        "Faithfulness",
        "generator",
        "FaithfulnessMetric",
        "Answer claims supported by the retrieved passages.",
    ),
    MetricSpec(
        "answer_relevancy",
        "Answer relevance",
        "generator",
        "AnswerRelevancyMetric",
        "Answer statements that address the question.",
    ),
    MetricSpec(
        "answer_correctness",
        "Answer correctness",
        "generator",
        "GEval (correctness criteria)",
        "Match with the reference answer, judged by an LLM.",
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
