"""The evaluation metrics the admin dashboard tracks, offline (golden set) and online (live chats).

Only the catalogue exists so far: no scores are computed yet. The DeepEval metric each
slot will use is named here so the later work only has to fill in the values.
"""

from dataclasses import dataclass
from typing import Literal

MetricKey = Literal[
    "context_recall",
    "context_precision",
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
    deepeval_metric: str
    description: str


METRICS: tuple[MetricSpec, ...] = (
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
