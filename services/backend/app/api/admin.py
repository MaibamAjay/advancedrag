"""Admin-only endpoints: the evaluation dashboard.

Scores are placeholders for now (null): DeepEval runs are added step by step later.
"""

from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel

from app.auth.deps import AdminUser
from app.evals.metrics import MODE_METRICS, EvalMode, MetricKey, Stage

router = APIRouter(prefix="/admin", tags=["admin"])

MODE_DESCRIPTIONS: dict[EvalMode, str] = {
    "offline": "Golden questions with reference answers (eval/questions.jsonl), run on demand.",
    "online": "A sample of live chats, scored after the answer is sent.",
}


class ScorePoint(BaseModel):
    at: datetime
    score: float


class MetricResult(BaseModel):
    key: MetricKey
    label: str
    stage: Stage
    deepeval_metric: str | None
    description: str
    higher_is_better: bool
    score: float | None
    measured_at: datetime | None
    history: list[ScorePoint]  # oldest first, for the trend chart


class ModeResult(BaseModel):
    mode: EvalMode
    description: str
    enabled: bool
    last_run_at: datetime | None
    sample_count: int
    metrics: list[MetricResult]


class EvaluationsResponse(BaseModel):
    library: str
    modes: list[ModeResult]


def _placeholder(mode: EvalMode) -> ModeResult:
    return ModeResult(
        mode=mode,
        description=MODE_DESCRIPTIONS[mode],
        enabled=False,
        last_run_at=None,
        sample_count=0,
        metrics=[
            MetricResult(
                key=m.key,
                label=m.label,
                stage=m.stage,
                deepeval_metric=m.deepeval_metric,
                description=m.description,
                higher_is_better=m.higher_is_better,
                score=None,
                measured_at=None,
                history=[],
            )
            for m in MODE_METRICS[mode]
        ],
    )


@router.get("/evaluations")
async def evaluations(_: AdminUser) -> EvaluationsResponse:
    return EvaluationsResponse(
        library="DeepEval", modes=[_placeholder("offline"), _placeholder("online")]
    )
