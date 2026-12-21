"""Admin-only endpoints: the evaluation dashboard and offline evaluation runs.

The `evaluator` service runs offline evaluations (DeepEval, Celery queue `eval`). The API
only creates a run, enqueues it, and reads the results back. Online scores are still
placeholders.

Runs spend the Gemini free-tier quota, so every start is checked: the evaluator must be
running, one run at a time (also enforced by a unique index), and the evaluator's calls
today must be under EVAL_DAILY_CALL_CAP. Each run stops at EVAL_MAX_CALLS_PER_RUN.
"""

import logging
import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import AdminUser, SettingsDep
from app.config import ApiSettings
from app.db.models import EvalRun
from app.db.session import SessionDep
from app.evals.control import GoldenCategory, GoldenInfo, calls_today, read_golden
from app.evals.metrics import MODE_METRICS, EvalMode, MetricKey, Stage
from app.logs import request_id_var
from app.worker.queue import JobQueue

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

MODE_DESCRIPTIONS: dict[EvalMode, str] = {
    "offline": "Golden questions with reference answers (eval/golden.jsonl), run on demand.",
    "online": "A sample of live chats, scored after the answer is sent.",
}
HISTORY_RUNS = 30  # full-set runs on the trend charts
LISTED_RUNS = 10  # runs in the run list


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


class MetricSummary(BaseModel):
    mean: float | None
    n: int


class Fraction(BaseModel):
    count: int
    total: int


class RunSummary(BaseModel):
    """What the evaluator stores in `eval_runs.summary` (extra keys are ignored)."""

    hit_rate: float | None = None
    metrics: dict[str, MetricSummary] = {}
    correct_refusals: Fraction | None = None  # unanswerable cases answered "no answer"
    false_refusals: Fraction | None = None  # answerable cases answered "no answer"
    metric_errors: int = 0


class EvalRunInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    status: str
    categories: list[str] | None  # None: the whole golden set
    judge_model: str | None
    max_calls: int
    cases_total: int
    cases_done: int
    chat_calls: int
    judge_calls: int
    summary: RunSummary | None
    error: str | None
    imported: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class OfflineControl(BaseModel):
    """Everything the panel needs to start a run and show the quota."""

    available: bool  # the evaluator is running and has published the golden set
    categories: list[GoldenCategory]
    judge_calls_per_case: int
    judge_model: str | None
    max_calls_per_run: int
    daily_call_cap: int
    calls_today: int
    runs: list[EvalRunInfo]  # newest first


class EvaluationsResponse(BaseModel):
    library: str
    modes: list[ModeResult]
    offline: OfflineControl


class StartRunRequest(BaseModel):
    # None: the whole golden set (the only runs on the trend charts).
    categories: list[str] | None = Field(default=None, min_length=1)


def _summary(run: EvalRun) -> RunSummary | None:
    if run.summary is None:
        return None
    try:
        return RunSummary.model_validate(run.summary)
    except ValidationError:
        logger.warning("eval run %s has an unreadable summary", run.id)
        return None


def _run_info(run: EvalRun) -> EvalRunInfo:
    return EvalRunInfo(
        id=run.id,
        status=run.status,
        categories=run.categories,
        judge_model=run.judge_model,
        max_calls=run.max_calls,
        cases_total=run.cases_total,
        cases_done=run.cases_done,
        chat_calls=run.chat_calls,
        judge_calls=run.judge_calls,
        summary=_summary(run),
        error=run.error,
        imported=run.triggered_by is None,
        created_at=run.created_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
    )


def _offline_mode(full_runs: list[EvalRun]) -> ModeResult:
    """Scores and trend from finished whole-set runs (oldest first)."""
    summaries = [(run, _summary(run)) for run in full_runs]
    metrics = []
    for spec in MODE_METRICS["offline"]:
        history = []
        for run, summary in summaries:
            value = summary.metrics.get(spec.key) if summary else None
            if value is not None and value.mean is not None and run.finished_at is not None:
                history.append(ScorePoint(at=run.finished_at, score=value.mean))
        metrics.append(
            MetricResult(
                key=spec.key,
                label=spec.label,
                stage=spec.stage,
                deepeval_metric=spec.deepeval_metric,
                description=spec.description,
                higher_is_better=spec.higher_is_better,
                score=history[-1].score if history else None,
                measured_at=history[-1].at if history else None,
                history=history,
            )
        )
    latest = full_runs[-1] if full_runs else None
    return ModeResult(
        mode="offline",
        description=MODE_DESCRIPTIONS["offline"],
        enabled=True,
        last_run_at=latest.finished_at if latest else None,
        sample_count=latest.cases_done if latest else 0,
        metrics=metrics,
    )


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
async def evaluations(
    _: AdminUser, request: Request, session: SessionDep, settings: SettingsDep
) -> EvaluationsResponse:
    redis: Redis = request.app.state.redis
    golden = await read_golden(redis)
    runs = (
        await session.scalars(
            select(EvalRun)
            .where(EvalRun.mode == "offline")
            .order_by(EvalRun.created_at.desc())
            .limit(LISTED_RUNS)
        )
    ).all()
    full_runs = (
        await session.scalars(
            select(EvalRun)
            .where(
                EvalRun.mode == "offline",
                EvalRun.status == "succeeded",
                EvalRun.categories.is_(None),
            )
            .order_by(EvalRun.finished_at.desc())
            .limit(HISTORY_RUNS)
        )
    ).all()
    return EvaluationsResponse(
        library="DeepEval",
        modes=[_offline_mode(list(reversed(full_runs))), _placeholder("online")],
        offline=OfflineControl(
            available=golden is not None,
            categories=golden.categories if golden else [],
            judge_calls_per_case=golden.judge_calls_per_case if golden else 0,
            judge_model=golden.judge_model if golden else None,
            max_calls_per_run=settings.eval_max_calls_per_run,
            daily_call_cap=settings.eval_daily_call_cap,
            calls_today=await calls_today(redis),
            runs=[_run_info(r) for r in runs],
        ),
    )


async def _require_evaluator(redis: Redis) -> GoldenInfo:
    golden = await read_golden(redis)
    if golden is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The evaluator service is not running"
        )
    return golden


async def _require_quota(redis: Redis, settings: ApiSettings) -> None:
    used, cap = await calls_today(redis), settings.eval_daily_call_cap
    if used >= cap:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Today's evaluation budget is used up ({used} of {cap} Gemini calls). "
            "It resets at midnight Pacific time.",
        )


async def _commit_active(session: AsyncSession) -> None:
    try:
        await session.commit()
    except IntegrityError:  # uq_eval_runs_active_mode: another run is queued or running
        await session.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT, "An evaluation run is already in progress"
        ) from None


async def _enqueue(request: Request, session: AsyncSession, run: EvalRun) -> None:
    queue: JobQueue = request.app.state.job_queue
    try:
        await run_in_threadpool(queue.enqueue_eval, run.id, request_id_var.get())
    except Exception as exc:
        logger.error("could not enqueue eval run %s: %s", run.id, type(exc).__name__)
        run.status, run.error = "failed", "Could not start the run."
        await session.commit()
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Evaluation is unavailable right now"
        ) from None


@router.post("/evaluations/offline/runs", status_code=status.HTTP_202_ACCEPTED)
async def start_offline_run(
    body: StartRunRequest,
    user: AdminUser,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
) -> EvalRunInfo:
    redis: Redis = request.app.state.redis
    golden = await _require_evaluator(redis)
    known = {c.name for c in golden.categories}
    categories = sorted(set(body.categories)) if body.categories is not None else None
    if categories is not None:
        unknown = [c for c in categories if c not in known]
        if unknown:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"Unknown categories: {', '.join(unknown)}"
            )
        if set(categories) == known:
            categories = None  # every category is the whole set: it belongs on the charts
    await _require_quota(redis, settings)

    run = EvalRun(
        mode="offline",
        categories=categories,
        triggered_by=user.id,
        judge_model=golden.judge_model,
        max_calls=settings.eval_max_calls_per_run,
        cases_total=sum(
            c.cases for c in golden.categories if categories is None or c.name in categories
        ),
    )
    session.add(run)
    await _commit_active(session)
    await session.refresh(run)
    await _enqueue(request, session, run)
    logger.info("eval run %s queued (categories=%s)", run.id, categories or "all")
    return _run_info(run)


@router.post("/evaluations/offline/runs/{run_id}/resume", status_code=status.HTTP_202_ACCEPTED)
async def resume_offline_run(
    run_id: uuid.UUID,
    _: AdminUser,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
) -> EvalRunInfo:
    redis: Redis = request.app.state.redis
    await _require_evaluator(redis)
    run = await session.get(EvalRun, run_id)
    if run is None or run.mode != "offline":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    if run.status != "stopped":
        raise HTTPException(status.HTTP_409_CONFLICT, "Only a stopped run can be resumed")
    await _require_quota(redis, settings)

    run.status, run.error, run.finished_at = "queued", None, None
    await _commit_active(session)
    await session.refresh(run)
    await _enqueue(request, session, run)
    logger.info("eval run %s queued again (resume)", run.id)
    return _run_info(run)
