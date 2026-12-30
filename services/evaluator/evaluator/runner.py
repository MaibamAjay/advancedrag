"""One offline run: ask the app every selected golden case, judge it, store as we go.

Every case is saved as soon as it is answered and again once it is scored, so a run that
stops (budget, daily cap, quota, restart) resumes where it left off: answered cases are
not asked again, and judge replies come from the cache.
"""

import logging
import uuid
from typing import Any

from redis import Redis

from evaluator.app_client import AppClient, AppError
from evaluator.config import Settings
from evaluator.golden import DOCUMENTS, load_cases, select
from evaluator.judge import Budget, DailyCounter, GeminiJudge, StopRun
from evaluator.quota import AppQuota
from evaluator.scoring import score_case, summarize
from evaluator.store import Store

logger = logging.getLogger(__name__)

APP_LIMIT = "The app's daily limit of Gemini calls was reached. Resume tomorrow."
APP_LLM_FAILED = "The app's Gemini call failed (quota?). Resume later."


def run_offline(
    run_id: uuid.UUID,
    settings: Settings,
    store: Store,
    redis: Redis,
    *,
    app: AppClient | None = None,
    judge: GeminiJudge | None = None,
) -> str:
    """Execute a queued run; returns its final status."""
    run = store.get_run(run_id)
    if run is None or run["status"] != "queued":
        logger.warning("eval run %s is not queued (%s); skipped", run_id, run and run["status"])
        return run["status"] if run else "missing"
    problem = settings.run_problem()
    if problem:
        store.finish(run_id, "failed", None, problem)
        return "failed"

    cases = select(load_cases(settings.golden_path), run["categories"])
    if not store.start(run_id, settings.judge_model, len(cases)):
        return "skipped"
    existing = store.results(run_id)
    done = sum(1 for r in existing.values() if r["outcome"])
    budget = Budget(
        run["max_calls"], settings.eval_rpm, DailyCounter(redis, settings.eval_daily_call_cap)
    )
    assert settings.gemini_api_key is not None and settings.eval_user_password is not None
    judge = judge or GeminiJudge(
        settings.judge_model,
        settings.gemini_api_key.get_secret_value(),
        budget,
        AppQuota(redis, settings),
        settings.eval_cache_dir / "judge",
    )
    app = app or AppClient(settings.app_url)

    def save_progress() -> None:
        store.progress(
            run_id,
            done,
            run["chat_calls"] + budget.calls["chat"],
            run["judge_calls"] + budget.calls["judge"],
        )

    logger.info("eval run %s started: %d cases, %d already scored", run_id, len(cases), done)
    stopped: str | None = None
    try:
        app.sign_in(settings.eval_user_email, settings.eval_user_password.get_secret_value())
        app.ensure_documents(settings.eval_data_dir, DOCUMENTS)
        for case in cases:
            row = existing.get(case.id)
            if row and row["outcome"]:
                continue
            response: dict[str, Any]
            if row:
                response = row["response"]
            else:
                budget.take("chat")
                try:
                    response = app.ask(case.question)
                except AppError as exc:
                    if exc.status == 502:  # the app's Gemini call failed: most likely quota
                        raise StopRun(APP_LLM_FAILED) from None
                    if exc.status == 429:  # AppClient waits for the shorter limits
                        budget.refund("chat")
                        raise StopRun(APP_LIMIT) from None
                    raise
                if response["no_answer"]:
                    budget.refund("chat")
                store.save_answer(run_id, case, response)
            store.save_score(run_id, score_case(case, response, judge, settings.eval_k))
            done += 1
            save_progress()
    except StopRun as exc:
        stopped = str(exc)
        logger.info("eval run %s stopped: %s", run_id, stopped)
    except Exception as exc:
        logger.exception("eval run %s failed", run_id)
        save_progress()
        store.finish(
            run_id,
            "failed",
            summarize(store.scored_records(run_id)),
            f"{type(exc).__name__}: {exc}"[:500],
        )
        return "failed"
    finally:
        app.close()

    save_progress()
    status = "stopped" if stopped else "succeeded"
    store.finish(run_id, status, summarize(store.scored_records(run_id)), stopped)
    logger.info(
        "eval run %s %s: %d Gemini calls (answers %d, judge %d), %d judge cache hits",
        run_id,
        status,
        budget.total,
        budget.calls["chat"],
        budget.calls["judge"],
        judge.cache_hits,
    )
    return status
