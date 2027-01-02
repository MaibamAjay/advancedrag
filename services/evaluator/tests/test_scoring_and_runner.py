from pathlib import Path
from typing import Any

from evaluator.app_client import AppError
from evaluator.config import Settings
from evaluator.golden import Case
from evaluator.judge import Budget, DailyCounter, GeminiJudge
from evaluator.runner import run_offline
from evaluator.scoring import NO_ANSWER, score_case, summarize
from tests.conftest import FakeQuota, FakeRedis, FakeStore


class NoJudge(GeminiJudge):
    """Fails the test if a judge call happens."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(
            "none",
            "key",
            Budget(0, 60, DailyCounter(FakeRedis(), 0)),
            FakeQuota(),
            tmp_path,
            client=object(),
        )

    def _call(self, prompt: str) -> str:
        raise AssertionError("no judge call expected")


def case(case_id: str, answerable: bool, category: str = "unanswerable") -> Case:
    return Case(case_id, category, answerable, f"question {case_id}?", "reference", ())


def response(answer: str = NO_ANSWER, no_answer: bool = True) -> dict[str, Any]:
    return {"answer": answer, "no_answer": no_answer, "citations": [], "debug": None}


def test_unanswerable_cases_need_no_judge(tmp_path: Path) -> None:
    j = NoJudge(tmp_path)
    refused = score_case(case("n1", False), response(), j, 5)
    assert refused["outcome"] == "correct_refusal" and refused["scores"] == {}
    # The model itself replied with the no-answer text (citations stripped).
    by_model = score_case(case("n2", False), response(NO_ANSWER + " [1]", False), j, 5)
    assert by_model["outcome"] == "correct_refusal"
    answered = score_case(case("n3", False), response("Paris.", False), j, 5)
    assert answered["outcome"] == "answered_unanswerable" and answered["refused"] is False


def test_refused_answerable_case_scores_zero_without_judge(tmp_path: Path) -> None:
    record = score_case(case("a1", True, "fact"), response(), NoJudge(tmp_path), 5)
    assert record["outcome"] == "false_refusal" and record["hit"] is False
    assert record["scores"] == {"answer_relevancy": 0.0, "answer_correctness": 0.0}


def test_summarize() -> None:
    records = [
        {"category": "fact", "answerable": True, "refused": False, "hit": True,
         "scores": {"answer_correctness": 1.0, "faithfulness": 1.0}, "errors": {}},
        {"category": "fact", "answerable": True, "refused": True, "hit": False,
         "scores": {"answer_correctness": 0.0}, "errors": {"context_recall": "bad json"}},
        {"category": "unanswerable", "answerable": False, "refused": True, "hit": None,
         "scores": {}, "errors": {}},
    ]  # fmt: skip
    s = summarize(records)
    assert s["hit_rate"] == 0.5
    assert s["metrics"]["answer_correctness"] == {"mean": 0.5, "n": 2}
    assert s["metrics"]["context_recall"] == {"mean": None, "n": 0}
    assert s["correct_refusals"] == {"count": 1, "total": 1}
    assert s["false_refusals"] == {"count": 1, "total": 2}
    assert s["metric_errors"] == 1
    assert s["by_category"]["fact"]["cases"] == 2


class FakeApp:
    def __init__(self, fail_after: int | None = None, status: int = 502) -> None:
        self.asked: list[str] = []
        self.fail_after, self.status = fail_after, status
        self.closed = False

    def sign_in(self, email: str, password: str) -> None:
        pass

    def ensure_documents(self, folder: Path, names: tuple[str, ...]) -> None:
        pass

    def ask(self, question: str) -> dict[str, Any]:
        if self.fail_after is not None and len(self.asked) >= self.fail_after:
            raise AppError(self.status, "The language model is unavailable")
        self.asked.append(question)
        return response()

    def close(self) -> None:
        self.closed = True


def run(settings: Settings, store: FakeStore, run_id: Any, app: FakeApp, tmp_path: Path) -> str:
    return run_offline(
        run_id,
        settings,
        store,
        FakeRedis(),
        app=app,
        judge=NoJudge(tmp_path),  # type: ignore[arg-type]
    )


def test_run_scores_cases_and_resumes_after_a_stop(settings: Settings, tmp_path: Path) -> None:
    store = FakeStore()
    run_id = store.add_run(categories=["unanswerable"])

    # The app's Gemini call fails after two answers: the run stops, keeping them.
    app = FakeApp(fail_after=2)
    assert run(settings, store, run_id, app, tmp_path) == "stopped"
    stopped = store.runs[run_id]
    assert stopped["cases_done"] == 2 and "quota" in stopped["error"]
    assert stopped["summary"]["correct_refusals"] == {"count": 2, "total": 2}
    assert app.closed

    # Resume: only the two remaining cases are asked.
    store.runs[run_id]["status"] = "queued"
    app = FakeApp()
    assert run(settings, store, run_id, app, tmp_path) == "succeeded"
    assert len(app.asked) == 2
    done = store.runs[run_id]
    assert done["cases_done"] == 4 and done["error"] is None
    assert done["summary"]["correct_refusals"] == {"count": 4, "total": 4}
    # No-answer replies skip the app's model and are not counted; the failed call is.
    assert done["chat_calls"] == 1


def test_run_stops_at_the_apps_daily_limit(settings: Settings, tmp_path: Path) -> None:
    store = FakeStore()
    run_id = store.add_run(categories=["unanswerable"])
    app = FakeApp(fail_after=1, status=429)
    assert run(settings, store, run_id, app, tmp_path) == "stopped"
    stopped = store.runs[run_id]
    assert stopped["cases_done"] == 1 and "daily limit" in stopped["error"]
    assert stopped["chat_calls"] == 0


def test_run_fails_without_the_gemini_key(settings: Settings, tmp_path: Path) -> None:
    store = FakeStore()
    run_id = store.add_run()
    no_key = settings.model_copy(update={"gemini_api_key": None})
    assert run(no_key, store, run_id, FakeApp(), tmp_path) == "failed"
    assert store.runs[run_id]["error"] == "GEMINI_API_KEY is not set for the evaluator."


def test_only_queued_runs_execute(settings: Settings, tmp_path: Path) -> None:
    store = FakeStore()
    run_id = store.add_run(status="succeeded")
    app = FakeApp()
    assert run(settings, store, run_id, app, tmp_path) == "succeeded"
    assert app.asked == []
