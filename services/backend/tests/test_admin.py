"""Admin flag, the grant CLI, the evaluation dashboard and offline runs (Postgres + Redis)."""

import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from redis import Redis
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.admin import main as admin_cli
from app.db.models import EvalRun
from app.evals.control import GOLDEN_KEY, calls_key
from tests.conftest import TEST_DATABASE_URL, FakeJobQueue

PASSWORD = "correct horse battery"


def sign_in(client: TestClient, email: str) -> None:
    assert (
        client.post("/api/auth/register", json={"email": email, "password": PASSWORD}).status_code
        == 201
    )
    assert (
        client.post("/api/auth/login", json={"email": email, "password": PASSWORD}).status_code
        == 200
    )


def test_new_users_are_not_admins(client: TestClient) -> None:
    sign_in(client, "dave@example.org")
    assert client.get("/api/auth/me").json()["is_admin"] is False
    response = client.get("/api/admin/evaluations")
    assert response.status_code == 403
    assert response.json()["code"] == "forbidden"


def test_evaluations_require_sign_in(client: TestClient) -> None:
    assert client.get("/api/admin/evaluations").status_code == 401


def test_granted_admin_sees_empty_dashboard(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    sign_in(client, "erin@example.org")
    admin_cli(["grant", "ERIN@example.org"])
    assert "erin@example.org: admin=yes" in capsys.readouterr().out
    assert client.get("/api/auth/me").json()["is_admin"] is True

    response = client.get("/api/admin/evaluations")
    assert response.status_code == 200
    body = response.json()
    assert body["library"] == "DeepEval"
    assert [m["mode"] for m in body["modes"]] == ["offline", "online"]
    keys = {mode["mode"]: [m["key"] for m in mode["metrics"]] for mode in body["modes"]}
    assert keys["offline"] == [
        "context_recall",
        "context_precision",
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
    ]
    # Live chats have no reference answer: only reference-free checks online.
    assert keys["online"] == [
        "contextual_relevancy",
        "no_answer_rate",
        "faithfulness",
        "answer_relevancy",
    ]
    # Offline runs exist (none yet); online scoring is still a placeholder.
    assert [mode["enabled"] for mode in body["modes"]] == [True, False]
    for mode in body["modes"]:
        assert all(m["score"] is None and m["history"] == [] for m in mode["metrics"])
    # The evaluator has not published the golden set: no run can start.
    assert body["offline"]["available"] is False
    assert body["offline"]["runs"] == []
    assert body["offline"]["max_calls_per_run"] == 300
    assert body["offline"]["daily_call_cap"] == 350
    online = {m["key"]: m for m in body["modes"][1]["metrics"]}
    assert online["no_answer_rate"]["higher_is_better"] is False
    assert online["faithfulness"]["higher_is_better"] is True

    admin_cli(["list"])
    assert capsys.readouterr().out.strip() == "erin@example.org"
    admin_cli(["revoke", "erin@example.org"])
    assert client.get("/api/admin/evaluations").status_code == 403


def test_grant_unknown_email_fails(migrated_db: str) -> None:
    with pytest.raises(SystemExit, match="No user"):
        admin_cli(["grant", "nobody@example.org"])


# --- offline runs -------------------------------------------------------------------

GOLDEN = {
    "categories": [
        {"name": "fact", "cases": 10, "answerable": 10},
        {"name": "multi_hop", "cases": 3, "answerable": 3},
        {"name": "unanswerable", "cases": 4, "answerable": 0},
    ],
    "judge_calls_per_case": 8,
    "judge_model": "gemini-test",
}


@pytest.fixture
def redis_sync() -> Redis:
    return Redis.from_url(os.environ["REDIS_URL"])


@pytest.fixture
def admin(client: TestClient) -> TestClient:
    sign_in(client, "erin@example.org")
    admin_cli(["grant", "erin@example.org"])
    return client


@pytest.fixture
def evaluator_up(client: TestClient, redis_sync: Redis) -> None:
    """The evaluator's golden set in Redis (after `client` has emptied Redis)."""
    redis_sync.set(GOLDEN_KEY, json.dumps(GOLDEN))


def add_run(**values: Any) -> uuid.UUID:
    engine = create_engine(TEST_DATABASE_URL)
    try:
        with Session(engine) as session:
            run = EvalRun(mode="offline", max_calls=300, **values)
            session.add(run)
            session.commit()
            return run.id
    finally:
        engine.dispose()


def summary(correctness: float) -> dict[str, Any]:
    return {
        "hit_rate": 0.97,
        "metrics": {
            "answer_correctness": {"mean": correctness, "n": 29},
            "faithfulness": {"mean": 1.0, "n": 23},
        },
        "correct_refusals": {"count": 4, "total": 4},
        "false_refusals": {"count": 6, "total": 29},
        "metric_errors": 1,
    }


def test_runs_need_the_evaluator(admin: TestClient, job_queue: FakeJobQueue) -> None:
    response = admin.post("/api/admin/evaluations/offline/runs", json={})
    assert response.status_code == 503
    assert job_queue.eval_runs == []


@pytest.mark.usefixtures("evaluator_up")
def test_start_run_queues_one_run_at_a_time(admin: TestClient, job_queue: FakeJobQueue) -> None:
    response = admin.post("/api/admin/evaluations/offline/runs", json={})
    assert response.status_code == 202
    run = response.json()
    assert run["status"] == "queued" and run["categories"] is None
    assert run["cases_total"] == 17 and run["max_calls"] == 300
    assert run["judge_model"] == "gemini-test" and run["imported"] is False
    assert job_queue.eval_runs == [uuid.UUID(run["id"])]

    second = admin.post("/api/admin/evaluations/offline/runs", json={"categories": ["fact"]})
    assert second.status_code == 409
    assert len(job_queue.eval_runs) == 1

    body = admin.get("/api/admin/evaluations").json()["offline"]
    assert body["available"] is True
    assert [c["name"] for c in body["categories"]] == ["fact", "multi_hop", "unanswerable"]
    assert [r["id"] for r in body["runs"]] == [run["id"]]


@pytest.mark.usefixtures("evaluator_up")
def test_start_run_with_categories(admin: TestClient) -> None:
    unknown = admin.post("/api/admin/evaluations/offline/runs", json={"categories": ["nope"]})
    assert unknown.status_code == 422
    empty = admin.post("/api/admin/evaluations/offline/runs", json={"categories": []})
    assert empty.status_code == 422

    run = admin.post(
        "/api/admin/evaluations/offline/runs", json={"categories": ["multi_hop", "fact"]}
    ).json()
    assert run["categories"] == ["fact", "multi_hop"] and run["cases_total"] == 13


@pytest.mark.usefixtures("evaluator_up")
def test_every_category_counts_as_the_whole_set(admin: TestClient) -> None:
    every = ["fact", "multi_hop", "unanswerable"]
    run = admin.post("/api/admin/evaluations/offline/runs", json={"categories": every}).json()
    assert run["categories"] is None


@pytest.mark.usefixtures("evaluator_up")
def test_daily_cap_blocks_new_runs(
    admin: TestClient, redis_sync: Redis, job_queue: FakeJobQueue
) -> None:
    redis_sync.set(calls_key(), 350)
    response = admin.post("/api/admin/evaluations/offline/runs", json={})
    assert response.status_code == 429
    assert "350 of 350" in response.json()["detail"]
    assert admin.get("/api/admin/evaluations").json()["offline"]["calls_today"] == 350
    assert job_queue.eval_runs == []


@pytest.mark.usefixtures("evaluator_up")
def test_broker_down_marks_the_run_failed(admin: TestClient, job_queue: FakeJobQueue) -> None:
    job_queue.fail = True
    assert admin.post("/api/admin/evaluations/offline/runs", json={}).status_code == 503
    run = admin.get("/api/admin/evaluations").json()["offline"]["runs"][0]
    assert run["status"] == "failed"
    # A failed run is not active: the next start is allowed.
    job_queue.fail = False
    assert admin.post("/api/admin/evaluations/offline/runs", json={}).status_code == 202


@pytest.mark.usefixtures("evaluator_up")
def test_resume_a_stopped_run(admin: TestClient, job_queue: FakeJobQueue) -> None:
    stopped = add_run(status="stopped", cases_total=17, cases_done=9, error="daily cap")
    done = add_run(status="succeeded", cases_total=17, cases_done=17)

    assert admin.post(f"/api/admin/evaluations/offline/runs/{done}/resume").status_code == 409
    missing = uuid.uuid4()
    assert admin.post(f"/api/admin/evaluations/offline/runs/{missing}/resume").status_code == 404

    response = admin.post(f"/api/admin/evaluations/offline/runs/{stopped}/resume")
    assert response.status_code == 202
    assert response.json()["status"] == "queued" and response.json()["error"] is None
    assert job_queue.eval_runs == [stopped]


def test_dashboard_charts_whole_set_runs_only(admin: TestClient) -> None:
    start = datetime(2026, 12, 20, 10, tzinfo=UTC)
    add_run(status="succeeded", finished_at=start, cases_done=33, summary=summary(0.6))
    add_run(
        status="succeeded",
        finished_at=start + timedelta(hours=1),
        cases_done=3,
        categories=["multi_hop"],
        summary=summary(0.1),
    )
    add_run(
        status="succeeded",
        finished_at=start + timedelta(hours=2),
        cases_done=33,
        summary=summary(0.71),
    )
    add_run(status="stopped", cases_done=5, summary=summary(0.2))

    body = admin.get("/api/admin/evaluations").json()
    offline = {m["key"]: m for m in body["modes"][0]["metrics"]}
    correctness = offline["answer_correctness"]
    assert correctness["score"] == 0.71
    assert [p["score"] for p in correctness["history"]] == [0.6, 0.71]
    assert offline["context_recall"]["score"] is None  # not in these summaries
    assert body["modes"][0]["sample_count"] == 33
    assert body["modes"][0]["last_run_at"].startswith("2026-12-20T12:00")
    # Every run is listed, newest first, with its summary.
    runs = body["offline"]["runs"]
    assert len(runs) == 4
    assert runs[0]["summary"]["false_refusals"] == {"count": 6, "total": 29}
    assert all(r["imported"] for r in runs)  # added without a user, like an import
