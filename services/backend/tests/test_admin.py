"""Admin flag, the grant CLI and the admin-only evaluation dashboard (Postgres + Redis)."""

import pytest
from fastapi.testclient import TestClient

from app.admin import main as admin_cli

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


def test_granted_admin_sees_placeholder_dashboard(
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
    for mode in body["modes"]:
        assert mode["enabled"] is False
        assert all(m["score"] is None and m["history"] == [] for m in mode["metrics"])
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
