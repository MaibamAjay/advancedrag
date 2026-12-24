from fastapi.testclient import TestClient

from app.api.health import Probe, get_probes
from app.main import create_app


async def _ok() -> None:
    return None


async def _fail() -> None:
    raise ConnectionError("down")


def _client(probes: dict[str, Probe]) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_probes] = lambda: probes
    return TestClient(app)  # no context manager: lifespan (real connections) does not run


def test_health_ok_when_all_checks_pass() -> None:
    names = ("db", "redis", "opensearch", "search_index", "models", "guardrails")
    response = _client(dict.fromkeys(names, _ok)).get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "checks": dict.fromkeys(names, "ok")}


def test_health_503_when_a_check_fails() -> None:
    probes = {"db": _ok, "redis": _fail, "opensearch": _ok, "search_index": _ok}
    probes |= {"models": _fail, "guardrails": _ok}
    response = _client(probes).get("/api/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["checks"]["redis"] == "error"
    assert body["checks"]["db"] == "ok"
    assert body["checks"]["models"] == "error"
