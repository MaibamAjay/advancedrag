"""Readiness endpoint: 200 when every dependency answers, otherwise 503."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

CHECK_TIMEOUT_S = 3.0

Probe = Callable[[], Awaitable[None]]
CheckResult = Literal["ok", "error"]


class HealthChecks(BaseModel):
    db: CheckResult
    redis: CheckResult
    opensearch: CheckResult
    search_index: CheckResult  # chunk index alias and RRF pipeline exist
    models: CheckResult  # both embedding models loaded
    guardrails: CheckResult  # gibberish, PII and prompt injection models loaded


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    checks: HealthChecks


def get_probes(request: Request) -> dict[str, Probe]:
    """Probes are built in the app lifespan; tests override this dependency."""
    probes: dict[str, Probe] = request.app.state.probes
    return probes


async def _run(name: str, probe: Probe) -> CheckResult:
    try:
        await asyncio.wait_for(probe(), timeout=CHECK_TIMEOUT_S)
    except Exception as exc:
        logger.warning("health check %s failed: %s", name, type(exc).__name__)
        return "error"
    return "ok"


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
async def health(
    response: Response,
    probes: Annotated[dict[str, Probe], Depends(get_probes)],
) -> HealthResponse:
    names = list(HealthChecks.model_fields)
    results = await asyncio.gather(*(_run(name, probes[name]) for name in names))
    checks = HealthChecks(**dict(zip(names, results, strict=True)))
    ok = all(result == "ok" for result in results)
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status="ok" if ok else "error", checks=checks)
