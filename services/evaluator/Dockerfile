# The evaluator: Celery worker on queue `eval` that runs offline evaluations with DeepEval.
# A separate project and image: DeepEval's pins conflict with the backend's lockfile.
#
# The golden set and sample documents come from the repo's eval/ folder through the
# `evaldata` build context (docker-compose.yml: additional_contexts).
FROM python:3.12-slim AS evaluator
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_CACHE_DIR=/opt/uv-cache \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES DEEPEVAL_DISABLE_DOTENV=1 \
    PATH="/opt/venv/bin:$PATH"
RUN groupadd --system --gid 1000 app \
    && useradd --system --uid 1000 --gid app --home-dir /app --no-create-home app \
    && mkdir -p /app /cache /data/eval /opt/venv /opt/uv-cache \
    && chown app:app /app /cache /data/eval /opt/venv /opt/uv-cache
WORKDIR /app
USER app
COPY --chown=app:app pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000,sharing=locked \
    uv sync --locked --no-dev --no-install-project
COPY --chown=app:app . .
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000,sharing=locked \
    uv sync --locked --no-dev
COPY --from=evaldata --chown=app:app golden.jsonl sample.pdf distractor.md /data/eval/
CMD ["celery", "-A", "evaluator.celery_app", "worker", "-Q", "eval", "--concurrency=1", "--loglevel=info", "-n", "evaluator@%h"]
