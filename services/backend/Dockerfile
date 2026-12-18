# One image definition, two targets: `api` (FastAPI) and `worker` (Celery + Docling).
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models PATH="/app/.venv/bin:$PATH"
# Non-root user; it owns the mount points so the named volumes are writable.
RUN groupadd --system --gid 1000 app \
    && useradd --system --uid 1000 --gid app --home-dir /app --no-create-home app \
    && mkdir -p /app /models /data/uploads \
    && chown app:app /app /models /data/uploads
WORKDIR /app

FROM base AS api
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --locked --no-dev --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --locked --no-dev
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS worker
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --locked --no-dev --extra ingest --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --locked --no-dev --extra ingest
USER app
CMD ["celery", "-A", "app.worker.celery_app", "worker", "--concurrency=1", "--loglevel=info"]
