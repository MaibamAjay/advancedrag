# One image definition, two targets: `api` (FastAPI) and `worker` (Celery + Docling).
#
# The virtualenv lives in /opt/venv, outside the code folder /app, so dev can bind-mount
# the whole project over /app without hiding the installed packages. It is owned by the
# non-root `app` user, so a dev container can `uv sync` new dependencies at start.
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_CACHE_DIR=/opt/uv-cache \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models PATH="/opt/venv/bin:$PATH"
# Non-root user; it owns the mount points so the named volumes are writable.
RUN groupadd --system --gid 1000 app \
    && useradd --system --uid 1000 --gid app --home-dir /app --no-create-home app \
    && mkdir -p /app /models /data/uploads /opt/venv /opt/uv-cache \
    && chown app:app /app /models /data/uploads /opt/venv /opt/uv-cache
WORKDIR /app

FROM base AS api
USER app
COPY --chown=app:app pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000,sharing=locked \
    uv sync --locked --no-dev --no-install-project
COPY --chown=app:app . .
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000,sharing=locked \
    uv sync --locked --no-dev
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS worker
# libgl1/libglib2.0: Docling's image stack. Fonts: PDFs often use the 14 standard PDF fonts
# without embedding them; without metric-compatible fonts the rendered page that Docling's
# layout model reads is missing text, and headings and paragraphs are lost.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 fontconfig fonts-urw-base35 fonts-liberation \
    && rm -rf /var/lib/apt/lists/*
USER app
COPY --chown=app:app pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000,sharing=locked \
    uv sync --locked --no-dev --extra ingest --no-install-project
COPY --chown=app:app . .
RUN --mount=type=cache,target=/opt/uv-cache,uid=1000,gid=1000,sharing=locked \
    uv sync --locked --no-dev --extra ingest
CMD ["celery", "-A", "app.worker.celery_app", "worker", "--concurrency=1", "--loglevel=info"]
