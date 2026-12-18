# RAG platform

Advanced RAG platform base: React frontend, FastAPI backend, Celery ingestion worker,
Postgres, OpenSearch (hybrid dense + sparse search) and Redis, behind one Nginx proxy.
The full spec is in [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md); decisions taken while
building are in [docs/DECISIONS.md](docs/DECISIONS.md).

> Status: milestone 4 (retrieval and chat). A complete README arrives in milestone 5.

## Quick start (dev)

Requirements: Docker with Compose 2.24+, [uv](https://docs.astral.sh/uv/), Node 22+.
On a Linux host also run `sudo sysctl -w vm.max_map_count=262144` (Docker Desktop already sets it).

```sh
cp .env.example .env      # then set POSTGRES_PASSWORD, JWT_SECRET, GEMINI_API_KEY (or OpenAI), LLM_MODEL
docker compose up --build
```

- App: http://localhost:8080
- Health: http://localhost:8080/api/health
- API docs (dev only): http://localhost:8080/api/docs

First run, create the tables: `docker compose run --rm backend alembic upgrade head` (`make migrate`).

SSO (optional): set `GOOGLE_CLIENT_ID`/`GOOGLE_CLIENT_SECRET` and/or `MICROSOFT_CLIENT_ID`/`MICROSOFT_CLIENT_SECRET`
in `.env`, and register these redirect URIs with the provider:
`http://localhost:8080/api/auth/oauth/google/callback`, `http://localhost:8080/api/auth/oauth/microsoft/callback`.
Providers without credentials are hidden on the login page.

First start downloads the embedding models and Docling's layout models (about 1.2 GB) into the
`model-cache` volume; later starts reuse them. `/api/health` returns 503 until the models are loaded.
Supported uploads: PDF (with OCR for scanned pages), DOCX, PPTX, HTML, Markdown and text, up to 50 MB.

Chat answers only from your own documents, streams the answer, and cites numbered sources that
open the file at the cited page. Questions with no matching content get "not in your documents"
without an LLM call (`MIN_DENSE_SIMILARITY`). LLM: `LLM_PROVIDER=gemini` with `GEMINI_API_KEY`
(from https://aistudio.google.com/apikey) and e.g. `LLM_MODEL=gemini-3.5-flash-lite`, or `openai` with `OPENAI_API_KEY`.

## Compose files

| File | Loaded | Purpose |
| --- | --- | --- |
| `docker-compose.yml` | always | Services, volumes, health checks shared by every environment |
| `docker-compose.override.yml` | automatically in dev | Whole service folders bind-mounted with hot reload (code edits never rebuild; dependency changes need only a restart); localhost ports for backend (8000), db (5433), OpenSearch (9200), Redis (6379) |
| `docker-compose.prod.yml` | with `-f` | GHCR images, restart policies, resource limits, only port 80 published |

## Dev workflow

- Edit code or config: it reloads by itself (backend, worker and frontend).
- Changed dependencies (`uv add ...` in `services/backend`, `npm install ...` in `services/frontend`):
  `docker compose restart backend worker` or `docker compose restart frontend`.
- Changed a Dockerfile: `docker compose up -d --build`.
- Changed `deploy/nginx.conf`: `docker compose exec proxy nginx -s reload`.

## Daily commands

`make up`, `make down`, `make logs s=backend`, `make test`, `make lint`, `make migrate`,
`make reset-db`. Without `make` (e.g. on Windows), run the matching line from the `Makefile`.
