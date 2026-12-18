# RAG platform

Advanced RAG platform base: React frontend, FastAPI backend, Celery ingestion worker,
Postgres, OpenSearch (hybrid dense + sparse search) and Redis, behind one Nginx proxy.
The full spec is in [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md); decisions taken while
building are in [docs/DECISIONS.md](docs/DECISIONS.md).

> Status: milestone 1 (skeleton and infrastructure). A complete README arrives in milestone 5.

## Quick start (dev)

Requirements: Docker with Compose 2.24+, [uv](https://docs.astral.sh/uv/), Node 22+.
On a Linux host also run `sudo sysctl -w vm.max_map_count=262144` (Docker Desktop already sets it).

```sh
cp .env.example .env      # then set POSTGRES_PASSWORD, JWT_SECRET, OPENAI_API_KEY, LLM_MODEL
docker compose up --build
```

- App: http://localhost:8080
- Health: http://localhost:8080/api/health
- API docs (dev only): http://localhost:8080/api/docs

## Compose files

| File | Loaded | Purpose |
| --- | --- | --- |
| `docker-compose.yml` | always | Services, volumes, health checks shared by every environment |
| `docker-compose.override.yml` | automatically in dev | Hot reload (bind mounts, polling), dev ports for backend, db, OpenSearch |
| `docker-compose.prod.yml` | with `-f` | GHCR images, restart policies, resource limits, only port 80 published |

## Daily commands

`make up`, `make down`, `make logs s=backend`, `make test`, `make lint`, `make migrate`,
`make reset-db`. Without `make` (e.g. on Windows), run the matching line from the `Makefile`.
