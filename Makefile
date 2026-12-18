# Shortcuts for daily commands. On Windows without `make`, run the command lines directly.
.PHONY: up down build logs ps migrate search-init test test-backend test-frontend lint format reset-db config-prod

up:
	docker compose up --build

down:
	docker compose down

build:
	docker compose build

# make logs s=backend
logs:
	docker compose logs -f $(s)

ps:
	docker compose ps

migrate:
	docker compose run --rm backend alembic upgrade head

# Create the OpenSearch chunk index, alias and RRF pipeline (the backend also does it at startup).
search-init:
	docker compose run --rm backend python -m app.search.setup

test: test-backend test-frontend

test-backend:
	cd services/backend && uv run pytest

test-frontend:
	cd services/frontend && npm run typecheck

lint:
	cd services/backend && uv run ruff check . && uv run ruff format --check .
	cd services/frontend && npm run typecheck

format:
	cd services/backend && uv run ruff format . && uv run ruff check --fix .

config-prod:
	docker compose -f docker-compose.yml -f docker-compose.prod.yml config

# Deletes every volume: database, search index, uploads and the model cache.
reset-db:
	@printf "This deletes ALL volumes (db, index, uploads, models). Continue? [y/N] " && read ans && [ "$$ans" = "y" ]
	docker compose down -v
