# Shortcuts for daily commands. On Windows without `make`, run the command lines directly.
.PHONY: up down build logs ps migrate search-init test test-backend test-frontend test-slow eval e2e lint lint-workflows scan-secrets format reset-db config-staging config-prod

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

# Needs the dev stack running (Postgres, Redis, OpenSearch). Slow tests are excluded.
test-backend:
	cd services/backend && uv run pytest

test-frontend:
	cd services/frontend && npm run lint && npm run typecheck && npm test

# Real Docling models, BGE tokenizer and OCR (downloads models on first run).
test-slow:
	cd services/backend && uv run pytest -m slow

# Retrieval hit rate @5 and latency against the running stack (uses the real LLM).
eval:
	python eval/run_eval.py

# Upload -> ready -> cited answer against the running stack.
e2e:
	python eval/e2e.py

lint:
	cd services/backend && uv run ruff check . && uv run ruff format --check .
	cd services/backend && uv run ruff check ../../eval --line-length 100
	cd services/frontend && npm run lint && npm run typecheck

lint-workflows:
	uvx --from actionlint-py actionlint .github/workflows/*.yml

# Passwords and keys in any commit (CI runs the same).
scan-secrets:
	uv run --project services/backend --frozen --only-group secrets betterleaks git . --config=.betterleaks.toml --redact --no-banner

format:
	cd services/backend && uv run ruff format . && uv run ruff check --fix .

config-staging:
	docker compose --env-file .env.staging -f docker-compose.yml -f docker-compose.staging.yml config

config-prod:
	docker compose -f docker-compose.yml -f docker-compose.prod.yml config

# Deletes every volume: database, search index, uploads and the model cache.
reset-db:
	@printf "This deletes ALL volumes (db, index, uploads, models). Continue? [y/N] " && read ans && [ "$$ans" = "y" ]
	docker compose down -v
