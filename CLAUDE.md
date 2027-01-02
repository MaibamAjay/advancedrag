# CLAUDE.md

Guidance for Claude Code in this repo.

## What this is

An advanced RAG platform base. It is a monorepo where `docker compose up` starts seven containers and runs one thin slice: sign in, upload a document, ask a question, get a cited answer. Admins also run offline evaluations from the admin panel.

- **Source of truth:** [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md). Follow it. When something is unclear or looks wrong, stop and ask instead of guessing.
- **Decisions:** record each choice the spec leaves open in [docs/DECISIONS.md](docs/DECISIONS.md) (date, decision, reason).

## Milestone status

Build one milestone at a time. After each one, run its checks, commit, list what was built, the commands to verify it, and anything skipped, then **stop for review**.

| # | Milestone | Status |
| --- | --- | --- |
| 1 | Skeleton and infrastructure | Done (commit `2166d5d`) |
| 2 | Database and auth (Alembic 001, password + Google/Microsoft SSO, middleware, login pages) | Done |
| 3 | Ingestion (upload, storage, Celery task, Docling, chunking, dense + sparse encoders, OpenSearch index/alias/RRF pipeline) | Done |
| 4 | Retrieval and chat (hybrid query, rerank hook, no-answer guard, generation with citations, SSE) | Done (Gemini) |
| 5 | Tests, CI workflows, `eval/`, full README | Done |
| 6 | Admin evaluation dashboard (DeepEval), phase 1: admin flag + CLI, placeholder dashboard | Done |
| 7 | Offline evaluation from the panel: golden set, `evaluator` service, runs in Postgres, quota guard | Built, awaiting review (online scoring not built) |
| 8 | Guardrails: prompt validation, secrets, PII, prompt injection, topical | Built, awaiting review |
| 9 | Document privacy: secrets and critical PII removed after parsing, before chunking | Built, awaiting review |
| 10 | Pinecone instead of OpenSearch (branch `feature/pinecone`) | Built, awaiting review |

## Architecture

Only `proxy` faces the browser (in production `caddy`, in front of it). Everything else is on the private Compose network, except the search index: Pinecone (cloud), one index per environment.

| Service | Source | Port | Role |
| --- | --- | --- | --- |
| `proxy` | `nginx:1.30-alpine`, [deploy/nginx.conf](deploy/nginx.conf) | 8080 (dev) | `/api/` → backend, `/` → frontend |
| `caddy` (production only) | `caddy:2.11.9`, [deploy/Caddyfile](deploy/Caddyfile) | 80, 443 | HTTPS for `SITE_DOMAIN` → `proxy` |
| `frontend` | [services/frontend](services/frontend), targets `dev` / `prod` | 80 | React + TS + Vite (dev server in dev, static Nginx in prod) |
| `backend` | [services/backend](services/backend), target `api` | 8000 | FastAPI: auth, query encoding, hybrid search, generation |
| `worker` | [services/backend](services/backend), target `worker` | none | Celery: Docling parsing, chunking, embedding, indexing |
| `db` | `postgres:16` | 5432 | Users, SSO identities, documents, job status |
| `redis` | `redis:7` | 6379 | Celery broker and result backend; evaluation call budget |
| `evaluator` | [services/evaluator](services/evaluator) (own uv project, own Dockerfile) | none | Celery on queue `eval`: offline runs with DeepEval, Gemini judge |

The backend and worker are one uv project and one Dockerfile. They share the `uploads` and `model-cache` volumes. Chunks live only in Pinecone, never in Postgres.

## Layout (backend `services/backend/app/`)

- `main.py`: app factory (`create_app(settings, oauth_transport=)`), lifespan builds clients, session factory and health probes; middleware; routers under `/api`
- `config.py`: the **only** place that reads env vars. `CommonSettings` → `ApiSettings` (backend) / `WorkerSettings` (worker). Use `get_api_settings()` / `get_worker_settings()`. A missing value raises `ConfigError` naming the env var.
- `api/`: routers (`health.py`, `auth.py`, `documents.py` incl. `/{id}/file`, `chat.py` (debug chunks include `text`), `admin.py` = `/admin/evaluations` + `POST /admin/evaluations/offline/runs` and `.../{id}/resume`, admin only) and `errors.py` (the one error body)
- `clients/llm.py`: `LLMClient` protocol (`generate`, `stream`), `OpenAILLM` (Responses API), `ChatCompletionsLLM` (Gemini's OpenAI-compatible Chat Completions; non-JSON replies and empty streams raise `LLMError`), `FakeLLM` (cites every source), `make_llm`
- `clients/usage.py` + `reserve_call.lua`: LLM limits for the whole application (14 calls and 220k tokens a minute, 450 calls a day) and per user (questions and the worker's calls for their uploads; the owner's hourly limit does not stop an upload), checked in Redis (`llm:calls:app`, `llm:day:<Pacific date>`, `llm:calls:user:<id>`). `MeteredLLM` checks, counts and retries every call; `UsageLimitError` = 429 + `Retry-After`; the worker waits instead (`max_wait_s`). Every LLM call must go through `MeteredLLM`, never `app.state.llm`; SDK retries stay off
- `middleware.py`: request id (reuse or generate `X-Request-ID`), JSON access log, last-resort 500 handler. `logs.py`: JSON formatter + `request_id_var`
- `auth/`: `passwords.py` (argon2), `tokens.py` (session JWT cookie), `deps.py` (`CurrentUser`, `OptionalUser`, `AdminUser`, `SettingsDep`), `rate_limit.py`, `oauth.py` (Authlib OIDC, claim rules), `linking.py` (SSO user resolution), `schemas.py`
- `db/`: `models.py` (User, UserIdentity, Document, EvalRun, EvalResult), `engine.py`, `session.py` (`SessionDep`). Migrations: `migrations/versions/` (`001_initial.py`, `002_user_is_admin.py`, `003_eval_runs.py`, `004_document_topic_status.py`, `005_topic_overviews.py`), config `alembic.ini`
- `db/`, `auth/`, `rag/`, `clients/`, `search/`, `storage/`, `worker/`: see the spec's monorepo structure
- `rag/`: `formats.py` (supported uploads, shared), `embeddings.py` (Dense/SparseEncoder protocols, local + fake, `to_token_weights`, `load_encoders`), and worker-only `parsing.py` (Docling converter) and `chunking.py` (`structural_chunks`, `split_to_fit`, `HfTokenCounter`/`ApproxTokenCounter`)
- `guardrails/`: `service.py` (`Guardrails.check`: validation → secrets → PII → injection, on the question alone; `load_guardrails`), `validation.py` (Markov model `gibberish_model.json`), `secrets.py` (Betterleaks with the rules in `betterleaks.toml`: in-process SDK on Linux, the CLI on Windows where the SDK does not exist; key validation and `betterleaks:allow` comments stay off), `pii.py` (Presidio: mask or block), `injection.py` (Prompt Guard 2, LLM second opinion for 45-75%), `topical.py` (before the search: score from related vs unrelated examples; block, rewrite or go on; `load_overviews`). A block is a normal `ChatResponse` with `guardrail` set and `no_answer: true`
- `rag/redaction.py` (worker only): `DocumentRedactor.redact(doc)` edits the Docling document in place after `convert` and before chunking: `<SECRET>` (`SecretGuard.find`), `<CREDIT_CARD>` etc. (`PiiGuard.find_critical`); names, emails and phones stay, the stored file is unchanged. Any new Docling text source that reaches chunks must be added to `_document_text`
- `rag/topics.py` + `worker/topics.py`: two sample questions per topic, an overview and 20 unrelated questions per document (`kind`: question, overview, unrelated), written by Gemini in the `generate_topics` task after ingestion, indexed in the `topics` namespace; `documents.topic_status` (null, pending, ready, failed). Backfill: `python -m app.worker.topics` in the worker
- `rag/retrieval.py` (`hybrid_search` with the owner filter (plus an optional `document_id` filter for chat scoped to one document), `best_dense_similarity` for the no-answer guard, debug `query_ranks`), `rag/rewrite.py` (`LLMRewriter`: `resolve` completes follow-ups from `ChatRequest.history`, sent by the browser and never stored; `rewrite` for unclear questions, or `UNRELATED`, which blocks them; falls back to the question as asked), `rag/rerank.py` (`NoopReranker`, `reranked: false`), `rag/generation.py` (`INSTRUCTIONS`, `build_prompt`, `NO_ANSWER`, `citations_for`)
- `admin.py`: CLI `python -m app.admin grant|revoke EMAIL` / `list` (the only way to set `users.is_admin`). `evals/metrics.py`: the metric catalogue, `MODE_METRICS` (offline: recall, precision, faithfulness, relevance, correctness; online, reference-free: contextual relevancy, no-answer rate, faithfulness, relevance), no DeepEval import (the evaluator runs DeepEval). `evals/control.py`: the Redis keys shared with the evaluator (`eval:golden`, `eval:calls:<Pacific date>`)
- `search/`: `base.py` (`SearchStore` async for the API, `SearchWriter` sync for the worker, filters, token hashing), `pinecone_store.py`, `fake.py` (rows in Redis, for tests and e2e), `client.py` (`open_store`, `open_writer`), `setup.py` (`ensure_search` creates the index; `python -m app.search.setup`). Namespaces `chunks` and `topics`. `python -m app.worker.reindex` queues every document again
- `storage/base.py`: `Storage` protocol + `LocalStorage` (the `uploads` volume); keys `{owner_id}/{document_id}{ext}`
- `worker/`: `celery_app.py` (Celery instance `celery_app`, JSON logging, request id from message headers, resources loaded in `worker_process_init`), `tasks.py` (`ingest_document`, retries for transient errors only), `ingest.py` (the pipeline + `Resources`), `resources.py`, `queue.py` (`CeleryJobQueue`: the API enqueues by task name, never importing worker or evaluator code; `enqueue_eval` → `evaluator.tasks.run_offline_eval` on queue `eval`)

## Evaluator (`services/evaluator/evaluator/`)

Its own uv project: `deepeval==4.3.7` in the backend lock would downgrade `huggingface-hub` and `transformers` for the API and worker. It imports no backend code.

- `config.py` (the only env reader; the Gemini key and eval password are checked when a run starts, so the stack runs without them), `control.py` (Redis keys, mirror of `app/evals/control.py`), `golden.py` (`/data/eval/golden.jsonl`)
- `judge.py`: `Budget` (pacing `EVAL_RPM`, run's `max_calls`, `DailyCounter` in Redis), `GeminiJudge` (DeepEval model on Gemini's OpenAI endpoint, disk cache by prompt, bad JSON not cached, daily 429 → `StopRun`)
- `quota.py`: `AppQuota`, the application's LLM limits for the judge (waits per minute, stops the run at the daily limit)
- `scoring.py` (`score_case`, `summarize`, 8 judge calls per answerable case), `app_client.py` (HTTP as the eval user; session cookie sent as a header), `store.py` (SQL on `eval_runs`/`eval_results`), `runner.py` (`run_offline`: saves each answer and score, so stopped runs resume)
- `celery_app.py` + `resources.py` (at start: publish `eval:golden`, mark `running` runs `stopped`), `tasks.py`, `import_results.py` (CLI for the old script's results files)

## Commands

`make` is not installed on this Windows machine, so run the lines from the [Makefile](Makefile) directly.

```sh
# Stack
docker compose up -d --build              # dev (base + override, auto-loaded)
docker compose ps
docker compose logs -f backend
docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.prod.yml config -q   # check the prod file
docker compose run --rm backend alembic upgrade head                      # make migrate
docker compose exec backend python -m app.admin grant you@example.org     # make someone admin (revoke, list)

# Backend (run inside services/backend)
uv sync --locked                          # add --extra ingest for Docling locally
uv run ruff check . && uv run ruff format --check .
uv run pytest                             # needs the stack up (db, redis); slow and pinecone tests excluded
uv run pytest -m pinecone                 # search contract on a temporary index (needs PINECONE_API_KEY)
uv run pytest -m slow                     # real Docling + BGE tokenizer + OCR (downloads models once)
uv sync --locked --extra ingest           # local env with Docling (needed for chunking/ingest tests)
uv run alembic revision -m "..."          # new migration (DATABASE_URL must be set); `alembic check` for drift

# Frontend (run inside services/frontend)
npm ci
npm run lint                              # oxlint (typescript-eslint does not support TypeScript 7)
npm run typecheck
npm test                                  # Vitest + Testing Library (jsdom)
npm run build

# Evaluation and end to end (against the running stack; standard library only)
python eval/run_eval.py                   # hit rate @5 and latency (calls the real LLM 5 times)
python eval/e2e.py                        # upload -> ready -> cited answer
# Offline evaluation: start it from the admin panel (Run evaluation). Evaluator checks:
cd services/evaluator && uv run ruff check . && uv run ruff format --check . && uv run pytest
docker compose logs -f evaluator
uvx --from actionlint-py actionlint .github/workflows/*.yml   # lint CI workflows

# Secrets (Betterleaks; rules and exceptions for the repository in .betterleaks.toml)
cd services/backend && uv run pre-commit install              # once per clone: scan staged files
uv run --project services/backend --frozen --only-group secrets betterleaks git . --config=.betterleaks.toml --redact   # whole history, as in CI
```

CI (`.github/workflows/`): `backend.yml`, `frontend.yml`, `e2e.yml` (PRs; base Compose + `.github/ci/docker-compose.e2e.yml`, fake providers, Docling models cached in `.ci-models/`), `slow-tests.yml` (weekly), `secrets.yml` (Betterleaks over the whole history, every PR and push to `main`). `release.yml` moves `latest` on all four images once each exists for the newest `main` commit; production uses it when `TAG` is empty. Images go to `ghcr.io/<owner lowercase>/rag-*:<sha>` on `main` only; every push to `main` builds all four, because production uses one `TAG`. Remote: https://github.com/MaibamAjay/advancedrag (public).

- Branches: `develop` (daily work) → `staging` (deployment test, `docker-compose.staging.yml` + `.env.staging`, port 8081, project `advancedrag-staging`) → `main` (publishes images). Pushes to all three run every check except `e2e` (PRs only).
- Search index: `make search-init` (`docker compose run --rm backend python -m app.search.setup`); the backend also does it at startup.

Dev URLs:
- App: http://localhost:8080
- Health: http://localhost:8080/api/health
- API docs (dev only): http://localhost:8080/api/docs
- Backend direct: http://localhost:8000
- Postgres (localhost only): `127.0.0.1:5433` (user `rag`, db `rag`; password in `.env`)
- Redis (localhost only): `127.0.0.1:6379`

## Rules

**Python and uv**
- Use uv only: `uv add`, `uv add --optional ingest` (worker-only), `uv add --dev`, `uv remove`, `uv run`.
- Never create `requirements.txt`, never call `pip`, never edit `uv.lock` by hand.
- `torch` and `torchvision` come from the `pytorch-cpu` index (`[tool.uv.sources]`). Keep it that way so no CUDA packages are pulled.

**Docling**
- Import Docling only in worker code paths (`rag/parsing.py`, `rag/redaction.py`, `rag/chunking.py`, worker tasks).
- The API image does not install it, so the API must never import those modules.

**Types**
- Type hints everywhere.
- Pydantic models for every request and response. No untyped `dict` bodies.

**Async and sync**
- API: async (async SQLAlchemy, `httpx.AsyncClient` with timeouts).
- Worker: sync.
- CPU-heavy work, such as encoding, goes to a thread pool, never the event loop.

**Providers**
- `SEARCH_PROVIDER` (`pinecone` | `fake`), `LLM_PROVIDER` (`openai` | `gemini` | `fake`) and `EMBEDDING_PROVIDER` (`local` | `fake`). The user uses **Gemini** (`GEMINI_API_KEY`, `LLM_MODEL=gemini-3.5-flash-lite`).
- Tests use `fake` and never call OpenAI or download models.

**Security**
- Every query on documents or chunks (Postgres and Pinecone) filters by `owner_id`.
- Another user's document returns 404.
- Secrets are never logged, returned by an endpoint or baked into images.
- The worker never receives `OPENAI_API_KEY`, `JWT_SECRET` or `HF_TOKEN`. It gets `PINECONE_API_KEY`, and `GEMINI_API_KEY` to write sample questions (owner's decision, 2026-12-24).
- Questions reach external models only with PII masked, and are never logged.

**External calls**
- Every outgoing HTTP call has a timeout.
- Every external failure is logged with the request ID.

**Commits and pinning**
- Never commit `.env`, keys, model weights or uploads.
- Pin versions: exact versions in lockfiles, image tags never `latest`. One exception (owner's decision, 2027-01-02): our own images in production when `TAG` is empty.

**Before calling a milestone done**
- Run the tests and ruff.
- Never mark a check as passing without running it.
- Keep changes small, with no abstractions beyond the interfaces the spec names.

## Gotchas found so far

- **Pinecone is eventually consistent:** searches and fetches by id show a write after about a second, but a **fetch by filter only after about a minute** (measured 2027-01-02), so never use `documents.fetch(filter=...)`. `PineconeWriter.replace` waits for its rows by id; deletes are not waited for. Numbers come back as floats, and nulls cannot be stored.
- **Dev bind mounts, no rebuilds:** the override mounts all of `services/backend` and `services/frontend`. Code and config edits reload by themselves. After changing dependencies (`uv add`, `npm install <pkg>`), only restart: `docker compose restart backend worker` or `docker compose restart frontend` (they `uv sync` / `npm install` at start). Rebuild images only when a Dockerfile changes. The venv is `/opt/venv` in the image, not `/app/.venv`. After editing `deploy/nginx.conf`: `docker compose exec proxy nginx -s reload`.
- **Local `uv add` / `uv remove` drop the `ingest` extra** from the host `.venv` (Docling disappears and chunking/ingest tests fail). Run `uv sync --extra ingest` afterwards.
- **Git Bash path rewriting:** `docker compose exec ... /app/...` paths get turned into `C:/Program Files/Git/app/...`; prefix the command with `MSYS_NO_PATHCONV=1`.
- **Windows bind mounts:** file events don't reach the containers. The dev override sets `WATCHFILES_FORCE_POLLING=true` (backend, worker) and `VITE_USE_POLLING=true` (frontend). Keep these, or hot reload breaks.
- **Line endings:** `core.autocrlf` is on for this machine. `.gitattributes` forces LF. Keep it, because CRLF breaks the Makefile and files mounted into Linux containers.
- **Docker build cache:** the uv cache mounts use `sharing=locked`. Without it, the parallel `api` and `worker` builds deadlock on the torch wheel lock and time out after 300 s.
- **Proxy DNS:** Nginx resolves upstreams per request (`resolver 127.0.0.11` + variables in `proxy_pass`). It sends `Host: $host` to the frontend, because Vite rejects unknown hosts.
- **Celery app name:** the instance is named `celery_app`. `celery -A app.worker.celery_app` finds it by scanning the module.
- **Background build status:** a background `docker compose up` wrapped with `; echo` always reports exit 0. Check the log or the real exit code.
- **SSO linking:** accounts are never linked by email (owner's decision, see DECISIONS.md). An email match → `/login?error=account_exists`; linking happens only when a signed-in user starts the SSO flow.
- **Authlib uses `httpx2`**, not `httpx`: catch `httpx2.HTTPError` and use `httpx2.MockTransport` for anything going through Authlib.
- **Native Postgres on 5432:** this machine runs a Windows PostgreSQL 18 service on 5432, so the dev db is published on `127.0.0.1:5433`. Do not stop the user's service.
- **Tests on Windows:** `tests/conftest.py` sets the selector event loop (psycopg async can't use Proactor) and uses `127.0.0.1`, not `localhost` (IPv6 `::1` first costs ~2 s per connection). Tests create and drop `rag_test` (refuses any db not ending in `_test`).
- **Python 3.12 status phrases:** 422 is `unprocessable_entity` in error `code`s.
- **Docling needs fonts on Linux:** the worker image installs `fonts-urw-base35` + `fonts-liberation`. Without them, PDFs with non-embedded standard fonts lose headings and text in layout analysis. Keep them.
- **OCR is RapidOCR on ONNX Runtime** (set explicitly in `make_converter`). The automatic choice picks the PyTorch backend, which fails to load its models.
- **transformers 5** removed `build_inputs_with_special_tokens`; count specials with `len(tok.encode("", add_special_tokens=True))`.
- **Production sizing (owner decision):** 1 uvicorn process and 1 worker container (one document at a time). Do not raise these without asking.
- **Prompt Guard 2 is gated:** without `HF_TOKEN` chat answers 503 by design (fail closed). For local checks without it, start with `PROMPT_GUARD_PROVIDER=fake docker compose up -d backend`.
- **Betterleaks versions:** `betterleaks-sdk` (app) and `betterleaks-cli` (dev group `secrets`) are pinned to the same version; upgrade them together and rerun `tests/test_guardrails.py`, because the built-in rules change too. On Windows each check starts a process (about 0.4 s), so those tests are slower than in CI.
- **Presidio needs numpy < 2.5**, and its English model tags acronyms and foreign phrases as people; `PiiGuard._plausible` filters them. Rerun `tests/test_guardrails.py` (it runs the golden questions) after changing it.
- **Memory:** Docker Desktop has 7.5 GiB here. Backend ≈ 1.3 GiB (both encoders, spaCy, Prompt Guard 2 86M), worker ≈ 1.5 GiB idle (with Presidio for documents) and more while parsing, evaluator ≈ 0.2 GiB.
- **Gemini free tier:** about 500 requests a day per project (third-party figures; check AI Studio), shared by the app and the evaluator. A whole-set offline run is about 265 calls. Only the evaluator's own calls count toward `EVAL_DAILY_CALL_CAP`, not normal chat use.
- **LLM usage limits:** they count Gemini calls, not questions. The judge counts toward the application's limits (`evaluator/quota.py`, with a copy of `reserve_call.lua`; a backend test checks that both are the same). `AppClient.ask` waits on a 429, so a whole-set offline run takes at least about an hour.
- **Evaluator hot reload:** the dev evaluator restarts on code edits (watchfiles). A restart during a run marks it `stopped`; resume it from the panel (answers and judge replies are not paid again).
- **Model cache:** the `model-cache` volume (≈1.2 GB: BGE, sparse encoder, Docling layout models) persists across restarts; `docker compose down -v` deletes it.
- **Running a CI-style e2e locally:** stop the dev stack first (memory), use `docker compose -p rag-e2e --env-file <ci.env> -f docker-compose.yml -f .github/ci/docker-compose.e2e.yml`, never overwrite the user's `.env`, then `down -v --rmi local` and `docker compose start`.
- **Dev data from checks:** user `m3check@example.org` (password `m3 check password`) and `demo@example.org` exist in the dev db with sample documents.
- **No GitHub model API:** GitHub Models was retired (2026-07-30); `models.github.ai` only answers plain-text "OK" and the old Azure endpoint is gone. The `github` provider was tried and removed. Do not suggest GitHub tokens for the LLM.
- **`.env`:** the local file exists with generated `POSTGRES_PASSWORD` and `JWT_SECRET`. The LLM key is the user's to fill in (`GEMINI_API_KEY`); never read, print or commit it.
