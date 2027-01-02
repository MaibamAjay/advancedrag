# RAG platform

Upload your documents, ask questions, and get answers that cite the exact file and page.

This repository is the base of an advanced RAG (retrieval-augmented generation) platform.
One `docker compose up` starts seven containers. They cover sign-in (email/password,
Google, Microsoft), document ingestion with Docling, hybrid dense + sparse search in
Pinecone, streamed answers with numbered citations, and an offline evaluation that
admins run from the admin panel.

- Specification: [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md)
- Decisions taken while building, with reasons: [docs/DECISIONS.md](docs/DECISIONS.md)

## Contents

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start (development)](#quick-start-development)
- [Configuration](#configuration)
- [Development workflow](#development-workflow)
- [Daily commands](#daily-commands)
- [The three Compose files](#the-three-compose-files)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Continuous integration](#continuous-integration)
- [Deploying to production](#deploying-to-production)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)

## How it works

Only the proxy is reachable from the browser. Every other service sits on the private
Compose network. The search index is the one part outside it, in Pinecone's cloud.

| Service | What it does |
| --- | --- |
| `proxy` (Nginx) | Single entry point: `/api/` goes to the backend, everything else to the frontend |
| `frontend` (React + Vite) | Sign-in, documents (upload, live status), chat with citations |
| `backend` (FastAPI) | Auth, uploads, query encoding, hybrid search, answer generation (SSE streaming) |
| `worker` (Celery) | Ingestion: Docling parsing (with OCR), chunking, dense + sparse embedding, indexing |
| `db` (Postgres 16) | Users, SSO identities, documents and their processing status |
| Pinecone (cloud, no container) | One index: the `chunks` namespace with dense and sparse vectors, searched together and fused with RRF, and the `topics` namespace for the topical check |
| `redis` (7) | Job queues for the worker and the evaluator; login rate limits; LLM usage limits; the evaluation call budget |
| `evaluator` (Celery + DeepEval) | Offline evaluation runs started from the admin panel: asks the app every golden question, scores the answers with DeepEval (Gemini as the judge) |

**Ingestion.** An upload is saved to the `uploads` volume and queued. The worker then:
1. converts the file with Docling (PDF with layout, tables and OCR; DOCX, PPTX, HTML,
   Markdown, text);
2. removes secrets and critical personal data from the whole parsed document (see below);
3. builds structure-aware chunks (one section, list or table each, with the text found inside
   PDF pictures such as charts) and splits them to at most 512 tokens;
4. embeds each chunk with `BAAI/bge-base-en-v1.5` (dense) and the OpenSearch neural sparse
   model, then indexes it;
5. in a second job, asks Gemini for two sample questions per topic (section), an overview of the
   whole document (summary, key points, conclusions, purpose, authors) and 20 unrelated
   questions, and indexes their embeddings. The document can already be used while this runs.
   Requests like "Summarize this document" are answered from the overview, which is marked as
   AI-written in the sources.

**Guardrails.** Every question is checked first, on this server:

| Check | How | Result |
| --- | --- | --- |
| Prompt validation | Markov-chain gibberish detector, keyboard runs, too-short prompts | Blocked |
| Secrets | [Betterleaks](https://github.com/betterleaks/betterleaks), plus rules for keys and passwords inside a sentence ([betterleaks.toml](services/backend/app/guardrails/betterleaks.toml)) | Passwords and access keys are blocked |
| PII | Microsoft Presidio | Names, emails and phone numbers are masked for the LLM; card, bank and government ID numbers are blocked |
| Prompt injection | Llama Prompt Guard 2 (86M) | Up to 45% safe, above 75% blocked, between: Gemini gives a second opinion |
| Topical | Cosine similarity of the question to each document's related and unrelated examples gives a score from 0 to 1 | Below 0.45 blocked, 0.45 to 0.60 read by the LLM, which rewrites the question for the search or blocks it as unrelated, above 0.60 searched as asked |

**Documents.** The worker checks the whole parsed document with the same two local tools before
chunking, so nothing they find reaches the index, the embeddings or the LLM. Secrets become
`<SECRET>`; card, bank account and government ID numbers become `<CREDIT_CARD>`, `<US_SSN>` and so
on. Names, emails and phone numbers stay, so you can ask about them. If the check fails, the
document fails. Limits: detection is not perfect (a password without a digit, or in plain prose
such as "my password is ...", is not found), the original file is stored and downloaded unchanged,
and documents uploaded before this check must be deleted and uploaded again to be cleaned.

Follow-ups ("and abroad?") are read with the last three answers of the conversation, which the
browser sends along: if they give the question a meaning, it is completed and checked again.
Without a conversation it is blocked. The server stores no questions or answers.

Prompt Guard 2 is a gated model: accept Meta's licence on
[its page](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M), then set `HF_TOKEN` in
`.env`. Until it loads, chat answers 503 and `/api/health` reports `guardrails: error`. To run
without this one check, set `PROMPT_GUARD_PROVIDER=off`.

Documents uploaded before the guardrails, or before migration 005, have no such examples, so the
topical check skips them. Write them with `docker compose exec worker python -m app.worker.topics` (one Gemini
call per document plus one per 10 topics).

**Questions.** The question is encoded with both models, and one Pinecone search
fuses the dense and sparse results with RRF, always filtered to the asking user's own
chunks. The top 6 chunks go to the LLM as numbered sources. The answer streams back with
`[n]` citations that open the source file at the cited page. If nothing in your documents
matches, you get "not in your documents" without an LLM call.

**What Pinecone stores.** The text, headings, file names, page numbers and vectors of every chunk,
the sample questions and the overviews, with document and user ids. Secrets and critical personal
data are removed first; names, emails and phone numbers are not. Of a question it gets the vectors,
not the text. Original files and accounts stay on your server.

## Requirements

- Docker with Compose **2.24 or newer** (Docker Desktop on Windows/macOS is fine)
- About **6 GB of memory** for Docker. The stack uses about 3 GB once the models are
  loaded.
- About **15 GB of disk**: images about 8 GB (the worker's is the largest), models about 1.2 GB, plus your data.
- For local tests and tools: [uv](https://docs.astral.sh/uv/), Node 22+, Python 3.11+
- A **Pinecone** API key: https://app.pinecone.io. The free plan is enough to start (in January
  2027: 2 GB of data, 5 indexes, only region `us-east-1`).
- An LLM key: **Gemini** (free tier at https://aistudio.google.com/apikey) or OpenAI

## Quick start (development)

```sh
cp .env.example .env
```

Fill in `.env`:

| Variable | Value |
| --- | --- |
| `POSTGRES_PASSWORD` | Any strong password |
| `JWT_SECRET` | `python -c "import secrets; print(secrets.token_hex(32))"` |
| `PINECONE_API_KEY` | Your Pinecone key. The index `PINECONE_INDEX` is created at the first start. |
| `GEMINI_API_KEY` | Your Gemini key (`LLM_PROVIDER=gemini` and `LLM_MODEL=gemini-3.5-flash-lite` are already set) |

Then:

```sh
docker compose up -d --build                             # first build takes a while (torch, Docling)
docker compose run --rm backend alembic upgrade head     # create the tables (once, and after new migrations)
```

Open **http://localhost:8080**. Create an account, upload a PDF on the **Documents** tab,
wait for **Ready**, then ask about it on the **Chat** tab.

On first start the backend and worker download the embedding models and Docling's layout
models (about 1.2 GB) into the `model-cache` volume. Until the models are loaded,
`/api/health` returns 503; later starts reuse the cache.

Useful URLs in development:

| URL | What |
| --- | --- |
| http://localhost:8080 | The app (through the proxy) |
| http://localhost:8080/api/health | Readiness: db, redis, search (Pinecone), models, guardrails |
| http://localhost:8080/api/docs | API docs (development only) |
| `127.0.0.1:5433` | Postgres (user `rag`, db `rag`). Port 5433, because a native Postgres often owns 5432. |
| https://app.pinecone.io | The search index |

### Optional: Google and Microsoft sign-in

Set `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` and/or `MICROSOFT_CLIENT_ID` /
`MICROSOFT_CLIENT_SECRET` in `.env`, and register these redirect URIs with each provider:

```
http://localhost:8080/api/auth/oauth/google/callback
http://localhost:8080/api/auth/oauth/microsoft/callback
```

For Google, create a **Web application** client in Google Cloud Console → Google Auth
Platform → Clients. While the app is in "Testing", add your test users under Audience.
Providers without credentials are hidden on the login page. Accounts are never linked by
email: to add Google to an existing password account, sign in with the password and use
**Link Google account** on the Account tab.

## Configuration

All configuration is environment variables in `.env`, documented one by one in
[.env.example](.env.example). The app reads them through one settings class
(`services/backend/app/config.py`). A missing required value stops the service at startup
and names the variable. The most important ones:

| Variable | Purpose |
| --- | --- |
| `LLM_PROVIDER`, `LLM_MODEL` | `gemini` (`GEMINI_API_KEY`), `openai` (`OPENAI_API_KEY`) or `fake` (tests) |
| `LLM_APP_RPM`, `LLM_APP_TPM`, `LLM_APP_RPD` | The whole application (chat, document processing, evaluation judge): model calls per minute (14), tokens per minute (220,000), model calls per day until midnight Pacific time (450) |
| `LLM_USER_RPM`, `LLM_USER_TPM`, `LLM_USER_RPH` | Per user, for questions and uploads: model calls per minute (7), tokens per minute (100,000), model calls per hour (20). A question makes up to 4 calls, an upload up to 16 (usually 2). Uploads count toward the hour but are not stopped by it. |
| `APP_ENV` | `development` or `production` (Secure cookies, no `/api/docs`) |
| `PUBLIC_BASE_URL` | The public URL; SSO redirect URIs are built from it |
| `EMBEDDING_PROVIDER` | `local` (real models) or `fake` (tests, CI) |
| `DOCLING_OCR` | OCR for scanned PDF pages (slower on CPU) |
| `CHUNK_MAX_TOKENS`, `CHUNK_OVERLAP_TOKENS` | Chunk size limit (512) and overlap (0) |
| `CANDIDATES_PER_QUERY`, `RRF_K`, `CONTEXT_TOP_K` | Retrieval: candidates per sub-query (30), RRF constant (60), chunks sent to the LLM (6) |
| `HF_TOKEN` | Hugging Face token with access to Llama Prompt Guard 2 |
| `PROMPT_GUARD_PROVIDER` | `local`, `fake` (tests) or `off` |
| `TOPIC_BLOCK_BELOW`, `TOPIC_REWRITE_UP_TO` | Topical score: block below the first (0.45), let the LLM rewrite or block the question up to the second (0.6) |
| `TOPIC_MIN_SIMILARITY` | Similarity to a document's sample questions that gives a score of 0.5 (0.5) |
| `MIN_DENSE_SIMILARITY` | No-answer guard: below this cosine similarity, answer "not in your documents" (0.45) |
| `MAX_UPLOAD_MB`, `MAX_PAGES` | Upload limits (50 MB, 500 pages) |

Changing an embedding model needs a new search index (`chunks_v2`), a reindex, and an
alias switch. The backend refuses to start if `DENSE_DIM` does not match the index.

## Development workflow

The development override bind-mounts the whole `services/backend` and `services/frontend`
folders, so **code changes never need an image rebuild**:

| You change… | What to do |
| --- | --- |
| Python or TypeScript code, config files | Nothing: uvicorn, the Celery worker and Vite reload by themselves |
| Python dependencies (`uv add …` in `services/backend`) | `docker compose restart backend worker` |
| npm dependencies (`npm install …` in `services/frontend`) | `docker compose restart frontend` |
| A Dockerfile | `docker compose up -d --build` |
| `deploy/nginx.conf` | `docker compose exec proxy nginx -s reload` |
| A database model | `cd services/backend && uv run alembic revision -m "…"`, edit it, then migrate |

The containers keep their own installed packages (`/opt/venv`, a `node_modules` volume), so
your host's `.venv` and `node_modules` never mix with the Linux ones. After a local
`uv add` or `uv remove`, run `uv sync --extra ingest` so Docling stays installed for the
tests.

### Secret scan before each commit

[Betterleaks](https://github.com/betterleaks/betterleaks) checks staged files for passwords and
keys. Turn it on once per clone:

```sh
cd services/backend
uv run pre-commit install
```

CI runs the same scan over the whole history (`.github/workflows/secrets.yml`). For a made-up
value, add a `betterleaks:allow` comment to its line, or an exception in
[.betterleaks.toml](.betterleaks.toml). If a real key was committed, revoke it first: deleting it
in a later commit does not remove it from the history.

## Daily commands

`make` shortcuts are listed first. Without `make` (for example on Windows), run the command
next to each one.

| `make …` | Command | What |
| --- | --- | --- |
| `up` | `docker compose up --build` | Start everything (development) |
| `down` | `docker compose down` | Stop (keeps data) |
| `logs s=backend` | `docker compose logs -f backend` | Follow one service's logs (JSON lines with request ids) |
| `migrate` | `docker compose run --rm backend alembic upgrade head` | Apply database migrations |
| `search-init` | `docker compose run --rm backend python -m app.search.setup` | Create the search index, alias and pipeline (the backend also does this at startup) |
| `test` | see [Testing](#testing) | Backend tests + frontend lint, type check, tests |
| `lint` | `uv run ruff check .` / `npm run lint` | Lint backend, eval scripts and frontend |
| `scan-secrets` | see the [Makefile](Makefile) | Betterleaks over the whole Git history, as in CI |
| `eval` | `python eval/run_eval.py` | Retrieval hit rate and latency |
| `e2e` | `python eval/e2e.py` | Upload → ready → cited answer, against the running stack |
| `reset-db` | `docker compose down -v` | **Deletes all volumes** (db, index, uploads, models); asks first |

## The Compose files

| File | Loaded | Contains |
| --- | --- | --- |
| `docker-compose.yml` | Always | All seven services, volumes, health checks, the environment each service gets. Only the proxy publishes a port (8080). |
| `docker-compose.override.yml` | Automatically by `docker compose up` (development) | Bind mounts and hot reload, dependency sync at start, and localhost-only ports for the backend (8000), Postgres (5433) and Redis (6379). |
| `docker-compose.staging.yml` | Only with `-f` (staging) | The production setup with smaller memory limits, on port 8081 (`STAGING_PORT`), as its own Compose project with its own volumes. |
| `docker-compose.prod.yml` | Only with `-f` (production) | Images from GHCR tagged with a commit SHA, restart policies, resource limits, Caddy for HTTPS on ports 80 and 443, and production sizing: 1 API process and 1 worker container. |

```sh
docker compose up -d                                                         # development
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --no-build   # production
docker compose --env-file .env.staging -f docker-compose.yml -f docker-compose.staging.yml up -d --build   # staging
```

`.github/ci/docker-compose.e2e.yml` is a small CI-only override used by the end-to-end
workflow.

## Testing

Start the development stack first: backend tests use the real Postgres and Redis.
They create a `rag_test` database, use Redis database 15 (also for a fake search index) and never
touch your data. `uv run pytest -m pinecone` checks the search code on a temporary index in your
Pinecone account, which it deletes afterwards. Tests never call an LLM or download models: they use fake encoders and a fake LLM.

```sh
cd services/backend
uv sync --locked --extra ingest
uv run ruff check . && uv run ruff format --check .
uv run pytest              # about 110 tests, about 1–2 minutes
uv run pytest -m slow      # real Docling, BGE tokenizer and OCR (downloads models once)

cd ../frontend
npm ci
npm run lint && npm run typecheck && npm test
```

| Suite | Covers |
| --- | --- |
| Backend unit | Settings, sparse token maps, hybrid query building (owner filter on both sub-queries), prompts and citations, chunk splitting at every level, worker retry rules |
| Backend API | Register/login/logout, sessions, rate limits, request ids, uploads (202/409/413/415), ownership (404 for other users' documents), chat (answers, streaming, no-answer, debug ranks, scoping to one document) |
| Backend SSO | A fake OpenID provider: valid sign-in, bad state, wrong audience, expired token, wrong nonce, bad signature, Microsoft tenant rules, every linking rule |
| Backend search and ingest | Index/alias/RRF setup, a user only retrieves their own chunks, Docling conversion, removal of secrets and critical PII, re-ingestion without duplicates, corrupt files |
| Frontend (Vitest) | The API client always sends the session cookie; documents list statuses; citations show file and pages |
| End to end | `eval/e2e.py` against a full stack |

## Evaluation

`eval/` holds a small retrieval benchmark that runs against a running stack:

| File | What it is |
| --- | --- |
| `sample.pdf` | A 3-page employee handbook (regenerate with `python eval/make_sample.py`) |
| `distractor.md` | A second document with overlapping vocabulary, so a "hit" means something |
| `questions.jsonl` | 5 questions, each with the expected document, page, and answer notes |
| `golden.jsonl` | 33 golden cases for the offline evaluation: reference answer and sources, with edge cases (distractor, multi-hop, paraphrase, typos, false premise, unanswerable) |

```sh
python eval/run_eval.py               # options: --base-url, --email, --password, --k
```

It signs in as an eval user, uploads both documents once, and asks every question. A
question is a **hit** when one of the top 5 retrieved chunks comes from the expected
document and covers the expected page. It prints each answer, the **hit rate @5**, and the
**average latency** (end to end, and retrieval only). Standard library only: no install
needed. Example result with Gemini: hit rate 5/5, about 3.7 s average latency, of which
retrieval is about 0.14 s.

### Admin evaluation dashboard

Admins get an **Admin** tab with the evaluation dashboard, with buttons to switch between
two modes, scored with DeepEval:

- **Offline** (golden set, with reference answers): context recall and context precision
  (retriever); faithfulness, answer relevance and answer correctness (generator).
- **Online** (live chats, no reference answer): contextual relevancy and the no-answer rate
  (retriever); faithfulness and answer relevance (generator).

Each metric is a small chart of its score over time (shared 0–1 axis, hover or arrow keys
for each run) with the latest value and the change since the previous run; **Show table**
lists the same values and the recent runs. Online scoring is not built yet.

**Offline runs** start from the panel (**Run evaluation**) and run in the `evaluator`
container. It asks the app every golden question as the eval user (`EVAL_USER_EMAIL`,
`EVAL_USER_PASSWORD`; the dev override sets the password), then DeepEval scores each
answer with Gemini as the judge (`EVAL_JUDGE_MODEL`, default `LLM_MODEL`). Pick the whole
set or some categories; only whole-set runs go on the charts.

Runs spend the Gemini free tier (about 500 requests a day, shared with the app), so:

- the panel shows the estimated calls before a run starts (about 265 for the whole set:
  one answer per case plus 8 judge calls per answerable case) and the calls used today;
- the app's usage limits apply to the run too: it waits for the limits per minute and hour, so
  the 33 answers of a whole-set run take at least about an hour, and stops at the application's
  daily limit (`LLM_APP_RPD`, 450);
- one run at a time; a run stops at `EVAL_MAX_CALLS_PER_RUN` (300) and no run starts once
  the evaluator has made `EVAL_DAILY_CALL_CAP` (350) calls that day (Pacific time, when
  Gemini's quota resets); calls are paced to `EVAL_RPM` (8 per minute);
- a run that stops (limit, daily cap, a Gemini 429, a restart) keeps what it scored and
  can be **resumed**; judge replies are cached in the `eval-cache` volume, so a resumed or
  repeated run never pays twice for the same prompt.

An older results file from the standalone script can be imported (no Gemini calls):
`docker compose exec evaluator python -m evaluator.import_results /data/eval/results/<file>.jsonl`.

A user becomes an admin only from the command line (they must have signed in once):

```sh
docker compose exec backend python -m app.admin grant you@example.org   # also: revoke EMAIL, list
```

## Continuous integration

Five GitHub Actions workflows live in `.github/workflows/`:

| Workflow | Runs on | Does |
| --- | --- | --- |
| `backend.yml` | Pull requests changing `services/backend/`; every push to `develop`, `staging` and `main` | uv (locked, cached), ruff, pytest against Postgres and Redis service containers. On `main`: builds and pushes `rag-api` and `rag-worker`. |
| `frontend.yml` | Pull requests changing `services/frontend/`; every push to `develop`, `staging` and `main` | `npm ci`, lint (oxlint), type check, Vitest. On `main`: builds and pushes `rag-frontend`. |
| `evaluator.yml` | Pull requests changing `services/evaluator/` or `eval/golden.jsonl`; every push to `develop`, `staging` and `main` | uv (locked), ruff, pytest (fakes only). On `main`: builds and pushes `rag-evaluator`. |
| `e2e.yml` | Pull requests touching services, deploy, eval or Compose | Full stack with fake providers, real Docling on `eval/sample.pdf` (models cached between runs), `eval/e2e.py`. Logs are attached on failure. |
| `slow-tests.yml` | Mondays and on demand | `pytest -m slow`: real Docling models, tokenizer, OCR |

Pull requests run checks only. Images are pushed only after a merge to `main`, to
`ghcr.io/<owner>/rag-{api,worker,frontend,evaluator}:<commit-sha>`. Once all four exist for the
newest commit, `release.yml` points their `latest` tag at it. Every merge builds
all four, because production uses one `TAG` for all of them. Check the workflow files locally with `make lint-workflows`.

## Branches

| Branch | For |
| --- | --- |
| `develop` | Daily work: push code here. |
| `staging` | Testing a deployment: merge `develop` into it, then deploy it with the staging Compose file. |
| `main` | Released code: merge `staging` into it. CI then publishes the images production uses. |

The backend, frontend, evaluator and secret checks run on every push to these branches. The end-to-end
test runs on pull requests only.

## Deploying to staging

Staging runs the production images with production settings (Secure cookies, no API docs).

1. **Write `.env.staging`** (git-ignored). Start from `.env.example` and set `PUBLIC_BASE_URL`
   (`http://localhost:8081` on your own machine), `GH_OWNER`, `TAG`, the LLM key, and a
   `POSTGRES_PASSWORD` and `JWT_SECRET` that are not the production ones.
2. **Choose the images.** To test the `staging` branch, check it out and set `TAG` to its commit
   SHA (`git rev-parse HEAD`); the images are built on that machine. To test images already on
   GHCR, set `TAG` to their SHA, and use `$S pull` and `--no-build` instead of `$S build`.
3. **Migrate, then start:**
   ```sh
   S="docker compose --env-file .env.staging -f docker-compose.yml -f docker-compose.staging.yml"
   $S build
   $S run --rm backend alembic upgrade head
   $S up -d
   ```
4. **Open** http://localhost:8081. On a server, put HTTPS in front as for production: cookies are
   `Secure`, so sign-in works only over HTTPS or on `localhost`.

`$S down` stops it, and `$S down -v` also deletes the staging data. On a machine with less than
16 GB, stop the development stack first (`docker compose stop`).

## Deploying to production

Production runs the same images that CI built and pushed to GHCR.

1. **Prepare a server.** Install Docker and Compose 2.24+. Give it at least
   12 GB of memory; the production file allows the backend 4 GB and the worker 8 GB.
2. **Copy the files** the stack needs: `docker-compose.yml`, `docker-compose.prod.yml`,
   `deploy/nginx.conf`, `deploy/Caddyfile`, and a production `.env`.
3. **Log in to GHCR** if the packages are private:
   `echo $TOKEN | docker login ghcr.io -u <user> --password-stdin`, using a token with
   `read:packages`.
4. **Write the production `.env`.** Start from `.env.example` and set:
   - `APP_ENV=production` (Secure cookies, no API docs)
   - `SITE_DOMAIN=your.domain` and `PUBLIC_BASE_URL=https://your.domain`
   - new, strong `POSTGRES_PASSWORD` and `JWT_SECRET`
   - your LLM key, `PINECONE_API_KEY`, and a `PINECONE_INDEX` that no other environment uses
   - `GH_OWNER` (your GitHub user or organization, lowercase), and `TAG`: empty for the
     newest images of `main` (`latest`), or the full commit SHA to deploy
5. **Migrate, then start:**
   ```sh
   P="docker compose -f docker-compose.yml -f docker-compose.prod.yml"
   $P pull
   $P run --rm backend alembic upgrade head
   $P up -d --no-build
   ```
   Only Caddy's ports, 80 and 443, are published. The backend creates the search index on first start and
   downloads the models into `model-cache`. Watch `/api/health` until it reports `ok`.
6. **HTTPS:** point the domain to the server and open ports 80 and 443 before step 5. Caddy then
   gets the certificate, renews it, and redirects HTTP to HTTPS. Look for `certificate obtained
   successfully` in `$P logs caddy`. Production cookies are `Secure`, so sign-in only works over
   HTTPS. Keep the `caddy-data` volume: it holds the certificate, and new ones are rate limited.
7. **SSO:** register `https://your.domain/api/auth/oauth/{google,microsoft}/callback` with
   each provider. For Google, publish the app (Audience) so any user can sign in.
8. **Update** to a new version: with an empty `TAG`, repeat step 5 (`$P pull` fetches the new
   `latest`); otherwise set `TAG` to the new commit SHA first. To roll back, set `TAG` to an
   older SHA; the package page on GitHub shows which SHA `latest` is.
   Migrations run before the new containers start.
9. **Back up** the `pgdata` volume (`pg_dump`) and the `uploads` volume. The search
   index can be rebuilt from them: `python -m app.worker.reindex` in the worker. `model-cache` is downloaded again
   automatically.

Sizing: production runs **1 API process** (it serves many requests at once; each extra
process holds another copy of the encoders, about 0.6 GB) and **1 worker container**
(one document at a time; scale with `replicas`).

Before using the Gemini **free tier** with real documents, note that Google may use free-tier
requests to improve its products. Use a paid key for confidential content.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `/api/health` is 503 for a while after start | The models are still loading or downloading. The `models` check turns `ok` when done. |
| The backend stops with "PINECONE_API_KEY is required" | Set the key in `.env`, then `docker compose up -d`. |
| Older documents are "ready" but never found | The search index is new or empty. Queue them again: `docker compose exec worker python -m app.worker.reindex` (parses every file again and uses LLM calls). |
| Port 5432 already in use | Development already uses 5433 for Postgres. Another service may own 8080: change the proxy port in `docker-compose.yml`. |
| Hot reload does nothing on Windows/macOS | File events do not cross bind mounts; the override enables polling. Keep `WATCHFILES_FORCE_POLLING` and `VITE_USE_POLLING`. |
| Chat says "The language model is unavailable" | Check `LLM_PROVIDER`, `LLM_MODEL` and the key in `.env`, then run `docker compose up -d backend`. The backend log has the reason with the request id. |
| Chat says a limit was reached, or that the assistant is busy (HTTP 429) | The per-user or application-wide limits that protect the Gemini quota. Wait the time shown, or raise the `LLM_*` limits in `.env` if your quota allows it. |
| A PDF ends as "failed" | The message says why (damaged, password-protected, too many pages). Scanned PDFs need `DOCLING_OCR=true`. |
| Docker build fails waiting for a lock | Builds share the uv cache with `sharing=locked`. Keep that in the Dockerfile. |
| Files show CRLF changes | `.gitattributes` forces LF; keep it. CRLF breaks the Makefile and files mounted into containers. |

## Repository layout

```
services/backend/      FastAPI API and Celery worker (one uv project, one Dockerfile)
  app/                 api, auth, db, rag (parsing, chunking, embeddings, retrieval, rerank, generation),
                       clients (LLM), search, storage, worker
  migrations/          Alembic
  tests/               pytest (fixtures, fake OIDC provider)
services/frontend/     React + TypeScript + Vite (Vitest tests next to the code)
services/evaluator/    Offline evaluation worker (DeepEval; its own uv project and Dockerfile)
deploy/nginx.conf      The proxy
deploy/Caddyfile       HTTPS in production
eval/                  Sample data, evaluation and end-to-end scripts
.github/               CI workflows and the CI Compose override
docs/                  Specification and decisions
```
