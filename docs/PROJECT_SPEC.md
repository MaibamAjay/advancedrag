# Advanced RAG platform: project base spec

Dec 18, 2026 · @Maibam Ajay Meitei

## Goal and scope

This spec tells Claude Code to build the **project base** of an advanced RAG platform: a runnable monorepo where every service starts with one `docker compose up`, talks to the others, and runs one thin end-to-end slice (sign in, upload a document, ask a question, get a cited answer).

How to use it: save this doc as `docs/PROJECT_SPEC.md` in an empty repo, then tell Claude Code: *“Read docs/PROJECT\_SPEC.md and build milestone 1. Stop after each milestone and show me how to verify it.”* Work one milestone at a time (see Build order).

**In scope for the base**

- Monorepo layout, Dockerfiles, Compose files (base, dev override, prod), `.env.example`, uv for all Python tooling
- Services: Nginx proxy, React frontend, FastAPI backend, Celery ingestion worker, Postgres, OpenSearch, Redis
- Thin working RAG slice: upload → Docling parse → chunk → hybrid embeddings (dense + sparse) → index in OpenSearch; question → OpenSearch hybrid query → LLM answer with citations
- Auth: email/password plus Google and Microsoft SSO; middleware, health checks, tests, one CI workflow per service

**Not in scope yet:** reranking (a separate reranker service comes later), agentic or multi-step retrieval, knowledge graphs, multi-tenancy beyond per-user ownership, Kubernetes. The structure must leave room for these without a rewrite.

## Architecture

Seven containers run the platform. The browser talks only to the proxy; everything else sits on the private Compose network.

*Diagram: Only the proxy faces the browser; every other service stays private (service architecture · 7 containers)*

Postgres holds users, SSO identities, documents and job status; OpenSearch holds the chunks with their dense and sparse vectors and runs the hybrid search. The backend and worker are built from one Dockerfile and share the `uploads` and `model-cache` volumes. The worker runs Docling and both embedding models on documents; the backend loads the same models to encode queries. There is no reranker yet; the pipeline keeps a no-op rerank hook so a reranker service can be added later.

## Tech stack and key decisions

Pick the latest stable version of each tool at build time and pin it (exact versions in uv.lock and package-lock.json, image tags like `postgres:16`, never `latest`).

| Area | Choice | Why |
| --- | --- | --- |
| Backend API | Python 3.12, FastAPI, Pydantic v2, pydantic-settings | Typed, async, matches existing skills |
| Database access | SQLAlchemy 2.0 + Alembic migrations, psycopg 3 | Async in the API, sync in the worker, same models |
| Database | Postgres 16 (`postgres:16` image) | Users, SSO identities, documents and job status; transactions and migrations |
| Search engine | *Replaced by Pinecone on 2027-01-02, here and below: see DECISIONS.md.* **OpenSearch 3.x** (`opensearchproject/opensearch`, pinned): `knn_vector` (HNSW) for dense, `rank_features` for sparse, `hybrid` query with an RRF search pipeline | Built-in hybrid search and neural sparse support (the sparse model comes from the OpenSearch project); scales separately from Postgres |
| Queue / background jobs | Redis 7 + Celery | Ingestion runs outside the request path |
| Ingestion parsing | **Docling** (`DocumentConverter`) for PDF, DOCX, PPTX, HTML, Markdown and text; Docling `HierarchicalChunker` for structural chunks, then recursive splitting to 512 tokens | Layout, tables, reading order and OCR in one library; structure-aware chunks |
| Embeddings (hybrid) | Dense: `BAAI/bge-base-en-v1.5` (768 dims). Sparse: `opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill`. Both run locally on CPU through sentence-transformers 5+ | Dense catches meaning, sparse catches exact terms; the sparse model is inference-free on the query side (tokenizer + IDF weights) |
| LLM | Provider behind an interface; default OpenAI, model set by `LLM_MODEL` | Swappable without touching pipeline code |
| Frontend | React + TypeScript + Vite | Fast dev server, static build for prod |
| Proxy | Nginx | One entry point; `/` and `/api/` routing |
| File storage | Storage interface; local named volume `uploads` now, S3-compatible later | Backend and worker share files without passing bytes through Redis |
| Python tooling | **uv**: `pyproject.toml` + committed `uv.lock` per Python service, no `requirements.txt`; ruff (lint/format), pytest | One fast tool for venvs, locking, installs and running commands |
| CI | GitHub Actions, images pushed to GHCR, tagged with the commit SHA | One workflow per service |

## Monorepo structure

One repo, one folder per service. Python services are uv projects (`pyproject.toml` + `uv.lock`); there are no `requirements.txt` files anywhere. Create exactly this layout:

```
rag-platform/
├── services/
│   ├── frontend/                 # React + Vite + TS
│   │   ├── src/
│   │   ├── package.json
│   │   ├── nginx-spa.conf        # prod static server (SPA fallback)
│   │   └── Dockerfile            # targets: dev, prod
│   └── backend/                  # FastAPI API + Celery worker (one uv project)
│       ├── app/
│       │   ├── main.py           # app factory, middleware, routers
│       │   ├── config.py         # pydantic-settings
│       │   ├── db/               # engine, session, models
│       │   ├── auth/             # hashing, tokens, get_current_user
│       │   ├── api/              # routers: auth, documents, chat, health
│       │   ├── rag/
│       │   │   ├── parsing.py    # Docling converter (worker only)
│       │   │   ├── chunking.py   # structural chunks + recursive split (worker only)
│       │   │   ├── embeddings.py # dense + sparse encoders, fake encoders
│       │   │   ├── retrieval.py  # builds the OpenSearch hybrid query, maps hits
│       │   │   ├── rerank.py     # no-op hook for a future reranker
│       │   │   └── generation.py # prompt, LLM call, citations
│       │   ├── clients/          # LLM provider interface + OpenAI impl
│       │   ├── search/           # OpenSearch client, index mapping + RRF pipeline setup
│       │   ├── storage/          # file storage interface + local impl
│       │   └── worker/           # celery_app.py, tasks.py
│       ├── migrations/           # Alembic
│       ├── tests/
│       ├── pyproject.toml        # deps; extra "ingest" = docling
│       ├── uv.lock               # committed
│       ├── .python-version       # 3.12
│       └── Dockerfile            # targets: api, worker
├── deploy/
│   └── nginx.conf                # the proxy
├── eval/                         # uv script: golden questions + eval
├── docs/PROJECT_SPEC.md          # this document
├── .github/workflows/            # frontend.yml, backend.yml, e2e.yml
├── docker-compose.yml            # base: shared by every environment
├── docker-compose.override.yml   # dev only (auto-loaded)
├── docker-compose.prod.yml       # prod only (loaded with -f)
├── .env.example
├── .gitignore
├── Makefile                      # shortcuts: up, down, test, migrate, lint
└── README.md
```

Parsing and chunking code imports Docling, so only the worker image installs it (the `ingest` extra). The API image must import nothing from `parsing.py` or `chunking.py`. Each service has its own `.dockerignore` that excludes `.venv`, `node_modules`, `.git` and `.env`.

## Service specs

Seven containers in the base setup, one per Compose service. Only `proxy` publishes a port outside dev.

| Service | Image source | Listens on | Purpose |
| --- | --- | --- | --- |
| `proxy` | `nginx` | 80 | Routes `/api/` → backend, `/` → frontend |
| `frontend` | `services/frontend` | 80 | UI (Vite dev server in dev, static Nginx in prod) |
| `backend` | `services/backend`, target `api` | 8000 | REST API, auth, query encoding, hybrid search, answer generation |
| `worker` | `services/backend`, target `worker` | — | Celery: Docling parsing, chunking, dense + sparse embedding, indexing |
| `db` | `postgres:16` | 5432 | Users, SSO identities, documents, job status |
| `opensearch` | `opensearchproject/opensearch:3.x` (pinned) | 9200 | Chunk index with dense and sparse vectors; hybrid search |
| `redis` | `redis:7` | 6379 | Celery broker and result backend |

### Backend API (all routes under `/api`)

| Method + path | Auth | Does |
| --- | --- | --- |
| `GET /api/health` | public | Readiness: 200 when DB, Redis, OpenSearch (index and pipeline present) and the embedding models are ready, otherwise 503 |
| `POST /api/auth/register` | public | Create user (email, password) |
| `POST /api/auth/login` | public | Set HttpOnly session cookie (JWT) |
| `GET /api/auth/providers` | public | List enabled SSO providers (`google`, `microsoft`) for the login page |
| `GET /api/auth/oauth/{provider}/login` | public | Start the OIDC authorization code flow with PKCE; redirect to Google or Microsoft |
| `GET /api/auth/oauth/{provider}/callback` | public | Check state, exchange the code, validate the ID token, find, link or create the user, set the session cookie, redirect to `/` |
| `POST /api/auth/logout` | user | Clear cookie |
| `GET /api/auth/me` | user | Current user, with linked SSO providers |
| `POST /api/documents` | user | Multipart upload → save file → create row (`queued`) → enqueue job → `202` + document |
| `GET /api/documents` | user | List own documents with status |
| `GET /api/documents/{id}` | owner | One document + status + error |
| `DELETE /api/documents/{id}` | owner | Delete document, chunks, file |
| `POST /api/chat` | user | Question → answer + citations; streams with Server-Sent Events when `stream=true` |

Every route returns typed Pydantic responses, and FastAPI’s `/api/docs` stays enabled in dev only.

### Data model (Alembic migration 001)

- `users`: id (UUID), email (unique), password\_hash (nullable: SSO-only users have none), display\_name, created\_at
- `user_identities`: id, user\_id → users (cascade delete), provider (`google` | `microsoft`), subject (the ID token’s `sub`), tenant\_id (Microsoft `tid`, else null), email, created\_at; unique (provider, subject)
- `documents`: id, owner\_id → users, filename, content\_type, size\_bytes, storage\_key, sha256, status (`queued` | `processing` | `ready` | `failed`), error, page\_count, chunk\_count, created\_at, updated\_at; unique (owner\_id, sha256) so re-uploads are detected
- Chunks are not stored in Postgres; they live in OpenSearch (below).

### Search index (OpenSearch)

- Index `chunks_v1` behind the alias `chunks` (so a new mapping can be built and swapped in later). Settings: `index.knn: true`, 1 shard, 0 replicas in dev.
- Document id `{document_id}:{chunk_index}`. Fields: `document_id`, `owner_id`, `filename` (keyword); `chunk_index`, `page_from`, `page_to`, `token_count` (integer); `headings` (keyword); `text` (text, shown in citations); `context_text` (text, the embedded text); `dense_embedding` (`knn_vector`, dimension 768, HNSW, `space_type: cosinesimil`); `sparse_embedding` (`rank_features`).
- Search pipeline `hybrid-rrf` with a `score-ranker-processor` using the `rrf` technique and `rank_constant` from `RRF_K`.
- `app/search/setup.py` creates the index, alias and pipeline if missing; the backend runs it at startup and `make search-init` runs it by hand. A mapping change means a new `chunks_v2` index, reindex, then move the alias.

### Worker

- One task: `ingest_document(document_id)`. The job carries only the id; the worker loads the row and reads the file from storage.
- Docling and both embedding models load once per worker process (Celery `worker_process_init`), never per task.
- Settings: `task_acks_late=True`, `worker_prefetch_multiplier=1`, time limit 1800 s (Docling with OCR is slow on CPU), 3 retries with backoff, `--concurrency=1`.
- Idempotent: one transaction deletes existing chunks for the document and inserts the new ones, so a retried job never duplicates chunks.
- Sets status `processing` → `ready`, or `failed` with the error message; records `page_count`.

### Embedding models (hybrid)

- `app/rag/embeddings.py` defines two interfaces, `DenseEncoder` and `SparseEncoder`, each with `encode_documents(texts)` and `encode_query(text)`. Implementations: `local` (sentence-transformers) and `fake` (deterministic, for tests).
- **Dense**: `SentenceTransformer("BAAI/bge-base-en-v1.5")`, 768 dims, `normalize_embeddings=True`. Queries get the BGE retrieval prefix from `DENSE_QUERY_PREFIX` (default ` Represent this sentence for searching relevant passages:  `); documents get none.
- **Sparse**: `sentence_transformers.SparseEncoder("opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill")`. The worker runs `encode_document` (the neural model); the backend runs `encode_query`, which is inference-free (tokenizer + IDF weights), so query encoding is cheap.
- Sparse output is converted to a token → weight map (token strings, as `rank_features` and the `neural_sparse` query expect). Drop special tokens (`[CLS]`, `[SEP]`, `[PAD]`) and zero weights. `SPARSE_DOC_TOP_K` (default 0 = keep all) can prune document maps if the index grows too large.
- Both models load once at startup (FastAPI lifespan in the backend). `/api/health` returns 503 until they are loaded, and the Compose healthcheck waits for it.
- PyTorch comes from the CPU-only wheel index (set in `pyproject.toml` with `[tool.uv.sources]`), so images do not pull CUDA. Model files are cached in the `model-cache` volume (`HF_HOME=/models`).

### Frontend

- Pages: login/register (email and password, plus “Continue with Google” and “Continue with Microsoft” buttons shown only for providers that `/api/auth/providers` returns), documents (upload with drag-and-drop, list with live status by polling every 3 s), chat (question box, streamed answer, numbered citations that show the source filename and page).
- SSO buttons are plain links to `/api/auth/oauth/{provider}/login` (a full-page redirect, not `fetch`). An `?error=` on return shows a readable message.
- Calls only relative `/api/...` URLs with `credentials: "include"`. No backend URL is configured in the frontend.
- Minimal styling; function over looks in the base.

## RAG pipeline

The base runs Docling ingestion and hybrid (dense + sparse) retrieval, with no reranker. Every stage sits behind a small function or class in `app/rag/`, so later upgrades (query rewriting, a reranker service) replace one piece without touching the rest. All numbers below come from settings, not constants in code.

### Ingestion (worker)

1. **Load** the file from storage by `storage_key`.
2. **Convert with Docling** (`DocumentConverter`): PDF with layout, reading order and table structure, and OCR for scanned pages when `DOCLING_OCR=true`; DOCX, PPTX, HTML and Markdown; `.txt` is read as Markdown. Reject other types at upload with `415`. Limits: `MAX_UPLOAD_MB=50`, `MAX_PAGES=500`.
   - **Remove secrets and critical PII** from the whole converted document, before chunking (Betterleaks and Presidio, `app/rag/redaction.py`). If the check fails, the document is `failed`.
3. **Structural chunking**: run Docling’s `HierarchicalChunker` on the converted document. A chunk follows the document’s own structure: the paragraphs of one section under their heading path, a whole list, or a whole table (serialized as Markdown). Text inside a picture (a PDF chart’s title and labels) follows the picture’s caption. A chunk never crosses a section boundary.
4. **Recursive splitting for oversized chunks**: count each chunk’s tokens with the `BAAI/bge-base-en-v1.5` tokenizer, on the text that gets embedded (headings + text, special tokens included). If it is over `CHUNK_MAX_TOKENS=512`, split the text recursively, stopping as soon as every piece fits:
   - paragraphs (blank lines) → lines → sentences → words; a single word that is still too long is cut by tokens
   - the budget for the text is 512 minus the heading tokens and the special tokens, so the headings always fit
   - tables are split by rows instead, repeating the header row in every piece
   - every piece keeps its parent’s headings and page range; no overlap between pieces (`CHUNK_OVERLAP_TOKENS=0`, configurable)
   - small chunks are not merged in the base
5. **Keep per chunk**: `text`, `context_text` (headings + text, the embedded text), headings, `page_from` / `page_to`, `token_count`. Code lives in `app/rag/chunking.py` as two functions, `structural_chunks(doc)` and `split_to_fit(chunk, max_tokens)`, so each can be tested alone.
6. **Embed** `context_text` with both encoders in batches of `EMBED_BATCH_SIZE=32`: dense (normalized) and sparse (token → weight map).
7. **Index**: delete the document’s old chunks (`delete_by_query` on `document_id`), bulk-index the new ones into the `chunks` alias, then set `status=ready` and `chunk_count` in Postgres. A bulk error marks the document `failed`.

### Query (backend, `POST /api/chat`)

1. **Query rewriting hook**: an interface that returns the question unchanged in the base.
2. **Encode the query** twice: dense with the BGE query prefix, and sparse with the inference-free query encoder (token → weight map).
3. **Hybrid search in OpenSearch**: one `hybrid` query against the `chunks` alias with `search_pipeline=hybrid-rrf`, `size=CONTEXT_TOP_K` (6), and vectors excluded from `_source`. Sub-query 1 is a `knn` query on `dense_embedding` with `k=CANDIDATES_PER_QUERY` (30); sub-query 2 is a `neural_sparse` query on `sparse_embedding` with `query_tokens`. Both carry a `term` filter on `owner_id` (inside `knn.filter`, and in a `bool.filter` around the sparse query). The pipeline fuses the two ranked lists with RRF.
4. **Rerank hook**: a no-op that returns the fused list unchanged. The response includes `reranked: false`. A reranker service plugs in here later.
5. **No-answer guard**: when nothing is retrieved (no documents, or no match), answer that the documents do not contain it, without calling the LLM.
6. **Generate**: prompt with the numbered chunks (`[1]`…`[6]`, each with filename, headings and pages) and an instruction to answer only from them and cite like `[2]`. Stream tokens with SSE when `stream=true`.
7. **Respond** with `answer`, `citations` (number, document id, filename, page range, snippet), and timings in ms (`encode`, `search`, `generation`). In debug mode, also run the two sub-queries separately and return each cited chunk’s dense and sparse rank, for tuning.

### Evaluation hook

`eval/` holds `questions.jsonl` (question, expected document, expected answer notes) and `run_eval.py`, which calls the API and reports retrieval hit rate at k=5 and average latency. Five sample questions over a sample document are enough for the base.

## Docker and Compose

Three Compose files: the **base** holds what every environment shares, the **override** adds dev-only settings and loads automatically, and the **prod** file adds production-only settings and is loaded with `-f`.

```
dev:   docker compose up                       (base + override)
prod:  docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --no-build
```

### Dockerfiles

- **backend** (build context `services/backend`): one Dockerfile, two targets. `api` installs the base dependencies; `worker` adds the `ingest` extra (Docling) and the system libraries Docling needs. Both use uv with a locked install, run as a non-root user, and own `/models` and `/data/uploads` so the named volumes are writable.
- **frontend**: multi-stage. `dev` target runs `npm run dev -- --host 0.0.0.0 --port 80`; `build` target runs `npm run build`; `prod` target is `nginx:alpine` serving `dist/` with `nginx-spa.conf` (`try_files $uri /index.html`). Both targets listen on port 80, so the proxy config is the same in every environment.

```dockerfile
# services/backend/Dockerfile
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:<pinned-version> /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0 \
    HF_HOME=/models PATH="/app/.venv/bin:$PATH"
WORKDIR /app

FROM base AS api
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS worker
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra ingest --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra ingest
CMD ["celery", "-A", "app.worker.celery_app", "worker", "--concurrency=1", "--loglevel=info"]
```

(Add the non-root user and the `/models`, `/data/uploads` ownership in `base`.) Key parts of `pyproject.toml`:

```toml
[project]
name = "rag-backend"
requires-python = ">=3.12,<3.13"
dependencies = [
  "fastapi", "uvicorn[standard]", "pydantic-settings", "python-multipart",
  "sqlalchemy[asyncio]", "psycopg[binary]", "alembic", "opensearch-py[async]",
  "celery[redis]", "httpx", "argon2-cffi", "pyjwt", "authlib", "itsdangerous", "openai",
  "sentence-transformers>=5", "torch",
]

[project.optional-dependencies]
ingest = ["docling"]

[dependency-groups]
dev = ["pytest", "pytest-asyncio", "ruff"]

[tool.uv.sources]
torch = [{ index = "pytorch-cpu" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

Add dependencies only with `uv add` (`uv add --optional ingest ...` for worker-only packages, `uv add --dev ...` for tools); never edit `uv.lock` by hand.

### Proxy (`deploy/nginx.conf`)

- `client_max_body_size 50m`
- `location /api/` → `proxy_pass http://backend:8000;` (keeps the `/api` prefix), with `Host`, `X-Forwarded-For`, `X-Request-ID` headers, `proxy_read_timeout 120s`, and `proxy_buffering off` so streamed answers arrive token by token
- `location /` → `proxy_pass http://frontend:80;` with the WebSocket upgrade headers that Vite hot reload needs

### `docker-compose.yml` (base)

```yaml
x-app-env: &app-env
  DATABASE_URL: postgresql+psycopg://rag:${POSTGRES_PASSWORD:?set in .env}@db:5432/rag
  REDIS_URL: redis://redis:6379/0
  OPENSEARCH_URL: http://opensearch:9200
  OPENSEARCH_INDEX: chunks
  OPENSEARCH_PIPELINE: hybrid-rrf
  APP_ENV: ${APP_ENV:-development}
  LOG_LEVEL: ${LOG_LEVEL:-info}
  STORAGE_DIR: /data/uploads
  HF_HOME: /models
  EMBEDDING_PROVIDER: ${EMBEDDING_PROVIDER:-local}

x-app-volumes: &app-volumes
  - uploads:/data/uploads
  - model-cache:/models

x-app-deps: &app-deps
  db: {condition: service_healthy}
  redis: {condition: service_healthy}
  opensearch: {condition: service_healthy}

services:
  proxy:
    image: nginx:1.27-alpine
    ports: ["8080:80"]
    volumes: ["./deploy/nginx.conf:/etc/nginx/nginx.conf:ro"]
    depends_on: [frontend, backend]

  frontend:
    build: {context: ./services/frontend, target: prod}

  backend:
    build: {context: ./services/backend, target: api}
    environment:
      <<: *app-env
      OPENAI_API_KEY: ${OPENAI_API_KEY:?set in .env}
      LLM_PROVIDER: ${LLM_PROVIDER:-openai}
      LLM_MODEL: ${LLM_MODEL:?set in .env}
      JWT_SECRET: ${JWT_SECRET:?set in .env}
      PUBLIC_BASE_URL: ${PUBLIC_BASE_URL:-http://localhost:8080}
      GOOGLE_CLIENT_ID: ${GOOGLE_CLIENT_ID:-}
      GOOGLE_CLIENT_SECRET: ${GOOGLE_CLIENT_SECRET:-}
      MICROSOFT_CLIENT_ID: ${MICROSOFT_CLIENT_ID:-}
      MICROSOFT_CLIENT_SECRET: ${MICROSOFT_CLIENT_SECRET:-}
      MICROSOFT_TENANT: ${MICROSOFT_TENANT:-common}
    volumes: *app-volumes
    depends_on: *app-deps
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"]
      interval: 10s
      start_period: 180s
      retries: 30

  worker:
    build: {context: ./services/backend, target: worker}
    environment:
      <<: *app-env
      DOCLING_OCR: ${DOCLING_OCR:-true}
    volumes: *app-volumes
    depends_on: *app-deps

  db:
    image: postgres:16
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?set in .env}
      POSTGRES_DB: rag
    volumes: ["pgdata:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "rag"]
      interval: 5s
      retries: 20

  opensearch:
    image: opensearchproject/opensearch:${OPENSEARCH_VERSION:?pin a 3.x version in .env}
    environment:
      discovery.type: single-node
      bootstrap.memory_lock: "true"
      OPENSEARCH_JAVA_OPTS: ${OPENSEARCH_JAVA_OPTS:--Xms1g -Xmx1g}
      DISABLE_SECURITY_PLUGIN: "true"        # private network only; see the note below
      DISABLE_INSTALL_DEMO_CONFIG: "true"
    ulimits:
      memlock: {soft: -1, hard: -1}
      nofile: {soft: 65536, hard: 65536}
    volumes: ["osdata:/usr/share/opensearch/data"]
    healthcheck:
      test: ["CMD-SHELL", "curl -fs http://localhost:9200/_cluster/health?wait_for_status=yellow&timeout=5s || exit 1"]
      interval: 10s
      start_period: 60s
      retries: 30

  redis:
    image: redis:7
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 5s
      retries: 20

volumes:
  pgdata:
  osdata:
  model-cache:
  uploads:
```

OpenSearch notes: on a Linux host, set `vm.max_map_count=262144` (`sysctl -w`, and persist it) or the container will not start; Docker Desktop already sets it. The security plugin is off because OpenSearch has no host port and is reachable only on the private Compose network. Before OpenSearch is reachable from anywhere else, or on a managed service, turn security on (TLS + an app user) and pass `OPENSEARCH_USER` / `OPENSEARCH_PASSWORD` to the client.

### `docker-compose.override.yml` (dev only)

```yaml
services:
  frontend:
    build: {target: dev}
    volumes: ["./services/frontend/src:/app/src"]

  backend:
    command: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
    volumes: ["./services/backend/app:/app/app"]   # added to the base volumes
    ports: ["8000:8000"]

  worker:
    command: watchfiles --filter python "celery -A app.worker.celery_app worker --concurrency=1 --loglevel=info" app
    volumes: ["./services/backend/app:/app/app"]

  db:
    ports: ["5432:5432"]

  opensearch:
    ports: ["127.0.0.1:9200:9200"]   # inspect the index from your laptop only
```

### `docker-compose.prod.yml` (production only)

```yaml
services:
  proxy:    {ports: !override ["80:80"], restart: unless-stopped}
  frontend: {image: "ghcr.io/${GH_OWNER}/rag-frontend:${TAG}", restart: unless-stopped}
  backend:
    image: "ghcr.io/${GH_OWNER}/rag-api:${TAG}"
    command: uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2 --proxy-headers
    restart: unless-stopped
    deploy:
      resources: {limits: {memory: 4G}}     # each Uvicorn worker loads both encoders
  worker:
    image: "ghcr.io/${GH_OWNER}/rag-worker:${TAG}"
    restart: unless-stopped
    deploy:
      replicas: 2
      resources: {limits: {cpus: "2", memory: 8G}}   # Docling + encoders
  opensearch:
    environment:
      OPENSEARCH_JAVA_OPTS: -Xms4g -Xmx4g      # about half the container's memory
    restart: unless-stopped
    deploy:
      resources: {limits: {memory: 8G}}
  db:       {restart: unless-stopped}
  redis:    {restart: unless-stopped}
```

Port lists combine when Compose files merge, so the prod file marks the proxy’s ports with `!override` (Compose 2.24 or newer). Production then publishes only port 80, not 8080 as well.

### Makefile shortcuts

`make up`, `make down`, `make logs s=backend`, `make migrate` (`docker compose run --rm backend alembic upgrade head`), `make test`, `make lint`, `make reset-db` (asks for confirmation, then `docker compose down -v`).

## Configuration and secrets

All configuration reaches code as environment variables, read through one pydantic-settings class (`app/config.py`). A missing required value must stop the service at startup with a clear error. Nothing reads `os.environ` directly outside that class.

- `.env` holds real values and is in `.gitignore`. `.env.example` is committed with placeholders and a comment per variable.
- Each service receives only the variables it needs (the worker never sees `OPENAI_API_KEY` or `JWT_SECRET`).
- Secrets are never logged, never returned by an endpoint, and never written into images.

| Variable | Used by | Example / default | Secret |
| --- | --- | --- | --- |
| `POSTGRES_PASSWORD` | db, backend, worker | `change-me` | yes |
| `OPENAI_API_KEY` | backend | `sk-...` | yes |
| `JWT_SECRET` | backend | 32+ random bytes, hex | yes |
| `PUBLIC_BASE_URL` | backend | `http://localhost:8080` (prod: `https://<your domain>`) | no |
| `GOOGLE_CLIENT_ID` | backend | empty = Google SSO off | no |
| `GOOGLE_CLIENT_SECRET` | backend | from Google Cloud console | yes |
| `MICROSOFT_CLIENT_ID` | backend | empty = Microsoft SSO off | no |
| `MICROSOFT_CLIENT_SECRET` | backend | from the Entra ID app registration | yes |
| `MICROSOFT_TENANT` | backend | `common` \| `organizations` \| a tenant ID | no |
| `OPENSEARCH_VERSION` | Compose | a pinned 3.x tag, e.g. `3.3.2` | no |
| `OPENSEARCH_URL` | backend, worker | `http://opensearch:9200` | no |
| `OPENSEARCH_INDEX`, `OPENSEARCH_PIPELINE` | backend, worker | `chunks`, `hybrid-rrf` | no |
| `OPENSEARCH_USER`, `OPENSEARCH_PASSWORD` | backend, worker | empty while the security plugin is off | yes |
| `OPENSEARCH_JAVA_OPTS` | opensearch | `-Xms1g -Xmx1g` (prod: half the container memory) | no |
| `APP_ENV` | backend, worker | `development` \| `production` | no |
| `LOG_LEVEL` | backend, worker | `info` | no |
| `LLM_PROVIDER`, `LLM_MODEL` | backend | `openai`, a current chat model name | no |
| `EMBEDDING_PROVIDER` | backend, worker | `local` \| `fake` | no |
| `DENSE_MODEL`, `DENSE_DIM` | backend, worker, index setup | `BAAI/bge-base-en-v1.5`, `768` | no |
| `DENSE_QUERY_PREFIX` | backend | ` Represent this sentence for searching relevant passages:  ` | no |
| `SPARSE_MODEL` | backend, worker | `opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill` | no |
| `SPARSE_DOC_TOP_K` | worker | `0` (keep all) | no |
| `DOCLING_OCR` | worker | `true` | no |
| `CHUNK_MAX_TOKENS` | worker | `512` | no |
| `EMBED_BATCH_SIZE` | worker | `32` | no |
| `CANDIDATES_PER_QUERY`, `RRF_K`, `CONTEXT_TOP_K` | backend, index setup | `30`, `60`, `6` | no |
| `MAX_UPLOAD_MB`, `MAX_PAGES` | backend, worker | `50`, `500` | no |
| `HF_HOME` | backend, worker | `/models` | no |
| `GH_OWNER`, `TAG` | prod Compose only | org name, commit SHA | no |

Changing either embedding model later means a new OpenSearch index (`chunks_v2`), re-embedding every document, and moving the `chunks` alias. At startup the app checks `DENSE_DIM` against the loaded model and the index mapping, and refuses to start on a mismatch.

## Auth and middleware

User auth lives in the backend as FastAPI dependencies; cross-cutting work lives in middleware; the proxy handles edge concerns. Internal services stay private on the Compose network.

| Layer | Where | Responsibilities |
| --- | --- | --- |
| Edge | Nginx | Upload size limit, timeouts, forwarding headers; HTTPS and rate limits added at deploy time |
| Middleware | backend `app/main.py` | Request ID (reuse `X-Request-ID` or generate one; return it; attach to logs and Celery jobs), structured JSON access log with latency, exception handler that returns a consistent error body and never leaks stack traces in production |
| Authentication: password | backend `app/auth/` | argon2 hashes; login issues the app session cookie |
| Authentication: SSO | backend `app/auth/oauth.py` | OpenID Connect with Google and Microsoft Entra ID; on success issues the same app session cookie as password login |
| Session check | backend dependency `get_current_user` | Read the session cookie, verify the JWT (HS256, `JWT_SECRET`, 24 h expiry), load the user; `401` if missing or invalid |
| Authorization | backend routes and queries | Every Postgres query on documents and every OpenSearch query filters by `owner_id`; another user’s document returns `404` (do not reveal it exists) |
| Network isolation | Compose | Only `proxy` is published outside dev; `db`, `redis` and `opensearch` have no host ports in base or prod |

Rules:

- Passwords hashed with argon2 (`argon2-cffi`); minimum length 8; email normalized to lowercase. Password login returns `401` for SSO-only users (no password set).
- Cookie: `HttpOnly`, `SameSite=Lax`, `Secure` when `APP_ENV=production`, path `/`. `Lax` works for SSO because the callback is a top-level GET redirect.
- No CORS middleware: the frontend and API share one origin through the proxy.
- The worker trusts jobs from Redis; the backend checks ownership before enqueueing, and the job carries only the document id.
- Login is rate limited in the backend (5 attempts per minute per email+IP, in Redis).

**SSO rules (Google and Microsoft)**

- Use Authlib’s Starlette integration for the OIDC authorization code flow with PKCE. Keep `state`, `nonce` and the PKCE verifier in a signed, `HttpOnly` cookie that expires after 10 minutes.
- Google: discovery URL `https://accounts.google.com/.well-known/openid-configuration`, scopes `openid email profile`.
- Microsoft: Entra ID v2 endpoint, discovery URL `https://login.microsoftonline.com/{MICROSOFT_TENANT}/v2.0/.well-known/openid-configuration`, scopes `openid email profile`. `MICROSOFT_TENANT=common` allows work, school and personal accounts; `organizations` allows only work and school; a tenant ID allows one company. With `common` or `organizations`, validate the issuer as `https://login.microsoftonline.com/{tid}/v2.0` using the token’s `tid`.
- Always validate the ID token’s signature (provider JWKS), `iss`, `aud` (our client ID), `exp` and `nonce`.
- A user’s SSO identity is the pair (provider, `sub`), never the email alone.
- Linking, in this order: (provider, `sub`) already known → sign that user in. A signed-in user started the flow → link the identity to them. Google with `email_verified=true` and an existing user with that email → link. Otherwise create a new user. Do not auto-link Microsoft sign-ins by email, because Microsoft does not guarantee the `email` claim is verified.
- Provider access and refresh tokens are not stored; the app only needs the ID token at sign-in.
- A provider is enabled only when its client ID and secret are set. Register these redirect URIs with each provider: `{PUBLIC_BASE_URL}/api/auth/oauth/google/callback` and `{PUBLIC_BASE_URL}/api/auth/oauth/microsoft/callback` (dev: `http://localhost:8080`).
- Any failure (denied consent, bad state, invalid token) redirects to `/login?error=<code>` and is logged with the request ID; no tokens or claims are logged.

## Testing and CI

Each service is tested on its own, then the whole stack is tested once end to end. Tests never call the real OpenAI API or download large models.

**Backend (pytest)**

- Unit: sparse-map conversion (special tokens dropped, pruning), hybrid query building (both sub-queries carry the `owner_id` filter), prompt building, citation mapping, settings and dimension checks.
- Chunking: `split_to_fit` on synthetic text covers each split level (paragraph, line, sentence, word, token), table splitting with the header repeated, and headings that use part of the budget. A `slow` test runs Docling on a small committed fixture PDF and asserts no chunk crosses a section and none is over 512 tokens.
- API: auth flow, upload → `202`, ownership (`404` for another user’s document), chat with fake providers, `reranked: false` in responses.
- SSO: a fake OIDC provider (test keys, mocked discovery and token endpoints) covers success, bad state, wrong `aud`, expired token, wrong nonce, Microsoft issuer with a `tid`, and every linking rule, including “Microsoft email is never auto-linked”.
- Search: run against a real OpenSearch container (a CI service) with a test index; index fake-encoded chunks for two users, and check that the hybrid query returns only the caller’s chunks and that the RRF pipeline exists.
- Database tests run against a real Postgres (a CI service container), not SQLite.
- Fakes: deterministic fake dense and sparse encoders (hash-based) and a fake LLM that echoes cited chunk numbers, selected with `EMBEDDING_PROVIDER=fake` and `LLM_PROVIDER=fake`. Unit and API tests never download models.
- Run with `uv run pytest` (and `uv run ruff check`) inside `services/backend`.

**Frontend (Vitest)**: API client sends `credentials: "include"`; upload list renders each status; citations render filename and pages.

**End to end (CI, after the three service jobs)**: `docker compose up -d --build` with fake providers enabled through an env flag, register, upload `eval/sample.pdf`, poll until `ready`, ask one question, assert an answer with at least one citation.

**CI workflows** in `.github/workflows/`, one per service:

| Workflow | Runs when these change | Steps |
| --- | --- | --- |
| `backend.yml` | `services/backend/**` | `astral-sh/setup-uv` → `uv sync --locked --extra ingest` → `uv run ruff check` → `uv run pytest` (with Postgres, Redis and OpenSearch services) → on `main`: build and push `rag-api:<sha>` and `rag-worker:<sha>` |
| `frontend.yml` | `services/frontend/**` | lint → typecheck → Vitest → on `main`: build and push `rag-frontend:<sha>` |
| `e2e.yml` | either of the above, on pull requests | Compose up with fakes, run the end-to-end script |

Pull requests run checks only; images are pushed to GHCR only after a merge to `main`, tagged with the commit SHA (never `latest`).

## Build order and acceptance criteria

Build in five milestones, in order. Finish each one, run its checks, commit, and stop for review before starting the next. A milestone is done only when every check below it passes.

### 1. Skeleton and infrastructure

Repo layout, `.gitignore`, `.dockerignore` files, `.env.example`, Makefile, the backend uv project (`uv init`, dependencies added with `uv add`, `uv.lock` committed), both Dockerfiles, the three Compose files, `deploy/nginx.conf`. Backend returns health only (models not loaded yet); worker starts with no tasks; frontend shows a placeholder page.

- [ ] `cp .env.example .env` (filled) then `docker compose up --build` starts all seven containers, and `docker compose ps` shows db, redis, opensearch and backend as healthy
- [ ] `http://localhost:8080` serves the frontend and `http://localhost:8080/api/health` returns `{"status":"ok"}` with db, redis and opensearch checks
- [ ] Editing a backend `.py` file reloads it without a rebuild; editing a frontend file hot-reloads the page
- [ ] There is no `requirements.txt` in the repo, and `uv sync --locked` passes in `services/backend`
- [ ] `docker compose -f docker-compose.yml -f docker-compose.prod.yml config` renders without errors

### 2. Database and auth

SQLAlchemy models, Alembic setup, migration 001 (tables including `user_identities`, indexes), password auth, Google and Microsoft SSO, middleware, login and register pages.

- [ ] `make migrate` creates all Postgres tables
- [ ] Register → login → `/api/auth/me` works in the browser; logout clears the cookie
- [ ] With Google credentials in `.env`, “Continue with Google” signs in and lands on `/`; a second sign-in reuses the same user
- [ ] With Microsoft credentials in `.env`, “Continue with Microsoft” works for a work account and (with `MICROSOFT_TENANT=common`) a personal account
- [ ] With no SSO credentials set, the SSO buttons are hidden and the app still starts
- [ ] Every response carries `X-Request-ID`, and logs are JSON lines that include it

### 3. Ingestion

Upload endpoint, storage interface + local implementation, Celery app and `ingest_document` task, Docling conversion, structural chunking with recursive splitting, dense + sparse encoders (local and fake), OpenSearch index, alias and RRF pipeline setup, model loading at startup, documents page.

- [ ] Uploading a PDF returns `202`; the list shows `queued` → `processing` → `ready`
- [ ] A scanned PDF produces text through Docling OCR
- [ ] Chunks follow the document’s sections; a long section is split into pieces that each keep its headings; a large table is split by rows with its header row in every piece
- [ ] Every chunk is in the OpenSearch `chunks` index with page numbers, headings, a dense vector and a sparse token map; no embedded text is over 512 tokens
- [ ] A corrupt file ends as `failed` with an error message; the worker keeps running
- [ ] Re-running the task for the same document does not duplicate chunks in OpenSearch
- [ ] The `model-cache` volume keeps downloaded models: a restart does not download them again

### 4. Retrieval and chat

Query encoding, dense and sparse search with RRF, the no-op rerank hook, no-answer guard, generation with citations, SSE streaming, chat page.

- [ ] A question about an uploaded document returns an answer with numbered citations that open the right filename and pages
- [ ] A question with no matching content returns the no-answer message without an LLM call
- [ ] User B cannot retrieve chunks from user A’s documents (covered by a test)
- [ ] The answer streams token by token through the proxy at `localhost:8080`

### 5. Tests, CI, evaluation, docs

Test suites, four GitHub Actions workflows, `eval/` with sample data, README.

- [ ] `make test` passes for backend and frontend
- [ ] `python eval/run_eval.py` prints hit rate at k=5 and average latency
- [ ] README explains setup, daily commands, the three Compose files, and how to deploy with the prod file

## Rules for Claude Code

**Working style**

- Follow this spec. When something is unclear or a choice here looks wrong, stop and ask instead of guessing; record decisions in `docs/DECISIONS.md` (date, decision, reason).
- One milestone at a time; after each, list what was built, the commands to verify it, and anything skipped.
- Run the relevant tests and `ruff` before saying a milestone is done. Never mark a check as passing without running it.
- Keep changes small and readable; no clever abstractions beyond the interfaces named in this spec.

**Code rules**

- Type hints everywhere; Pydantic models for every request and response; no untyped `dict` bodies.
- Python tooling is uv only: `uv add` / `uv remove` for dependencies, `uv run` for every command, `uv.lock` committed. Never create `requirements.txt` or call `pip` directly.
- Providers are chosen by `LLM_PROVIDER` (`openai` | `fake`) and `EMBEDDING_PROVIDER` (`local` | `fake`); `fake` is used by tests and the end-to-end CI run.
- Async in the API (async SQLAlchemy session, `httpx.AsyncClient` with timeouts on every call); sync code in the worker.
- Encoding and other CPU-heavy work never runs on the API event loop (use a thread pool).
- Docling is imported only in worker code paths; the API image does not install it.
- Every outgoing HTTP call has a timeout; every external failure is logged with the request ID.
- Ownership filter on every query that touches documents or chunks.
- Never commit `.env`, keys, model weights or uploaded files.

**Out of scope for the base** (do not build, but keep the seams for them)

- Reranking: a separate reranker service plugs into the rerank hook later
- LLM query rewriting, multi-query and HyDE (the rewriting hook)
- Conversation memory across chat turns
- GPU inference for Docling and the encoders
- S3 storage (the storage interface), Kubernetes manifests, KEDA autoscaling
- Teams, sharing and multi-tenant roles
