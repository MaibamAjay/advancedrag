# Decisions

Choices made while building that the spec leaves open or that refine it.

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-18 | Pinned versions at build time: uv 0.14.0 (Docker image), OpenSearch 3.10.1, nginx 1.30-alpine (current stable line, instead of the spec example 1.27), node 26-alpine (current LTS), postgres:16, redis:7, python:3.12-slim. | The spec asks for the latest stable version of each tool, pinned. |
| 2026-12-18 | `torchvision` is a direct dependency in the `ingest` extra, with the same CPU index source as `torch`. | Docling needs torchvision; `[tool.uv.sources]` applies only to direct dependencies, so without this the worker could pull a CUDA build. |
| 2026-12-18 | Settings are split into `CommonSettings`, `ApiSettings` and `WorkerSettings` (all in `app/config.py`). | The worker must not need `OPENAI_API_KEY` or `JWT_SECRET`; each process validates only what it uses and fails at startup with the env var names. |
| 2026-12-18 | `OPENAI_API_KEY` is required by the backend settings only when `LLM_PROVIDER=openai`. | Tests and the e2e run use `LLM_PROVIDER=fake`. Compose still requires the variable to be set, so a placeholder works there. |
| 2026-12-18 | Dev override sets `WATCHFILES_FORCE_POLLING=true` (backend, worker) and `VITE_USE_POLLING=true` (frontend). | File-change events from Windows/macOS bind mounts do not reach Linux containers, so hot reload needs polling. |
| 2026-12-18 | The proxy resolves `backend` and `frontend` per request (Docker DNS `resolver` + variables in `proxy_pass`). | A recreated container gets a new IP; without this the proxy keeps the stale address until restarted. The request path (with `/api`) is passed unchanged. |
| 2026-12-18 | The proxy passes `Host: $host` to the frontend as well. | Vite's dev server rejects unknown Host headers (such as `frontend`). |
| 2026-12-18 | `DENSE_QUERY_PREFIX` default is `Represent this sentence for searching relevant passages: ` (one trailing space, no leading space). | The extra spaces in the spec look like formatting artifacts; this is the BGE model card's prefix. |
| 2026-12-18 | Frontend uses one `tsconfig.json` and `tsc --noEmit` for type checking. | Simplest setup that works with TypeScript 7; Vite does the build. |
