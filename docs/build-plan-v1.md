# Build plan

Phase 0 is already built and tested. Each later phase has a prompt you can paste into Claude Code
and checks that say when it is done. Run `kb eval` before and after every retrieval change.

---

## Phase 0: Running skeleton (done)

- Ingest local folders and uploads: md, txt, code, PDF, Word, PowerPoint, Excel, HTML, CSV.
- Incremental: sha256 per file; unchanged files skipped; permission/tag-only changes update in place.
- Store: raw file + markdown per version (local folder), metadata + ACL + chunks in Postgres.
- Hybrid search: Postgres full-text + pgvector HNSW, fused with RRF, ACL and tag filters in SQL.
- Agent: one up-front hybrid search, then Claude may call `search_knowledge`, `list_documents`,
  `read_document` within a step budget. Answers cite `[S1]` labels.
- API (FastAPI), CLI (Typer), golden-question eval, 19 tests.

**Do now:** `docker compose up -d`, `uv sync --extra local --extra dev`, `kb init-db`,
`kb ingest <a real folder>`, `kb ask "<a real question>"`.

---

## Phase 1: Real data, real quality baseline

**Prompt for Claude Code:**
> Read CLAUDE.md. We are starting Phase 1 of BUILD_PLAN.md. Ingest the folder `<path>` and help me build a
> golden set of 50 real questions in eval/questions.jsonl: for each, find the document(s) that answer it.
> Then run `kb eval`, list the misses, and diagnose each one (parsing, chunking, keyword or vector leg).
> Do not change retrieval code yet; write findings to docs/phase1-baseline.md.

**Done when:** 50+ golden questions; baseline hit_rate@5 and MRR recorded; misses explained.

Decide here: embedding provider (local vs Voyage vs OpenAI) by running eval with each (`kb reindex` between).

---

## Phase 2: Retrieval quality

**Prompt:**
> Phase 2 of BUILD_PLAN.md. One change at a time, measuring `kb eval` before and after each:
> 1) enable the Voyage reranker path and compare; 2) turn on KB_CONTEXTUALIZE for a test ingest and compare;
> 3) replace the keyword leg's ts_rank_cd with true BM25 using the pg_textsearch extension (or ParadeDB
> pg_search) behind a setting, keeping the current FTS as fallback; 4) add query rewriting with the fast
> model (expand acronyms, produce 2-3 variants, search each, fuse). Keep only changes that improve eval.
> Record results in docs/phase2-results.md.

**Done when:** each technique measured; winners on by default; eval improved and documented.

---

## Phase 3: Scale ingestion (enterprise volume)

**Prompt:**
> Phase 3 of BUILD_PLAN.md. Make ingestion scale to millions of files without changing `ingest_file`'s
> contract: 1) add an S3-compatible DocumentStore (boto3, works with MinIO locally; add MinIO to
> docker-compose); 2) add a job queue (Postgres-backed with SKIP LOCKED, or Arq/Redis) so uploads return
> a job id immediately and N workers process files; 3) add an `ingest_jobs` table with status, attempts,
> error; 4) batch embedding calls across files; 5) add a migrations runner for sql/ (numbered files);
> 6) add a load-test script that generates 100k synthetic docs and reports docs/min and p95 search latency.

**Done when:** upload returns a job id; workers scale horizontally; 100k-doc load test numbers recorded.

---

## Phase 4: Smarter agent

**Prompt:**
> Phase 4 of BUILD_PLAN.md. 1) Generate a one-paragraph summary per document at ingest (fast model) and
> store it; make `list_documents` return summaries so the agent can browse a catalog. 2) Add a routing
> step with the fast model that picks tags/folders as filters before search. 3) Extract entities
> (services, teams, systems, people) per document into an `entities` table and add a `find_related` tool.
> 4) Add an answer cache keyed by normalized question + user groups, invalidated when a cited document
> changes. 5) Stream answers over SSE from /ask. Add tests with the fake client for each tool.

**Done when:** multi-hop questions in the golden set improve; cache hit path measured; streaming works.

---

## Phase 5: Security and production readiness

**Prompt:**
> Phase 5 of BUILD_PLAN.md. Replace the X-User-Groups header with OIDC JWT validation (groups claim),
> add audit logging of questions, retrieved document ids and answers (no document text in logs), rate
> limits, a Dockerfile for the API and workers, OpenTelemetry tracing around search and model calls,
> and admin endpoints for re-ingest and reindex. Add tests proving a user never sees a chunk outside
> their groups through any endpoint or tool.

**Done when:** SSO works end to end; ACL tests cover every path; container images build.

---

## Phase 6: Channels and connectors

- A chat UI (web) and/or Slack bot over `/ask`.
- Source connectors (Confluence, SharePoint, Google Drive, Git) that call `ingest_file` with source URIs
  and ACLs taken from the source system. Live data (tickets, on-call) as MCP tools for the agent.

---

## When to move off Postgres for search

Postgres keeps metadata, ACL joins and both search legs in one transaction, which is the reason to start
here. Move the vector or keyword leg to a dedicated engine only when benchmarks show it. Watch:

- **Memory:** HNSW wants its index in RAM. Raw vectors alone are dims × 4 bytes: 1024 dims × 10M chunks
  ≈ 41 GB, before graph overhead. `halfvec` halves that; smaller embedding dimensions help too.
- **p95 search latency** under concurrent load with ACL filters.
- **Ingest throughput** during re-embeds.

Because chunks are derived (invariant 1), a move is a rebuild: add a new `search` backend behind the same
`hybrid_search` signature, backfill it from the document store, compare with `kb eval`, switch.
