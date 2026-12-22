# CLAUDE.md

Enterprise knowledge assistant POC. Users upload files (or we ingest local folders); the system
stores them, indexes them for hybrid retrieval, and an AI agent answers questions with citations.
The data will grow to enterprise scale, so every change must keep the design scalable and swappable.

## Architecture (read before changing anything)

```
files / uploads
   │  kb ingest, POST /documents
   ▼
ingest.py ── parsing.py (MarkItDown → markdown) ── chunking.py (heading-aware)
   │            contextualize.py (optional LLM note per chunk) ── embeddings.py (pluggable)
   ▼
DOCUMENT STORE (storage.py)          POSTGRES (sql/schema.sql)
raw file + content.md per version    documents: metadata, ACL, hash, version
= system of record                   chunks: text, ACL, metadata, vector (HNSW), tsvector (GIN)
   ▲                                     ▲
   │                                     │  search.py: keyword leg + vector leg → RRF → rerank.py
   │                                     │
agent.py: initial hybrid search → chat model (llm.py, Azure OpenAI) with tools (search_knowledge, list_documents, read_document)
   ▲
api.py (FastAPI) / cli.py (Typer)
```

## Invariants (do not break)

1. **The document store + `documents` table are the system of record. Everything in `chunks` is derived**
   and must be rebuildable (`kb reindex`). Never store information only in a derived index.
2. **Access control is applied inside every SQL query that returns content** (`acl_groups && user_groups`),
   before ranking. Never fetch then filter in Python. Every new retrieval path needs an ACL test.
3. **`ingest_file` stays idempotent and self-contained** (path in, result out), so it can run as a queue job.
   Unchanged content (same sha256) must cost nothing.
4. **One embedding model per index.** `kb_meta` records it; `check_embedding_compatible` refuses mixing.
5. **Providers are behind protocols** (`Embedder`, `Reranker`, `DocumentStore`, `ChatModel`). Add implementations;
   don't hard-code a vendor in pipeline or search code.
6. **The agent cites sources** with labels from `SourceRegistry` and says "not found" rather than guessing.
7. All DB access goes through `db.connection()`. All settings come from `config.Settings` (env `KB_*`).

## Commands

```bash
docker compose up -d                      # Postgres 17 + pgvector
uv sync --extra local --extra dev         # deps (local = CPU embeddings via fastembed)
cp .env.example .env                      # then set the AZURE_OPENAI_* values
uv run kb init-db
uv run kb ingest ./samples                # or any folder; re-runs are incremental; --prune deletes removed files
uv run kb search "rollback payments" -k 5 --groups finance
uv run kb ask "How do I roll back the payments service?"
uv run kb reindex --rechunk               # rebuild all chunks from stored text (after a chunking change)
uv run kb eval eval/questions.jsonl       # retrieval hit rate + MRR
uv run uvicorn kb.api:app --reload        # API on :8000, docs at /docs
uv run streamlit run ui/app.py            # visual console on :8501 (needs --extra ui); queries in insights.py
```

## Tests

```bash
createdb kb_test   # or: docker compose exec db createdb -U kb kb_test
KB_TEST_DATABASE_URL=postgresql://kb:kb@localhost:5432/kb_test uv run pytest -q
```
- DB tests use the offline `hash` embedder and a fake chat model: no API keys needed.
- Every feature gets a test. Retrieval changes must not lower `kb eval` results; report before/after numbers.

## Conventions

- Python 3.11+, type hints, dataclasses for results, small modules. No ORM; plain SQL with psycopg 3.
- Schema changes go in `sql/` as new numbered migration files once real data exists (Phase 1 adds a runner).
- Keep prompts in the module that uses them (`agent.py`, `contextualize.py`) as constants.
- Default model names live in `config.py`; never hard-code a model id elsewhere.
- Don't log document content or secrets.

## Roadmap

See `BUILD_PLAN.md`. Work one phase at a time; each phase lists its done-when checks.
