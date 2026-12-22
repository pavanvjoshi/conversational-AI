# Knowledge assistant POC

Upload files, store them, retrieve with hybrid search, and get cited answers from a Claude agent.

- **Ingest:** local folders or HTTP uploads. Markdown, text, code, PDF, Word, PowerPoint, Excel, HTML, CSV.
  Incremental by content hash.
- **Store:** raw file + normalized markdown (document store) as the system of record; metadata, permissions
  and chunks in Postgres.
- **Retrieve:** keyword (Postgres full-text) + vector (pgvector HNSW) fused with RRF, filtered by access
  groups and tags, optional reranking.
- **Answer:** Claude gets the top results up front and can search again, browse the catalog or read whole
  documents with tools. Answers cite sources.

## Quickstart

Needs Docker, [uv](https://docs.astral.sh/uv/) and an Anthropic API key.

```bash
docker compose up -d
uv sync --extra local --extra dev
cp .env.example .env          # set ANTHROPIC_API_KEY
uv run kb init-db
uv run kb ingest ./samples
uv run kb ask "How do I roll back the payments service?"
```

See everything in the browser (documents, chunks, search, embedding map, answers, quality):

```bash
uv sync --extra local --extra dev --extra ui
uv run streamlit run ui/app.py        # http://localhost:8501, this machine only, no login
```

Ingest your own files:

```bash
uv run kb ingest ~/docs/handbook --source handbook --tag policy
uv run kb ingest ~/docs/finance --source finance --acl finance     # only the finance group can read
uv run kb ingest ~/docs/handbook --source handbook --prune          # sync: remove deleted files
```

API:

```bash
uv run uvicorn kb.api:app --reload
curl -F "files=@report.pdf" -F "acl_groups=finance" -F "tags=q4" localhost:8000/documents
curl "localhost:8000/search?q=expense+approval" -H "X-User-Groups: finance"
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -H "X-User-Groups: finance" -d '{"question": "Who approves expenses over 500?"}'
```

Interactive API docs: http://localhost:8000/docs

## Embeddings

Set in `.env`. Changing model or dimension later: update `.env`, then `uv run kb reindex`.
After changing chunk settings, run `uv run kb reindex --rechunk`.

| Provider | Setting | Notes |
| --- | --- | --- |
| Local (default) | `KB_EMBEDDING_PROVIDER=local`, `KB_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `KB_EMBEDDING_DIM=384` | CPU, no key, model downloads on first use |
| Voyage | `voyage`, e.g. `voyage-3.5`, `1024`, `VOYAGE_API_KEY` | Better quality; also enables the reranker |
| OpenAI | `openai`, e.g. `text-embedding-3-small`, `1536`, `OPENAI_API_KEY` | |
| Hash | `hash` | Tests only, not semantic |

Model names change; check each provider's current docs.

## Measure

```bash
uv run kb eval eval/questions.jsonl -k 5     # hit rate and MRR on golden questions
```

## Working with Claude Code

Open this folder in Claude Code. `CLAUDE.md` has the architecture and rules;
`BUILD_PLAN.md` has the next phases with ready-to-paste prompts.

## Limits of the POC

- Identity is a header (`X-User-Groups`); replace with SSO before wider use (Phase 7).
- Uploads are processed in the request; a job queue comes in Phase 6.
- Keyword ranking uses Postgres `ts_rank_cd`, not true BM25; Phase 6 compares BM25.
- Scanned PDFs have no text layer; add OCR if you need them.
