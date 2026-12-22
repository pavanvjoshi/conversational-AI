"""Command line: `uv run kb --help`."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import typer

from .config import get_settings

app = typer.Typer(add_completion=False, help="Knowledge assistant POC")


def _groups(groups: str) -> list[str]:
    settings = get_settings()
    parsed = {g.strip() for g in groups.split(",") if g.strip()}
    parsed.add(settings.default_acl_group)
    return sorted(parsed)


@app.command("init-db")
def init_db_cmd(reset: bool = typer.Option(False, help="Drop all data first")):
    """Create tables and indexes."""
    from .db import init_db

    if reset:
        typer.confirm("This deletes all documents and chunks. Continue?", abort=True)
    init_db(reset=reset)
    typer.echo("Database ready.")


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, help="File or folder"),
    source: str = typer.Option(None, help="Source name used in URIs (default: folder name)"),
    acl: str = typer.Option("", help="Comma-separated groups allowed to read (default: everyone)"),
    tag: list[str] = typer.Option([], help="Tag to attach; repeatable"),
    prune: bool = typer.Option(False, help="Delete documents from this source that no longer exist"),
    workers: int = typer.Option(None, help="Parallel workers"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Ingest local files. Re-running only processes new or changed files."""
    from .ingest import ingest_path

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    counts: Counter = Counter()

    def show(result):
        counts[result.status] += 1
        if verbose or result.status in ("error", "skipped"):
            typer.echo(f"{result.status:12} {result.chunks:4} chunks  {result.source_uri}  {result.message}")

    groups = [g.strip() for g in acl.split(",") if g.strip()]
    results = ingest_path(path, source_name=source, acl_groups=groups, tags=tag, prune=prune,
                          workers=workers, on_result=show)
    total_chunks = sum(r.chunks for r in results)
    typer.echo(f"Done: {dict(counts)}; {total_chunks} chunks written.")


@app.command()
def search(query: str, k: int = typer.Option(8, "-k", "--top-k", help="Results to show"),
           groups: str = typer.Option("", help="Comma-separated groups of the asking user"),
           tag: list[str] = typer.Option([], help="Only documents with this tag; repeatable")):
    """Run hybrid search and show ranked chunks."""
    from .chunking import place
    from .search import hybrid_search

    for i, h in enumerate(hybrid_search(query, _groups(groups), top_k=k, tags=tag or None), 1):
        typer.echo(f"{i}. [{h.score:.4f} kw={h.keyword_rank} vec={h.vector_rank}] {place(h.title, h.heading_path)}")
        typer.echo(f"   {h.source_uri}")
        typer.echo("   " + h.content[:200].replace("\n", " ") + "\n")


@app.command("ask")
def ask_cmd(question: str, groups: str = typer.Option("", help="Comma-separated groups of the asking user"),
            show_tools: bool = False):
    """Ask the agent a question."""
    from .agent import ask

    answer = ask(question, _groups(groups))
    typer.echo(answer.text + "\n")
    from .chunking import place

    for s in answer.sources:
        typer.echo(f"[{s.label}] {place(s.title, s.heading_path)}  ({s.source_uri})")
    if show_tools:
        typer.echo(f"\nsteps={answer.steps} tools={json.dumps(answer.tool_calls)} usage={answer.usage}")


@app.command()
def docs(title: str = None, groups: str = "", limit: int = 50):
    """List documents."""
    from .search import list_documents

    for d in list_documents(_groups(groups), title, limit=limit):
        typer.echo(f"{d['id']}  {d['title']}  ({d['source_uri']})")


@app.command()
def delete(document_id: str):
    """Delete one document and its chunks."""
    from .ingest import delete_document

    typer.echo("Deleted." if delete_document(document_id) else "Not found.")


@app.command()
def stats():
    """Counts and index info."""
    from .db import connection, get_meta

    with connection() as conn:
        docs, chunks, tokens = conn.execute(
            "SELECT (SELECT count(*) FROM documents), count(*), coalesce(sum(token_count), 0) FROM chunks"
        ).fetchone()
        meta = get_meta(conn)
        size = conn.execute("SELECT pg_size_pretty(pg_database_size(current_database()))").fetchone()[0]
    typer.echo(f"documents={docs} chunks={chunks} est_tokens={tokens} db_size={size} meta={meta}")


@app.command()
def reindex(yes: bool = typer.Option(False, "--yes"),
            rechunk: bool = typer.Option(False, help="Also cut the stored documents again (after a chunking change)")):
    """Re-embed all chunks with the current embedding settings (after a model change)."""
    from .reindex import rechunk_all, reembed_all

    settings = get_settings()
    if not yes:
        typer.confirm(f"Re-embed every chunk with {settings.embedding_provider}:{settings.embedding_model} "
                      f"({settings.embedding_dim} dims)?", abort=True)
    if rechunk:
        docs, n = rechunk_all(progress=lambda done: typer.echo(f"  {done} documents", err=True))
        typer.echo(f"Rebuilt {n} chunks from {docs} documents.")
        return
    n = reembed_all(progress=lambda done: typer.echo(f"  {done} chunks", err=True))
    typer.echo(f"Re-embedded {n} chunks.")


@app.command("eval")
def eval_cmd(path: Path = typer.Argument(Path("eval/questions.jsonl"), exists=True),
             k: int = typer.Option(5, "-k", "--top-k"), details: bool = False):
    """Measure retrieval quality on a golden question set."""
    from .evaluate import evaluate

    result = evaluate(path, k=k)
    typer.echo(f"questions={result['questions']} scored={result['scored']} hit_rate@{k}={result[f'hit_rate@{k}']:.2f} "
               f"mrr={result['mrr']:.2f} access_leaks={result['leaks']}")
    if len(result["kinds"]) > 1:
        for kind, row in result["kinds"].items():
            found = f"{row['found']}/{row['scored']}" if row["scored"] else "needs an answer to judge"
            typer.echo(f"  {kind:14} {found}{'  LEAK' if row['leaks'] else ''}")
    for miss in result["misses"]:
        typer.echo(f"  MISS: {miss['question']}  top={miss['top']}")
    if details:
        typer.echo(json.dumps(result["details"], indent=2))


if __name__ == "__main__":
    app()
