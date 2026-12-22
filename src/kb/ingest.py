"""Ingestion pipeline: file -> document store -> chunks -> embeddings -> Postgres.

`ingest_file` is idempotent and self-contained, so it can later run as a queue job
(Celery/Arq/SQS worker) without changes. Unchanged files are skipped by content hash.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunking import Chunk, chunk_markdown, embedding_text, place
from .config import Settings, get_settings
from .contextualize import MAX_NOTE_TOKENS, contextualize_chunks
from .db import check_embedding_compatible, connection, embedding_signature
from .embeddings import Embedder, get_embedder
from .parsing import SUPPORTED_EXTS, UnsupportedFileType, parse_file
from .storage import DocumentStore, get_store

log = logging.getLogger(__name__)

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".idea", ".vscode"}


@dataclass
class IngestResult:
    source_uri: str
    status: str  # created | updated | acl_updated | unchanged | skipped | error
    document_id: str | None = None
    chunks: int = 0
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize_groups(groups: list[str] | None, settings: Settings) -> list[str]:
    cleaned = sorted({g.strip() for g in (groups or []) if g and g.strip()})
    return cleaned or [settings.default_acl_group]


def chunk_document(title: str, markdown: str, settings: Settings, embedder: Embedder) -> list[Chunk]:
    """Cut a document so that every chunk, with its title and heading, fits the embedding model."""

    def room_for(heading_path: str) -> int:
        note = MAX_NOTE_TOKENS if settings.contextualize else 0
        special_tokens = 2  # start and end markers the model adds
        return embedder.max_input_tokens - embedder.count_tokens(place(title, heading_path)) - note - special_tokens

    return chunk_markdown(markdown, settings.chunk_target_tokens, settings.chunk_max_tokens,
                          min_tokens=settings.chunk_min_tokens, count=embedder.count_tokens,
                          room_for=room_for if embedder.max_input_tokens else None)


def build_chunks(title: str, markdown: str, settings: Settings,
                 embedder: Embedder) -> tuple[list[Chunk], list[str | None], list]:
    """Everything derived from a document's text: chunks, optional notes, vectors."""
    chunks = chunk_document(title, markdown, settings, embedder)
    contexts: list[str | None] = [None] * len(chunks)
    if settings.contextualize and chunks:
        contexts = contextualize_chunks(title, markdown, chunks, settings)
    texts = [embedding_text(title, c.heading_path, c.content, ctx) for c, ctx in zip(chunks, contexts)]
    vectors = []
    for i in range(0, len(texts), settings.embedding_batch_size):
        vectors.extend(embedder.embed_documents(texts[i:i + settings.embedding_batch_size]))
    return chunks, contexts, vectors


def write_chunks(conn, doc_id, chunks: list[Chunk], contexts: list[str | None], vectors: list, groups: list[str],
                 metadata: dict, settings: Settings) -> None:
    """Replace a document's chunks. Call inside a transaction."""
    chunk_meta = json.dumps({k: metadata[k] for k in ("tags", "ext", "folder", "source") if k in metadata})
    signature = embedding_signature(settings)
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (document_id, ord, heading_path, content, context, token_count,
                                acl_groups, metadata, embedding, embedding_model)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
            """,
            [(doc_id, c.ord, c.heading_path, c.content, ctx, c.token_count, groups, chunk_meta, vec, signature)
             for c, ctx, vec in zip(chunks, contexts, vectors)],
        )


def ingest_file(
    path: Path,
    *,
    source_uri: str | None = None,
    display_name: str | None = None,
    acl_groups: list[str] | None = None,
    tags: list[str] | None = None,
    extra_metadata: dict | None = None,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    store: DocumentStore | None = None,
) -> IngestResult:
    settings = settings or get_settings()
    path = Path(path)
    name = display_name or path.name
    source_uri = source_uri or f"file://{path.resolve()}"
    groups = _normalize_groups(acl_groups, settings)
    tags = sorted(set(tags or []))

    try:
        data = path.read_bytes()
    except OSError as exc:
        return IngestResult(source_uri, "error", message=str(exc))
    content_hash = hashlib.sha256(data).hexdigest()

    with connection(settings) as conn:
        existing = conn.execute(
            "SELECT id, content_hash, version, acl_groups, metadata, store_key FROM documents WHERE source_uri = %s",
            (source_uri,),
        ).fetchone()

    if existing:
        doc_id, old_hash, old_version, old_groups, old_meta, old_store_key = existing
        old_input_tags = old_meta.get("input_tags", [])
        if old_hash == content_hash and sorted(old_groups) == groups and old_input_tags == tags:
            return IngestResult(source_uri, "unchanged", str(doc_id))
        if old_hash == content_hash:
            # Only permissions or tags changed: update in place, no re-embedding.
            file_tags = set(old_meta.get("tags", [])) - set(old_input_tags)
            meta_patch = json.dumps({"tags": sorted(file_tags | set(tags)), "input_tags": tags})
            with connection(settings) as conn, conn.transaction():
                conn.execute("UPDATE documents SET acl_groups = %s, metadata = metadata || %s::jsonb, "
                             "updated_at = now() WHERE id = %s", (groups, meta_patch, doc_id))
                conn.execute("UPDATE chunks SET acl_groups = %s, metadata = metadata || %s::jsonb "
                             "WHERE document_id = %s", (groups, meta_patch, doc_id))
            return IngestResult(source_uri, "acl_updated", str(doc_id))
    else:
        doc_id, old_version, old_store_key = uuid.uuid4(), 0, None

    try:
        parsed = parse_file(path, data, display_name=name)
    except UnsupportedFileType as exc:
        return IngestResult(source_uri, "skipped", message=str(exc))
    except Exception as exc:  # parser failures should not stop a batch
        log.exception("parse failed: %s", source_uri)
        return IngestResult(source_uri, "error", message=f"parse failed: {exc}")
    if not parsed.markdown.strip():
        return IngestResult(source_uri, "skipped", message="no text extracted (scanned PDF? add OCR)")

    version = old_version + 1
    store = store or get_store(settings)
    store_key = f"{doc_id}/v{version}"
    store.put(store_key, f"raw{Path(name).suffix.lower()}", data)
    store.put(store_key, "content.md", parsed.markdown.encode("utf-8"))

    embedder = embedder or get_embedder(settings)
    chunks, contexts, vectors = build_chunks(parsed.title, parsed.markdown, settings, embedder)

    frontmatter = dict(parsed.frontmatter)
    file_tags = {t.strip() for t in frontmatter.pop("tags", "").strip("[]").split(",") if t.strip()}
    metadata = {
        **frontmatter,
        "tags": sorted(file_tags | set(tags)),
        "input_tags": tags,  # tags given at ingest time; used to detect tag-only changes
        "ext": Path(name).suffix.lower(),
        "file_name": name,
        **(extra_metadata or {}),
    }

    with connection(settings) as conn, conn.transaction():
        conn.execute(
            """
            INSERT INTO documents (id, source_uri, title, mime_type, content_hash, version, acl_groups,
                                   metadata, store_key, char_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
            ON CONFLICT (source_uri) DO UPDATE SET
                title = EXCLUDED.title, mime_type = EXCLUDED.mime_type,
                content_hash = EXCLUDED.content_hash, version = EXCLUDED.version,
                acl_groups = EXCLUDED.acl_groups, metadata = EXCLUDED.metadata,
                store_key = EXCLUDED.store_key, char_count = EXCLUDED.char_count, updated_at = now()
            """,
            (doc_id, source_uri, parsed.title, parsed.mime_type, content_hash, version, groups,
             json.dumps(metadata), store_key, len(parsed.markdown)),
        )
        write_chunks(conn, doc_id, chunks, contexts, vectors, groups, metadata, settings)

    if old_store_key and old_store_key != store_key:
        store.delete(old_store_key)  # keep only the latest version in the POC

    status = "updated" if existing else "created"
    return IngestResult(source_uri, status, str(doc_id), len(chunks))


def iter_files(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    files = []
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS or part.startswith(".") for part in path.relative_to(root).parts[:-1]):
            continue
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in SUPPORTED_EXTS:
            files.append(path)
    return files


def ingest_path(
    root: Path,
    *,
    source_name: str | None = None,
    acl_groups: list[str] | None = None,
    tags: list[str] | None = None,
    prune: bool = False,
    workers: int | None = None,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    on_result=None,
) -> list[IngestResult]:
    """Ingest a file or folder. Source URIs are `local://<source_name>/<relative path>`,
    so the same folder ingested from another machine maps to the same documents."""
    settings = settings or get_settings()
    check_embedding_compatible(settings)
    root = Path(root).resolve()
    base = root.parent if root.is_file() else root
    source_name = source_name or base.name
    files = iter_files(root)
    embedder = embedder or get_embedder(settings)
    store = get_store(settings)

    def job(path: Path) -> IngestResult:
        rel = path.relative_to(base).as_posix()
        folder = str(Path(rel).parent) if Path(rel).parent != Path(".") else ""
        result = ingest_file(
            path, source_uri=f"local://{source_name}/{rel}", acl_groups=acl_groups, tags=tags,
            extra_metadata={"folder": folder, "source": source_name},
            settings=settings, embedder=embedder, store=store,
        )
        if on_result:
            on_result(result)
        return result

    with ThreadPoolExecutor(max_workers=workers or settings.ingest_workers) as pool:
        results = list(pool.map(job, files))

    if prune and root.is_dir():
        seen = {r.source_uri for r in results}
        prefix = f"local://{source_name}/"
        with connection(settings) as conn:
            rows = conn.execute("SELECT id, source_uri FROM documents WHERE source_uri LIKE %s",
                                (prefix.replace("%", r"\%").replace("_", r"\_") + "%",)).fetchall()
        for doc_id, uri in rows:
            if uri not in seen:
                delete_document(str(doc_id), settings=settings)
                results.append(IngestResult(uri, "deleted", str(doc_id)))
    return results


def delete_document(document_id: str, settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    with connection(settings) as conn, conn.transaction():
        row = conn.execute("DELETE FROM documents WHERE id = %s RETURNING store_key", (document_id,)).fetchone()
    if row:
        get_store(settings).delete(row[0].split("/")[0])
    return bool(row)
