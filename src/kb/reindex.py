"""Rebuild derived data without re-reading sources.

`reembed_all` re-embeds every chunk from the stored text, e.g. after switching embedding model
or dimension. `rechunk_all` cuts every stored document again, e.g. after changing chunk settings.
Indexes are derived, so this is a rebuild, not a migration.
"""

from __future__ import annotations

import psycopg

from .chunking import embedding_text
from .config import Settings, get_settings
from .db import check_embedding_compatible, connection, embedding_signature
from .embeddings import get_embedder
from .ingest import build_chunks, write_chunks
from .storage import get_store


def reembed_all(settings: Settings | None = None, batch_size: int = 256, progress=None) -> int:
    settings = settings or get_settings()
    dim = int(settings.embedding_dim)
    # Schema change on a plain connection (the pool's connections have the vector type registered).
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute("DROP INDEX IF EXISTS chunks_embedding_idx")
        conn.execute("ALTER TABLE chunks DROP COLUMN IF EXISTS embedding")
        conn.execute(f"ALTER TABLE chunks ADD COLUMN embedding vector({dim})")

    embedder = get_embedder(settings)
    signature = embedding_signature(settings)
    done = 0
    last_id = 0
    while True:
        with connection(settings) as conn:
            rows = conn.execute(
                "SELECT c.id, d.title, c.heading_path, c.content, c.context FROM chunks c "
                "JOIN documents d ON d.id = c.document_id WHERE c.id > %s ORDER BY c.id LIMIT %s",
                (last_id, batch_size),
            ).fetchall()
        if not rows:
            break
        vectors = embedder.embed_documents([embedding_text(r[1], r[2], r[3], r[4]) for r in rows])
        with connection(settings) as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "UPDATE chunks SET embedding = %s, embedding_model = %s WHERE id = %s",
                [(vec, signature, r[0]) for r, vec in zip(rows, vectors)],
            )
        last_id = rows[-1][0]
        done += len(rows)
        if progress:
            progress(done)

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute("ALTER TABLE chunks ALTER COLUMN embedding SET NOT NULL")
        conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks "
                     "USING hnsw (embedding vector_cosine_ops)")
        conn.execute("INSERT INTO kb_meta (key, value) VALUES ('embedding_model', %s), ('embedding_dim', %s) "
                     "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (signature, str(dim)))
    return done


def rechunk_all(settings: Settings | None = None, progress=None) -> tuple[int, int]:
    """Rebuild every document's chunks from its stored text. Returns (documents, chunks)."""
    settings = settings or get_settings()
    check_embedding_compatible(settings)
    embedder, store = get_embedder(settings), get_store(settings)
    with connection(settings) as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM documents ORDER BY id").fetchall()]
    done = total = 0
    for doc_id in ids:
        with connection(settings) as conn:
            row = conn.execute("SELECT title, store_key FROM documents WHERE id = %s", (doc_id,)).fetchone()
        if not row:
            continue  # deleted meanwhile
        title, store_key = row
        built = build_chunks(title, store.get(store_key, "content.md").decode("utf-8"), settings, embedder)
        with connection(settings) as conn, conn.transaction():
            # Read access and metadata now, under a lock, so a change made while embedding is not undone.
            current = conn.execute("SELECT acl_groups, metadata FROM documents WHERE id = %s AND store_key = %s "
                                   "FOR UPDATE", (doc_id, store_key)).fetchone()
            if not current:
                continue  # a newer version was ingested meanwhile, with fresh chunks
            write_chunks(conn, doc_id, *built, current[0], current[1], settings)
        done += 1
        total += len(built[0])
        if progress:
            progress(done)
    return done, total
