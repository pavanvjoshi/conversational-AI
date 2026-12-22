"""Hybrid retrieval: keyword (Postgres full-text) + vector (pgvector HNSW), fused with
reciprocal rank fusion (RRF), filtered by access groups and metadata, then optionally reranked.

Access control is applied INSIDE both SQL legs, before ranking. Never post-filter.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from .chunking import place
from .config import Settings, get_settings
from .db import connection
from .embeddings import Embedder, get_embedder
from .rerank import NoopReranker, Reranker, get_reranker
from .storage import get_store


@dataclass
class Hit:
    chunk_id: int
    document_id: str
    title: str
    source_uri: str
    heading_path: str
    content: str
    ord: int
    score: float
    keyword_rank: int | None
    vector_rank: int | None
    updated_at: str

    def to_dict(self) -> dict:
        return asdict(self)


# Turns a question into a keyword query (a scalar subquery on %(query)s).
# Plain questions match chunks with ANY of the words, because no single chunk contains them all.
# If the user typed operators ("exact phrase" or -word), their query is used as written.
KEYWORD_QUERY_SQL = """(
    SELECT CASE WHEN %(query)s ~ '"|(^|\\s)-\\w' THEN websearch_to_tsquery('english', %(query)s)
                ELSE (SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery
                      FROM unnest(to_tsvector('english', %(query)s)))
           END
)"""

FUSION_SQL = f"""
WITH q AS (SELECT {KEYWORD_QUERY_SQL} AS tsq,
                  websearch_to_tsquery('english', %(query)s) AS all_words),
keyword AS (
    SELECT c.id, row_number() OVER (ORDER BY c.tsv @@ q.all_words DESC, ts_rank(c.tsv, q.tsq, 1) DESC, c.id) AS rank
    FROM chunks c, q
    WHERE c.tsv @@ q.tsq
      AND c.acl_groups && %(groups)s::text[]
      AND (%(meta)s::jsonb IS NULL OR c.metadata @> %(meta)s::jsonb)
      AND (%(doc_ids)s::uuid[] IS NULL OR c.document_id = ANY(%(doc_ids)s::uuid[]))
    ORDER BY c.tsv @@ q.all_words DESC, ts_rank(c.tsv, q.tsq, 1) DESC, c.id
    LIMIT %(candidates)s
),
vector AS (
    SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> %(embedding)s::vector) AS rank
    FROM chunks c
    WHERE c.acl_groups && %(groups)s::text[]
      AND (%(meta)s::jsonb IS NULL OR c.metadata @> %(meta)s::jsonb)
      AND (%(doc_ids)s::uuid[] IS NULL OR c.document_id = ANY(%(doc_ids)s::uuid[]))
    ORDER BY c.embedding <=> %(embedding)s::vector
    LIMIT %(candidates)s
),
fused AS (
    SELECT id,
           sum(1.0 / (%(rrf_k)s + rank)) AS score,
           min(rank) FILTER (WHERE src = 'k') AS keyword_rank,
           min(rank) FILTER (WHERE src = 'v') AS vector_rank
    FROM (SELECT id, rank, 'k' AS src FROM keyword
          UNION ALL
          SELECT id, rank, 'v' AS src FROM vector) legs
    GROUP BY id
)
SELECT c.id, c.document_id::text, d.title, d.source_uri, c.heading_path, c.content, c.ord,
       f.score, f.keyword_rank, f.vector_rank, d.updated_at::text
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC, c.id
LIMIT %(limit)s
"""


def hybrid_search(
    query: str,
    user_groups: list[str],
    *,
    top_k: int | None = None,
    candidates: int | None = None,
    tags: list[str] | None = None,
    metadata_filter: dict | None = None,
    document_ids: list[str] | None = None,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> list[Hit]:
    settings = settings or get_settings()
    top_k = top_k or settings.search_top_k
    candidates = candidates or settings.search_candidates
    embedder = embedder or get_embedder(settings)
    reranker = reranker or get_reranker(settings)
    if not query.strip() or not user_groups:
        return []

    meta = dict(metadata_filter or {})
    if tags:
        meta["tags"] = tags
    query_vec = np.asarray(embedder.embed_query(query), dtype=np.float32)
    use_rerank = not isinstance(reranker, NoopReranker)

    params = {
        "query": query,
        "groups": list(user_groups),
        "meta": json.dumps(meta) if meta else None,
        "doc_ids": document_ids or None,
        "embedding": query_vec,
        "candidates": candidates,
        "rrf_k": settings.rrf_k,
        "limit": candidates if use_rerank else top_k,
    }
    with connection(settings) as conn, conn.transaction():
        conn.execute(f"SET LOCAL hnsw.ef_search = {int(settings.hnsw_ef_search)}")
        # pgvector >= 0.8: keep scanning the graph until enough rows pass the filters
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(FUSION_SQL, params).fetchall()

    hits = [Hit(*row[:7], float(row[7]), row[8], row[9], row[10]) for row in rows]
    if use_rerank and hits:
        order = reranker.rerank(query, [f"{place(h.title, h.heading_path)}\n{h.content}" for h in hits], top_k)
        hits = [Hit(**{**hits[i].to_dict(), "score": score}) for i, score in order]
    return hits[:top_k]


def get_neighbors(document_id: str, ord_: int, user_groups: list[str], radius: int = 1,
                  settings: Settings | None = None) -> list[dict]:
    """Chunks around a hit, for 'small-to-big' context expansion."""
    with connection(settings) as conn:
        rows = conn.execute(
            "SELECT ord, heading_path, content FROM chunks WHERE document_id = %s "
            "AND ord BETWEEN %s AND %s AND acl_groups && %s::text[] ORDER BY ord",
            (document_id, ord_ - radius, ord_ + radius, list(user_groups)),
        ).fetchall()
    return [{"ord": r[0], "heading_path": r[1], "content": r[2]} for r in rows]


def get_document(document_id: str, user_groups: list[str], settings: Settings | None = None) -> dict | None:
    """Full normalized markdown of a document, only if the user may see it."""
    settings = settings or get_settings()
    with connection(settings) as conn:
        row = conn.execute(
            "SELECT id::text, title, source_uri, store_key, metadata, updated_at::text FROM documents "
            "WHERE id = %s AND acl_groups && %s::text[]",
            (document_id, list(user_groups)),
        ).fetchone()
    if not row:
        return None
    doc_id, title, uri, store_key, metadata, updated = row
    markdown = get_store(settings).get(store_key, "content.md").decode("utf-8")
    return {"id": doc_id, "title": title, "source_uri": uri, "metadata": metadata,
            "updated_at": updated, "markdown": markdown}


def list_documents(user_groups: list[str], title_contains: str | None = None, tag: str | None = None,
                   limit: int = 50, offset: int = 0, settings: Settings | None = None) -> list[dict]:
    """The catalog: what exists, without reading it."""
    with connection(settings) as conn:
        rows = conn.execute(
            """
            SELECT id::text, title, source_uri, metadata->'tags', char_count, updated_at::text
            FROM documents
            WHERE acl_groups && %(groups)s::text[]
              AND (%(title)s::text IS NULL OR title ILIKE '%%' || %(title)s || '%%'
                   OR source_uri ILIKE '%%' || %(title)s || '%%')
              AND (%(tag)s::text IS NULL OR metadata->'tags' ? %(tag)s)
            ORDER BY updated_at DESC
            LIMIT %(limit)s OFFSET %(offset)s
            """,
            {"groups": list(user_groups), "title": title_contains, "tag": tag, "limit": limit, "offset": offset},
        ).fetchall()
    return [{"id": r[0], "title": r[1], "source_uri": r[2], "tags": r[3] or [], "chars": r[4],
             "updated_at": r[5]} for r in rows]
