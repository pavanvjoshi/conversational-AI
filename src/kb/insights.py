"""Read-only views of the knowledge base for the console: what is stored, how it was cut,
and why a search returned what it did.

Like search.py, every query that returns content or counts filters by access group in SQL.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import Settings, get_settings
from .db import connection
from .search import KEYWORD_QUERY_SQL

TINY_TOKENS = 30
# Longest input the default local model (bge-small) reads; anything after this is ignored.
LOCAL_MODEL_MAX_TOKENS = 512
TABLE_RULE_RE = re.compile(r"^\s*\|?\s*:?-{3,}")


@dataclass
class KeywordReport:
    tsquery: str
    matches: int  # chunks the keyword leg can return
    all_words: int  # chunks containing every word, which rank first
    words: list[tuple[str, int]]  # (stemmed word, chunks containing it)


def known_groups(settings: Settings | None = None) -> list[str]:
    """Group names only, for the console's "view as" picker."""
    with connection(settings) as conn:
        rows = conn.execute("SELECT DISTINCT unnest(acl_groups) AS g FROM documents ORDER BY g").fetchall()
    return [r[0] for r in rows]


def overview(user_groups: list[str], settings: Settings | None = None) -> dict:
    with connection(settings) as conn:
        docs, chars = conn.execute(
            "SELECT count(*), coalesce(sum(char_count), 0) FROM documents WHERE acl_groups && %s::text[]",
            (user_groups,)).fetchone()
        chunks, tokens, noted = conn.execute(
            "SELECT count(*), coalesce(sum(token_count), 0), count(context) FROM chunks "
            "WHERE acl_groups && %s::text[]", (user_groups,)).fetchone()
        by_type = conn.execute(
            "SELECT coalesce(metadata->>'ext', '?'), count(*) FROM documents "
            "WHERE acl_groups && %s::text[] GROUP BY 1 ORDER BY 2 DESC, 1", (user_groups,)).fetchall()
    return {"documents": docs, "chars": int(chars), "chunks": chunks, "tokens": int(tokens),
            "chunks_with_notes": noted, "by_type": by_type}


def list_chunks(user_groups: list[str], document_id: str | None = None, limit: int = 5000,
                settings: Settings | None = None) -> list[dict]:
    with connection(settings) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.document_id::text, d.title, c.ord, c.heading_path, c.content, c.context, c.token_count
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.acl_groups && %(groups)s::text[]
              AND (%(doc)s::uuid IS NULL OR c.document_id = %(doc)s::uuid)
            ORDER BY d.title, d.id, c.ord LIMIT %(limit)s
            """, {"groups": user_groups, "doc": document_id, "limit": limit}).fetchall()
    keys = ("id", "document_id", "title", "ord", "heading_path", "content", "context", "token_count")
    return [dict(zip(keys, r)) for r in rows]


def keyword_report(query: str, user_groups: list[str], settings: Settings | None = None) -> KeywordReport:
    """Why the keyword leg did or did not match."""
    with connection(settings) as conn:
        tsquery, matches, all_words = conn.execute(
            f"""
            WITH q AS (SELECT {KEYWORD_QUERY_SQL} AS tsq, websearch_to_tsquery('english', %(query)s) AS every)
            SELECT coalesce(q.tsq::text, ''),
                   (SELECT count(*) FROM chunks c WHERE c.acl_groups && %(groups)s::text[] AND c.tsv @@ q.tsq),
                   (SELECT count(*) FROM chunks c WHERE c.acl_groups && %(groups)s::text[] AND c.tsv @@ q.every)
            FROM q
            """, {"query": query, "groups": user_groups}).fetchone()
        words = conn.execute(
            """
            SELECT t.lexeme, (SELECT count(*) FROM chunks c WHERE c.acl_groups && %s::text[]
                              AND c.tsv @@ quote_literal(t.lexeme)::tsquery)
            FROM unnest(to_tsvector('english', %s)) t ORDER BY t.positions[1], t.lexeme
            """, (user_groups, query)).fetchall()
    return KeywordReport(tsquery, matches, all_words, [(w, n) for w, n in words])


def embedding_map(user_groups: list[str], query_vector: np.ndarray | None = None, limit: int = 2000,
                  settings: Settings | None = None) -> dict:
    """Chunk vectors flattened to 2D with PCA. A rough picture: distances are not exact."""
    with connection(settings) as conn:
        rows = conn.execute(
            """
            SELECT c.document_id::text, d.title, c.ord, c.heading_path, left(c.content, 160), c.embedding
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.acl_groups && %s::text[] ORDER BY c.id LIMIT %s
            """, (user_groups, limit)).fetchall()
    if len(rows) < 3:
        return {"points": [], "query": None, "explained": 0.0}
    vectors = np.stack([r[5].to_numpy() for r in rows]).astype(np.float32)
    mean = vectors.mean(axis=0)
    _, singular, axes = np.linalg.svd(vectors - mean, full_matrices=False)
    xy = (vectors - mean) @ axes[:2].T
    similarity = vectors @ query_vector if query_vector is not None else [None] * len(rows)
    total = float((singular ** 2).sum()) or 1.0
    points = [{"document_id": r[0], "title": r[1], "ord": r[2], "heading_path": r[3], "preview": r[4],
               "x": float(p[0]), "y": float(p[1]), "similarity": None if s is None else float(s)}
              for r, p, s in zip(rows, xy, similarity)]
    query_xy = None
    if query_vector is not None:
        q = (query_vector - mean) @ axes[:2].T
        query_xy = (float(q[0]), float(q[1]))
    return {"points": points, "query": query_xy, "explained": float((singular[:2] ** 2).sum()) / total}


def chunk_issues(content: str, heading_path: str, token_count: int,
                 settings: Settings | None = None) -> list[str]:
    """Simple checks for chunks that are likely to retrieve badly."""
    settings = settings or get_settings()
    issues = []
    if token_count < TINY_TOKENS:
        issues.append("Very short")
    if not heading_path and not content.startswith("## "):  # joined sections keep their headings in the text
        issues.append("No heading")
    lines = [line for line in content.splitlines() if line.strip()]
    if lines and lines[0].lstrip().startswith("|") and not any(TABLE_RULE_RE.match(x) for x in lines[1:2]):
        issues.append("Table without header")
    if settings.embedding_provider == "local" and token_count > LOCAL_MODEL_MAX_TOKENS:
        issues.append("Longer than the embedding model reads")
    return issues
