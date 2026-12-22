"""Retrieval evaluation against a golden question set.

File format (JSONL), one question per line:
  {"question": "How do I roll back a deploy?", "expected": ["deploy-runbook.md"], "groups": ["everyone"]}
`expected` holds substrings of the source URI or title of documents that answer the question.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import Settings, get_settings
from .search import hybrid_search


def _matches(hit, expected: list[str]) -> bool:
    haystack = f"{hit.source_uri} {hit.title}".lower()
    return any(e.lower() in haystack for e in expected)


def evaluate(path: Path, k: int = 5, settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    per_question = []
    for row in rows:
        groups = row.get("groups") or [settings.default_acl_group]
        hits = hybrid_search(row["question"], groups, top_k=k, settings=settings)
        rank = next((i + 1 for i, h in enumerate(hits) if _matches(h, row["expected"])), None)
        per_question.append({
            "question": row["question"],
            "rank": rank,
            "top": [h.title for h in hits[:3]],
        })
    n = len(per_question) or 1
    return {
        "questions": len(per_question),
        f"hit_rate@{k}": sum(1 for q in per_question if q["rank"]) / n,
        "mrr": sum(1 / q["rank"] for q in per_question if q["rank"]) / n,
        "misses": [q for q in per_question if not q["rank"]],
        "details": per_question,
    }
