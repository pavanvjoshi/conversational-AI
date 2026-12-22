"""Retrieval evaluation against a golden question set.

File format (JSONL), one question per line, in either form:
  {"question": "...", "expected": ["deploy-runbook.md"], "groups": ["everyone"]}
  {"question": "...", "kind": "conflict", "evidence": [{"doc": "plan.docx", "text": "Launch: 3 May"}, ...],
   "forbidden": ["board-notes.md"], "groups": ["everyone"], "answer": "..."}

`expected` holds substrings of the source URI or title; any one counts, wherever it matched in the document.
`evidence` is stricter: every listed text must be in the results, in a chunk of that document.
`forbidden` documents must never be returned: that would be an access leak.
Questions with neither `expected` nor `evidence` have no answer in the files. Search can't pass or fail them;
only the assistant's reply can.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import Settings, get_settings
from .search import Hit, hybrid_search


def _matches(hit: Hit, expected: list[str]) -> bool:
    haystack = f"{hit.source_uri} {hit.title}".lower()
    return any(e.lower() in haystack for e in expected)


def _flat(text: str) -> str:
    return " ".join(text.lower().split())


def _rank(row: dict, hits: list[Hit]) -> int | None:
    """How many results must be read to have the full answer. None if they never contain it."""
    if row.get("evidence"):
        needed = []
        for item in row["evidence"]:
            found = next((i for i, h in enumerate(hits, 1)
                          if h.source_uri.endswith("/" + item["doc"]) and _flat(item["text"]) in _flat(h.content)), None)
            if found is None:
                return None
            needed.append(found)
        return max(needed)
    return next((i for i, h in enumerate(hits, 1) if _matches(h, row["expected"])), None)


def evaluate(path: Path, k: int = 5, settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    details = []
    for row in rows:
        groups = row.get("groups") or [settings.default_acl_group]
        hits = hybrid_search(row["question"], groups, top_k=k, settings=settings)
        scored = bool(row.get("evidence") or row.get("expected"))
        details.append({
            "question": row["question"],
            "kind": row.get("kind", "general"),
            "groups": groups,
            "scored": scored,
            "rank": _rank(row, hits) if scored else None,
            "leaked": [h.source_uri for h in hits if row.get("forbidden") and _matches(h, row["forbidden"])],
            "top": [h.title for h in hits[:3]],
        })
    scored = [d for d in details if d["scored"]]
    kinds: dict[str, dict] = {}
    for d in details:
        kind = kinds.setdefault(d["kind"], {"questions": 0, "scored": 0, "found": 0, "leaks": 0})
        kind["questions"] += 1
        kind["scored"] += d["scored"]
        kind["found"] += bool(d["rank"])
        kind["leaks"] += bool(d["leaked"])
    n = len(scored) or 1
    return {
        "questions": len(details),
        "scored": len(scored),
        f"hit_rate@{k}": sum(1 for d in scored if d["rank"]) / n,
        "mrr": sum(1 / d["rank"] for d in scored if d["rank"]) / n,
        "leaks": sum(bool(d["leaked"]) for d in details),
        "kinds": kinds,
        "misses": [d for d in scored if not d["rank"]],
        "details": details,
    }
