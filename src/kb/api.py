"""HTTP API. Run with: uv run uvicorn kb.api:app --reload

POC identity: the caller's groups come from the X-User-Groups header (comma-separated).
Replace with real SSO (OIDC/JWT groups claim) before anyone outside the team uses it.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from .agent import ask
from .config import get_settings
from .db import check_embedding_compatible, connection
from .ingest import delete_document, ingest_file
from .search import get_document, hybrid_search, list_documents

app = FastAPI(title="Knowledge assistant POC", version="0.1.0")


def user_groups(x_user_groups: str | None = Header(default=None)) -> list[str]:
    settings = get_settings()
    groups = {g.strip() for g in (x_user_groups or "").split(",") if g.strip()}
    groups.add(settings.default_acl_group)
    return sorted(groups)


class AskRequest(BaseModel):
    question: str
    history: list[dict] | None = None


@app.get("/health")
def health() -> dict:
    with connection() as conn:
        docs, chunks = conn.execute(
            "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)").fetchone()
    return {"status": "ok", "documents": docs, "chunks": chunks}


@app.post("/documents")
def upload_documents(
    files: list[UploadFile] = File(...),
    acl_groups: str = Form(""),
    tags: str = Form(""),
    collection: str = Form("uploads"),
) -> dict:
    """Upload one or more files. Same file name in the same collection = new version of that document."""
    check_embedding_compatible()
    groups = [g.strip() for g in acl_groups.split(",") if g.strip()]
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for upload in files:
            name = Path(upload.filename or "upload").name
            path = Path(tmp) / name
            with path.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            result = ingest_file(path, source_uri=f"upload://{collection}/{name}", display_name=name,
                                 acl_groups=groups, tags=tag_list,
                                 extra_metadata={"source": f"upload:{collection}"})
            results.append(result.to_dict())
    return {"results": results}


@app.get("/documents")
def documents(title: str | None = None, tag: str | None = None, limit: int = 50, offset: int = 0,
              groups: list[str] = Depends(user_groups)) -> dict:
    return {"documents": list_documents(groups, title, tag, min(limit, 500), offset)}


@app.get("/documents/{document_id}")
def document(document_id: str, groups: list[str] = Depends(user_groups)) -> dict:
    doc = get_document(document_id, groups)
    if not doc:
        raise HTTPException(404, "Not found")
    return doc


@app.delete("/documents/{document_id}")
def remove_document(document_id: str) -> dict:
    if not delete_document(document_id):
        raise HTTPException(404, "Not found")
    return {"deleted": document_id}


@app.get("/search")
def search(q: str, k: int = 8, tag: list[str] | None = None,
           groups: list[str] = Depends(user_groups)) -> dict:
    hits = hybrid_search(q, groups, top_k=min(k, 50), tags=tag)
    return {"query": q, "hits": [h.to_dict() for h in hits]}


@app.post("/ask")
def ask_endpoint(body: AskRequest, groups: list[str] = Depends(user_groups)) -> dict:
    answer = ask(body.question, groups, history=body.history)
    return {
        "answer": answer.text,
        "sources": [asdict(s) for s in answer.sources],
        "steps": answer.steps,
        "tool_calls": answer.tool_calls,
        "usage": answer.usage,
    }
