"""Optional second-stage reranking of fused search candidates."""

from __future__ import annotations

from typing import Protocol

from .config import Settings, get_settings
from .embeddings import _post_with_retry


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        """Return (index into documents, score), best first."""
        ...


class NoopReranker:
    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        return [(i, 0.0) for i in range(min(top_k, len(documents)))]


class VoyageReranker:
    URL = "https://api.voyageai.com/v1/rerank"

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        payload = {"query": query, "documents": documents, "model": self.model, "top_k": top_k}
        data = _post_with_retry(self.URL, self.headers, payload)["data"]
        return [(item["index"], float(item["relevance_score"])) for item in data]


def get_reranker(settings: Settings | None = None) -> Reranker:
    settings = settings or get_settings()
    if settings.rerank_provider == "voyage":
        if not settings.voyage_api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        return VoyageReranker(settings.rerank_model, settings.voyage_api_key)
    return NoopReranker()
