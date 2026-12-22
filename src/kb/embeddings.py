"""Pluggable embedding providers. Pick one with KB_EMBEDDING_PROVIDER.

Changing provider/model/dimension later is supported: run `kb reindex`.
API request shapes below follow each provider's public docs at the time of writing;
check the current docs if a call fails.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Protocol

import httpx
import numpy as np

from .chunking import estimate_tokens
from .config import Settings, get_settings


class Embedder(Protocol):
    dim: int
    max_input_tokens: int | None  # longer input is cut off by the model; None if far above any chunk size

    def count_tokens(self, text: str) -> int: ...
    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)


def _post_with_retry(url: str, headers: dict, payload: dict, attempts: int = 5) -> dict:
    delay = 1.0
    for attempt in range(attempts):
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=60)
            if response.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                time.sleep(delay)
                delay *= 2
                continue
            response.raise_for_status()
            return response.json()
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


class _EstimatedTokens:
    """For models whose limit is far above any chunk size, so an estimate is enough."""

    max_input_tokens: int | None = None

    def count_tokens(self, text: str) -> int:
        return estimate_tokens(text)


class HashEmbedder(_EstimatedTokens):
    """Offline feature-hashing embedder. Deterministic, dependency-free, NOT semantic.
    Use it for tests and wiring checks only."""

    def __init__(self, dim: int):
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = re.findall(r"[a-z0-9]+", text.lower())
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            vec[index] += 1.0 if digest[4] & 1 else -1.0
        return _normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


class LocalEmbedder:
    """fastembed (ONNX, CPU). Install with `uv sync --extra local`."""

    def __init__(self, model: str, dim: int):
        from fastembed import TextEmbedding
        from tokenizers import Tokenizer

        self.model = TextEmbedding(model_name=model)
        self.dim = dim
        # A separate copy, so counting never changes how the model itself cuts its input.
        own = self.model.model.tokenizer
        self.max_input_tokens = (own.truncation or {}).get("max_length", 512)
        self._tokenizer = Tokenizer.from_str(own.to_str())
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def _check(self, vec: np.ndarray) -> np.ndarray:
        if vec.shape[0] != self.dim:
            raise ValueError(f"Model returns {vec.shape[0]} dims but KB_EMBEDDING_DIM={self.dim}")
        return _normalize(np.asarray(vec))

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._check(v) for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> np.ndarray:
        return self._check(next(iter(self.model.embed([text]))))


class VoyageEmbedder(_EstimatedTokens):
    URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, model: str, dim: int, api_key: str, batch_size: int = 64):
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def _call(self, texts: list[str], input_type: str) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            payload = {
                "input": texts[i:i + self.batch_size],
                "model": self.model,
                "input_type": input_type,
                "output_dimension": self.dim,
            }
            data = _post_with_retry(self.URL, self.headers, payload)["data"]
            out.extend(_normalize(np.array(item["embedding"], dtype=np.float32))
                       for item in sorted(data, key=lambda d: d["index"]))
        return out

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return self._call(texts, "document")

    def embed_query(self, text: str) -> np.ndarray:
        return self._call([text], "query")[0]


class OpenAIEmbedder(_EstimatedTokens):
    URL = "https://api.openai.com/v1/embeddings"

    def __init__(self, model: str, dim: int, api_key: str, batch_size: int = 64):
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            payload = {"input": texts[i:i + self.batch_size], "model": self.model, "dimensions": self.dim}
            data = _post_with_retry(self.URL, self.headers, payload)["data"]
            out.extend(_normalize(np.array(item["embedding"], dtype=np.float32))
                       for item in sorted(data, key=lambda d: d["index"]))
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class AzureEmbedder(OpenAIEmbedder):
    """OpenAI embeddings hosted on Azure. The model name is the Azure deployment name."""

    def __init__(self, deployment: str, dim: int, endpoint: str, api_key: str, api_version: str, batch_size: int = 64):
        super().__init__(deployment, dim, api_key, batch_size)
        self.URL = f"{endpoint.rstrip('/')}/openai/deployments/{deployment}/embeddings?api-version={api_version}"
        self.headers = {"api-key": api_key}


_cache: dict[tuple, Embedder] = {}


def get_embedder(settings: Settings | None = None) -> Embedder:
    settings = settings or get_settings()
    key = (settings.embedding_provider, settings.embedding_model, settings.embedding_dim)
    if key in _cache:
        return _cache[key]
    provider = settings.embedding_provider
    if provider == "hash":
        embedder: Embedder = HashEmbedder(settings.embedding_dim)
    elif provider == "local":
        embedder = LocalEmbedder(settings.embedding_model, settings.embedding_dim)
    elif provider == "voyage":
        if not settings.voyage_api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        embedder = VoyageEmbedder(settings.embedding_model, settings.embedding_dim,
                                  settings.voyage_api_key, settings.embedding_batch_size)
    elif provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        embedder = OpenAIEmbedder(settings.embedding_model, settings.embedding_dim,
                                  settings.openai_api_key, settings.embedding_batch_size)
    elif provider == "azure":
        if not (settings.azure_openai_api_key and settings.azure_openai_endpoint):
            raise RuntimeError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY are not set")
        embedder = AzureEmbedder(settings.embedding_model, settings.embedding_dim, settings.azure_openai_endpoint,
                                 settings.azure_openai_api_key, settings.azure_embedding_api_version,
                                 settings.embedding_batch_size)
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
    _cache[key] = embedder
    return embedder
