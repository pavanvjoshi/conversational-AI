"""Document store: the raw upload and its normalized markdown, per document version.

This is the system of record that every index is rebuilt from. The POC writes to a local
folder; an S3/GCS/Azure Blob implementation only needs the same four methods.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol

from .config import Settings, get_settings


class DocumentStore(Protocol):
    def put(self, key: str, name: str, data: bytes) -> None: ...
    def get(self, key: str, name: str) -> bytes: ...
    def exists(self, key: str, name: str) -> bool: ...
    def delete(self, key: str) -> None: ...


class LocalDocumentStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str, name: str = "") -> Path:
        path = (self.root / key / name).resolve()
        if self.root.resolve() not in path.parents and path != self.root.resolve():
            raise ValueError(f"Invalid store path: {key}/{name}")
        return path

    def put(self, key: str, name: str, data: bytes) -> None:
        path = self._path(key, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def get(self, key: str, name: str) -> bytes:
        return self._path(key, name).read_bytes()

    def exists(self, key: str, name: str) -> bool:
        return self._path(key, name).exists()

    def delete(self, key: str) -> None:
        shutil.rmtree(self._path(key), ignore_errors=True)


def get_store(settings: Settings | None = None) -> DocumentStore:
    settings = settings or get_settings()
    return LocalDocumentStore(settings.store_dir)
