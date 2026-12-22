"""Database access. Every module gets connections from here."""

from __future__ import annotations

import atexit
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from .config import Settings, get_settings

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"

_pools: dict[str, ConnectionPool] = {}
_pools_lock = threading.Lock()


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


def get_pool(settings: Settings | None = None) -> ConnectionPool:
    settings = settings or get_settings()
    url = settings.database_url
    with _pools_lock:  # threads that start together must share one pool
        if url not in _pools:
            _pools[url] = ConnectionPool(
                url, min_size=1, max_size=max(4, settings.ingest_workers + 2),
                configure=_configure, open=True,
            )
        return _pools[url]


@contextmanager
def connection(settings: Settings | None = None) -> Iterator[psycopg.Connection]:
    with get_pool(settings).connection() as conn:
        yield conn


def close_pools() -> None:
    for pool in _pools.values():
        pool.close()
    _pools.clear()


atexit.register(close_pools)


def init_db(settings: Settings | None = None, reset: bool = False) -> None:
    """Create the extension, tables and indexes. `reset` drops all data first."""
    settings = settings or get_settings()
    sql = SCHEMA_PATH.read_text().replace("{dim}", str(settings.embedding_dim))
    # Plain connection: register_vector needs the extension to exist first.
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        if reset:
            conn.execute("DROP TABLE IF EXISTS chunks, documents, kb_meta CASCADE")
        conn.execute(sql)
        conn.execute(
            "INSERT INTO kb_meta (key, value) VALUES ('embedding_model', %s), ('embedding_dim', %s) "
            "ON CONFLICT (key) DO NOTHING",
            (embedding_signature(settings), str(settings.embedding_dim)),
        )


def embedding_signature(settings: Settings) -> str:
    return f"{settings.embedding_provider}:{settings.embedding_model}"


def get_meta(conn: psycopg.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT key, value FROM kb_meta").fetchall())


def check_embedding_compatible(settings: Settings | None = None) -> None:
    """Refuse to mix vectors from different embedding models in one index."""
    settings = settings or get_settings()
    with connection(settings) as conn:
        meta = get_meta(conn)
    stored_model, stored_dim = meta.get("embedding_model"), meta.get("embedding_dim")
    if stored_model and (
        stored_model != embedding_signature(settings) or stored_dim != str(settings.embedding_dim)
    ):
        raise RuntimeError(
            f"Index was built with {stored_model} ({stored_dim} dims) but settings say "
            f"{embedding_signature(settings)} ({settings.embedding_dim} dims). "
            "Run `kb reindex` to re-embed everything with the new model."
        )
