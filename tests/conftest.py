"""Database tests need a Postgres with pgvector. Set KB_TEST_DATABASE_URL, e.g.
KB_TEST_DATABASE_URL=postgresql://kb:kb@localhost:5432/kb_test (the database is wiped).
They use the offline hash embedder, so no API keys are needed."""

import os
from pathlib import Path

import pytest

from kb.config import Settings

TEST_DB = os.environ.get("KB_TEST_DATABASE_URL")
SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture
def settings(tmp_path):
    if not TEST_DB:
        pytest.skip("KB_TEST_DATABASE_URL not set")
    from kb.db import init_db

    s = Settings(
        _env_file=None,
        database_url=TEST_DB,
        store_dir=str(tmp_path / "store"),
        embedding_provider="hash",
        embedding_model="hash",
        embedding_dim=256,
        rerank_provider="none",
        contextualize=False,
        ingest_workers=2,
    )
    init_db(s, reset=True)
    return s


@pytest.fixture
def samples_copy(tmp_path):
    import shutil

    dest = tmp_path / "samples"
    shutil.copytree(SAMPLES, dest)
    return dest
