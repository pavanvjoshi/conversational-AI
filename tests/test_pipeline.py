from pathlib import Path

import pytest

from kb.db import connection
from kb.evaluate import evaluate
from kb.ingest import ingest_path
from kb.search import get_document, hybrid_search, list_documents


def statuses(results):
    return sorted(r.status for r in results)


def test_ingest_is_incremental(settings, samples_copy):
    first = ingest_path(samples_copy, source_name="kb", settings=settings)
    assert statuses(first) == ["created"] * 5
    assert all(r.chunks > 0 for r in first)

    again = ingest_path(samples_copy, source_name="kb", settings=settings)
    assert statuses(again) == ["unchanged"] * 5

    runbook = samples_copy / "engineering" / "deploy-runbook.md"
    runbook.write_text(runbook.read_text() + "\n## Contacts\n\nAsk #payments-oncall.\n")
    changed = ingest_path(samples_copy, source_name="kb", settings=settings)
    assert statuses(changed) == ["unchanged"] * 4 + ["updated"]

    with connection(settings) as conn:
        version = conn.execute("SELECT version FROM documents WHERE source_uri LIKE '%deploy-runbook.md'").fetchone()[0]
    assert version == 2


def test_frontmatter_tags_are_kept(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", tags=["handbook"], settings=settings)
    docs = {d["title"]: d for d in list_documents(["everyone"], settings=settings)}
    assert docs["Deploy runbook: payments-service"]["tags"] == ["handbook", "runbook"]
    hits = hybrid_search("rollback", ["everyone"], tags=["runbook"], settings=settings)
    assert hits and all("deploy-runbook" in h.source_uri for h in hits)
    # re-running with the same input tags is a no-op
    again = ingest_path(samples_copy, source_name="kb", tags=["handbook"], settings=settings)
    assert statuses(again) == ["unchanged"] * 5


def test_hybrid_search_finds_exact_terms(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    hits = hybrid_search("deployctl rollback payments-service", ["everyone"], settings=settings)
    assert hits[0].source_uri.endswith("deploy-runbook.md")
    assert hits[0].heading_path.endswith("Rollback")
    assert hits[0].keyword_rank is not None and hits[0].vector_rank is not None


def test_access_control_is_enforced(settings, samples_copy):
    ingest_path(samples_copy / "company", source_name="finance", acl_groups=["finance"], settings=settings)
    ingest_path(samples_copy / "engineering", source_name="eng", settings=settings)

    assert hybrid_search("meal limit travel", ["everyone"], settings=settings) == [] or all(
        "finance" not in h.source_uri for h in hybrid_search("meal limit travel", ["everyone"], settings=settings))
    finance_hits = hybrid_search("meal limit travel", ["everyone", "finance"], settings=settings)
    assert finance_hits and finance_hits[0].source_uri.startswith("local://finance/")

    doc_id = finance_hits[0].document_id
    assert get_document(doc_id, ["everyone"], settings=settings) is None
    assert get_document(doc_id, ["finance"], settings=settings)["title"] == "Travel and expense policy"


def test_acl_change_without_reembedding(settings, samples_copy):
    ingest_path(samples_copy / "company", source_name="c", settings=settings)
    results = ingest_path(samples_copy / "company", source_name="c", acl_groups=["finance"], settings=settings)
    assert statuses(results) == ["acl_updated"]
    with connection(settings) as conn:
        groups = conn.execute("SELECT DISTINCT acl_groups FROM chunks").fetchall()
    assert groups == [(["finance"],)]


def test_prune_removes_deleted_files(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    (samples_copy / "process" / "oncall-policy.md").unlink()
    results = ingest_path(samples_copy, source_name="kb", prune=True, settings=settings)
    assert "deleted" in statuses(results)
    assert not hybrid_search("on-call rotation escalation", ["everyone"], settings=settings) or all(
        "oncall" not in h.source_uri for h in hybrid_search("on-call rotation", ["everyone"], settings=settings))


def test_reindex_with_new_dimension(settings, samples_copy):
    from kb.db import check_embedding_compatible
    from kb.reindex import reembed_all

    ingest_path(samples_copy, source_name="kb", settings=settings)
    new = settings.model_copy(update={"embedding_dim": 128, "embedding_model": "hash-v2"})
    with pytest.raises(RuntimeError):
        check_embedding_compatible(new)
    count = reembed_all(new)
    assert count > 0
    check_embedding_compatible(new)
    assert hybrid_search("rollback payments", ["everyone"], settings=new)


def test_eval_runs(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    result = evaluate(Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl", k=5, settings=settings)
    assert result["questions"] == 8
    assert result["hit_rate@5"] >= 0.75  # even the non-semantic hash embedder + keywords should get most


def test_threads_share_one_connection_pool(settings):
    from concurrent.futures import ThreadPoolExecutor

    from kb.db import close_pools, get_pool

    close_pools()
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert len({id(p) for p in pool.map(lambda _: get_pool(settings), range(8))}) == 1


def test_keyword_leg_matches_any_word_but_ranks_full_matches_first(settings, tmp_path):
    from kb.ingest import ingest_file
    from kb.search import hybrid_search

    for name, text in {"both": "The falcon budget is ninety.", "one": "The falcon flies.", "none": "Lunch is at noon."}.items():
        path = tmp_path / f"{name}.md"
        path.write_text(f"# {name}\n\n{text}")
        ingest_file(path, settings=settings)

    def ranks(query):
        return {h.title: h.keyword_rank for h in hybrid_search(query, ["everyone"], settings=settings)}

    assert ranks("What is the falcon budget?") == {"both": 1, "one": 2, "none": None}
    assert ranks('"falcon budget"') == {"both": 1, "one": None, "none": None}  # quotes: exact phrase
    assert ranks("falcon -budget") == {"both": None, "one": 1, "none": None}  # minus: exclude
    assert set(ranks("what is the").values()) == {None}  # only common words


def test_rechunk_rebuilds_from_stored_text_and_keeps_access(settings, tmp_path):
    from kb.db import connection
    from kb.ingest import ingest_file
    from kb.insights import list_chunks
    from kb.reindex import rechunk_all

    path = tmp_path / "plan.md"
    path.write_text("# Plan\n\n## A\n\nShort.\n\n## B\n\nAlso short.")
    old = settings.model_copy(update={"chunk_min_tokens": 0})
    ingest_file(path, acl_groups=["finance"], tags=["x"], settings=old)
    assert len(list_chunks(["finance"], settings=settings)) == 2
    path.unlink()  # the source file is not needed
    assert rechunk_all(settings) == (1, 1)
    assert len(list_chunks(["finance"], settings=settings)) == 1
    assert list_chunks(["everyone"], settings=settings) == []
    with connection(settings) as conn:
        assert conn.execute("SELECT metadata->'tags' FROM chunks").fetchone()[0] == ["x"]


def test_claude_client_uses_key_from_settings(monkeypatch):
    from kb.config import Settings
    from kb.llm import claude_client

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert claude_client(Settings(_env_file=None, ANTHROPIC_API_KEY="from-dotenv")).api_key == "from-dotenv"
