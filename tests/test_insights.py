from kb.config import Settings
from kb.embeddings import get_embedder
from kb.ingest import ingest_file, ingest_path
from kb.insights import chunk_issues, embedding_map, keyword_report, known_groups, list_chunks, overview


def test_every_view_respects_groups(settings, tmp_path, samples_copy):
    ingest_path(samples_copy, settings=settings)
    secret = tmp_path / "salary.md"
    secret.write_text("# Salary bands\n\nZebracorn compensation figures for directors.")
    doc_id = ingest_file(secret, acl_groups=["finance"], settings=settings).document_id

    public, finance = ["everyone"], ["everyone", "finance"]
    assert overview(finance, settings)["documents"] == overview(public, settings)["documents"] + 1
    assert overview(finance, settings)["chunks"] == overview(public, settings)["chunks"] + 1
    assert list_chunks(public, doc_id, settings=settings) == []
    assert len(list_chunks(finance, doc_id, settings=settings)) == 1
    assert doc_id not in {c["document_id"] for c in list_chunks(public, settings=settings)}
    assert keyword_report("zebracorn", public, settings).words[0][1] == 0
    assert keyword_report("zebracorn", public, settings).matches == 0
    assert keyword_report("zebracorn", finance, settings).matches == 1
    assert doc_id not in {p["document_id"] for p in embedding_map(public, settings=settings)["points"]}
    assert doc_id in {p["document_id"] for p in embedding_map(finance, settings=settings)["points"]}
    assert known_groups(settings) == ["everyone", "finance"]


def test_keyword_report(settings, samples_copy):
    ingest_path(samples_copy, settings=settings)
    report = keyword_report("Why did we choose Kafka over RabbitMQ?", ["everyone"], settings)
    assert report.all_words == 0 and report.matches > 0
    assert dict(report.words)["kafka"] > 0
    assert keyword_report("it's a 'quoted' \\ query", ["everyone"], settings).matches == 0
    assert keyword_report("the", ["everyone"], settings).words == []


def test_embedding_map_places_query(settings, samples_copy):
    ingest_path(samples_copy, settings=settings)
    result = embedding_map(["everyone"], get_embedder(settings).embed_query("kafka"), settings=settings)
    assert result["query"] is not None and 0 < result["explained"] <= 1
    assert all(p["similarity"] is not None for p in result["points"])


def test_chunk_issues():
    s = Settings(_env_file=None)
    assert chunk_issues("| North | 1 |\n| South | 2 |\n" * 20, "Sales", 200, s) == ["Table without header"]
    assert chunk_issues("| Region | N |\n| --- | --- |\n| South | 2 |", "Sales", 200, s) == []
    assert chunk_issues("Hi", "", 1, s) == ["Very short", "No heading"]
    assert chunk_issues("word " * 100, "A", 100, s) == []
