import pytest


@pytest.fixture
def client(settings, monkeypatch):
    from fastapi.testclient import TestClient

    from kb import config

    for key, value in {
        "KB_DATABASE_URL": settings.database_url,
        "KB_STORE_DIR": settings.store_dir,
        "KB_EMBEDDING_PROVIDER": "hash",
        "KB_EMBEDDING_MODEL": "hash",
        "KB_EMBEDDING_DIM": "256",
    }.items():
        monkeypatch.setenv(key, value)
    config.get_settings.cache_clear()
    from kb.api import app

    yield TestClient(app)
    config.get_settings.cache_clear()


def test_upload_search_and_acl(client, samples_copy):
    runbook = samples_copy / "engineering" / "deploy-runbook.md"
    policy = samples_copy / "company" / "travel-expense-policy.md"
    r = client.post("/documents", files=[("files", (runbook.name, runbook.read_bytes()))])
    assert r.status_code == 200 and r.json()["results"][0]["status"] == "created"
    r = client.post("/documents", files=[("files", (policy.name, policy.read_bytes()))],
                    data={"acl_groups": "finance"})
    assert r.json()["results"][0]["status"] == "created"

    hits = client.get("/search", params={"q": "meal limit"}).json()["hits"]
    assert all("travel" not in h["source_uri"] for h in hits)
    hits = client.get("/search", params={"q": "meal limit"}, headers={"X-User-Groups": "finance"}).json()["hits"]
    assert hits[0]["source_uri"] == "upload://uploads/travel-expense-policy.md"

    assert client.get("/health").json()["documents"] == 2
    doc_id = hits[0]["document_id"]
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.get(f"/documents/{doc_id}", headers={"X-User-Groups": "finance"}).status_code == 200
