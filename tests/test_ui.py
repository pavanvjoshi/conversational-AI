"""Opens every console page against a real database, with the offline embedder and no API key."""

from pathlib import Path

import pytest

from kb.ingest import ingest_file, ingest_path

pytest.importorskip("streamlit")
APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
PAGES = ["files_page", "try_page", "overview_page", "documents_page", "chunking_page", "search_page", "map_page", "ask_page", "quality_page"]


def open_page(settings, monkeypatch, name):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("kb.config.get_settings", lambda: settings)
    source = Path(APP).read_text().replace("page.run()", f"{name}()").replace("__file__", repr(APP))
    return AppTest.from_string(source, default_timeout=30).run()


@pytest.mark.parametrize("name", PAGES)
@pytest.mark.parametrize("filled", [True, False])
def test_page_opens(settings, monkeypatch, samples_copy, name, filled):
    if filled:
        ingest_path(samples_copy, settings=settings)
    at = open_page(settings, monkeypatch, name)
    assert not at.exception
    assert at.title


def test_quality_page_runs(settings, monkeypatch, samples_copy):
    ingest_path(samples_copy, settings=settings)
    at = open_page(settings, monkeypatch, "quality_page")
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) == 4


def test_ask_page_shows_answer_and_drops_it_when_groups_change(settings, monkeypatch, samples_copy):
    from kb.agent import Answer, Source

    ingest_path(samples_copy, settings=settings)
    secret = samples_copy / "secret.md"
    secret.write_text("# Secret\n\nFor finance.")
    ingest_file(secret, acl_groups=["finance"], settings=settings)
    settings.azure_openai_api_key = settings.azure_openai_endpoint = "test"
    source = Source("S1", "id", "Runbook", "local://runbook.md", "Rollback", "Run the rollback job.")
    monkeypatch.setattr("kb.agent.ask", lambda *a, **k: Answer(
        "Use the rollback job [S1].", [source], 2, [{"name": "search_knowledge", "input": {"query": "x"}}],
        {"input_tokens": 1200, "output_tokens": 30}))
    at = open_page(settings, monkeypatch, "ask_page")
    at.chat_input[0].set_value("How do I roll back?").run()
    assert not at.exception
    assert any("rollback job [1]" in m.value for m in at.markdown)
    at.sidebar.selectbox[0].set_value("finance").run()
    assert not any("rollback job" in m.value for m in at.markdown)


def test_starts_simple_and_shows_technical_pages_on_request(settings, monkeypatch):
    at = open_page(settings, monkeypatch, "files_page")
    assert [t.value for t in at.title] == ["Files"]
    assert not at.sidebar.toggle[0].value
    at.sidebar.toggle[0].set_value(True).run()
    assert not at.exception


def test_model_problem_is_shown_not_raised(settings, monkeypatch):
    from kb.llm import LLMError

    def fail(*a, **k):
        raise LLMError("Azure OpenAI returned 401 (no code)")

    settings.azure_openai_api_key = settings.azure_openai_endpoint = "test"
    monkeypatch.setattr("kb.agent.ask", fail)
    at = open_page(settings, monkeypatch, "ask_page")
    at.chat_input[0].set_value("Hello?").run()
    assert not at.exception and "401" in at.error[0].value


def test_try_page_shows_both_answers(settings, monkeypatch, tmp_path):
    import json

    from kb.agent import Answer

    path = tmp_path / "travel-policy.md"
    path.write_text("# Travel\n\nMeals: 5 euros.")
    ingest_file(path, source_uri="local://x/travel-policy.docx", display_name="travel-policy.md", settings=settings)
    settings.azure_openai_api_key = settings.azure_openai_endpoint = "test"
    asked = []
    monkeypatch.setattr("kb.agent.ask", lambda q, g, **k: asked.append((q, g)) or Answer("From the model.", [], 1))
    at = open_page(settings, monkeypatch, "try_page")
    first = json.loads((Path(APP).parents[1] / "eval" / "norvane.jsonl").read_text().splitlines()[0])
    at.main.button[0].click().run()
    assert not at.exception and asked == [(first["question"], ["everyone"])]
    shown = [m.value for m in at.markdown]
    assert "From the model." in shown and first["answer"] in shown
    at.main.selectbox[0].set_value("restricted").run()
    assert "From the model." not in [m.value for m in at.markdown]  # an old answer never sits under a new question
    at.main.button[0].click().run()
    assert any("private file" in m.value for m in at.markdown)
