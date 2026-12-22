"""Opens every console page against a real database, with the offline embedder and no API key."""

from pathlib import Path

import pytest

from kb.ingest import ingest_path

pytest.importorskip("streamlit")
APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
PAGES = ["overview_page", "documents_page", "chunking_page", "search_page", "map_page", "ask_page", "quality_page"]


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
    assert len(at.metric) == 3


def test_ask_page_shows_answer_and_drops_it_when_groups_change(settings, monkeypatch, samples_copy):
    from kb.agent import Answer, Source

    ingest_path(samples_copy, settings=settings)
    settings.anthropic_api_key = "test"
    source = Source("S1", "id", "Runbook", "local://runbook.md", "Rollback", "Run the rollback job.")
    monkeypatch.setattr("kb.agent.ask", lambda *a, **k: Answer(
        "Use the rollback job [S1].", [source], 2, [{"name": "search_knowledge", "input": {"query": "x"}}],
        {"input_tokens": 1200, "output_tokens": 30}))
    at = open_page(settings, monkeypatch, "ask_page")
    at.chat_input[0].set_value("How do I roll back?").run()
    assert not at.exception
    assert any("rollback job [S1]" in m.value for m in at.markdown)
    at.multiselect[0].set_value(["finance"]).run()
    assert not any("rollback job [S1]" in m.value for m in at.markdown)
