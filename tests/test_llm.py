"""Azure OpenAI client against a fake server (no key or network needed)."""

import json

import httpx
import pytest

from kb.agent import ask
from kb.config import Settings
from kb.ingest import ingest_path
from kb.llm import AzureOpenAI, LLMError, get_chat_model, llm_ready


def azure(responses, seen, **extra):
    def handle(request):
        seen.append((request, json.loads(request.content)))
        return responses.pop(0)

    s = Settings(_env_file=None, AZURE_OPENAI_API_KEY="k-secret",
                 AZURE_OPENAI_ENDPOINT="https://x.example/", **extra)
    return AzureOpenAI(s, http=httpx.Client(transport=httpx.MockTransport(handle)))


def reply(content=None, calls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in calls]
    return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": finish}],
                                     "usage": {"prompt_tokens": 7, "completion_tokens": 3}})


def test_agent_loop_runs_on_azure(settings, samples_copy):
    ingest_path(samples_copy, settings=settings)
    seen = []
    client = azure([reply(calls=[("c1", "search_knowledge", '{"query": "kafka"}'), ("c2", "list_documents", "not json")],
                          finish="tool_calls"), reply("Kafka it is [S1].")], seen)
    settings.answer_model = "my-deployment"
    answer = ask("Which event bus?", ["everyone"], settings=settings, client=client)
    assert answer.text == "Kafka it is [S1]." and answer.sources and answer.steps == 2
    assert answer.usage == {"input_tokens": 14, "output_tokens": 6}
    request, first = seen[0]
    assert request.url.path == "/openai/deployments/my-deployment/chat/completions"
    assert request.headers["api-key"] == "k-secret"
    assert first["messages"][0]["role"] == "system" and first["tools"][0]["function"]["name"] == "search_knowledge"
    second = seen[1][1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "tool"]
    assert [c["id"] for c in second[2]["tool_calls"]] == [m["tool_call_id"] for m in second[3:]] == ["c1", "c2"]


def test_errors_are_clear_and_hold_no_secrets(monkeypatch):
    monkeypatch.setattr("kb.llm.time.sleep", lambda s: None)
    question = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "private text"}]}
    seen = []
    assert azure([httpx.Response(429), reply("ok")], seen).chat(**question).text == "ok"
    assert len(seen) == 2
    for response, expected in ((httpx.Response(401, json={"error": {"code": "401", "message": "bad k-secret"}}), "401"),
                               (httpx.Response(400, json={"error": {"code": "content_filter"}}), "content filter")):
        with pytest.raises(LLMError) as caught:
            azure([response], []).chat(**question)
        assert expected in str(caught.value)
        assert "k-secret" not in str(caught.value) and "private" not in str(caught.value)


def test_missing_settings_are_reported():
    s = Settings(_env_file=None, AZURE_OPENAI_API_KEY=None, AZURE_OPENAI_ENDPOINT=None)
    assert not llm_ready(s)
    with pytest.raises(LLMError):
        get_chat_model(s)


def test_context_notes_use_the_fast_model():
    from kb.chunking import Chunk
    from kb.contextualize import contextualize_chunks

    seen = []
    s = Settings(_env_file=None, fast_model="fast")
    notes = contextualize_chunks("Plan", "All text", [Chunk(0, "", "Part", 1)], s, client=azure([reply("About X.")], seen))
    assert notes == ["About X."] and "/fast/" in seen[0][0].url.path


def test_azure_embeddings_request(monkeypatch):
    from kb.embeddings import get_embedder

    seen = []

    def post(url, headers, payload):
        seen.append((url, headers, payload))
        return {"data": [{"index": i, "embedding": [3.0, 4.0]} for i in reversed(range(len(payload["input"])))]}

    monkeypatch.setattr("kb.embeddings._post_with_retry", post)
    s = Settings(_env_file=None, embedding_provider="azure", embedding_model="embed-dep", embedding_dim=2,
                 AZURE_OPENAI_API_KEY="k", AZURE_OPENAI_ENDPOINT="https://x.example/")
    vectors = get_embedder(s).embed_documents(["a", "b"])
    assert len(vectors) == 2 and abs(float(vectors[0][0]) - 0.6) < 1e-6
    url, headers, payload = seen[0]
    assert url == "https://x.example/openai/deployments/embed-dep/embeddings?api-version=2024-02-01"
    assert headers == {"api-key": "k"} and payload["dimensions"] == 2
