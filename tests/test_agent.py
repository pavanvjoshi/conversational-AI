"""Agent loop tests with a fake Claude client (no API key needed)."""

from types import SimpleNamespace as NS

from kb.agent import ask
from kb.ingest import ingest_path


class FakeClient:
    """Plays back scripted responses and records the requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def response(content, stop):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=10, output_tokens=5))


def test_answers_from_initial_results_in_one_call(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    client = FakeClient([response([text("Run deployctl rollback [S1].")], "end_turn")])
    answer = ask("How do I roll back payments?", ["everyone"], settings=settings, client=client)

    first_message = client.requests[0]["messages"][0]["content"]
    assert "<initial_search_results>" in first_message and 'label="S1"' in first_message
    assert answer.steps == 1
    assert [s.label for s in answer.sources] == ["S1"]
    assert answer.sources[0].source_uri.endswith("deploy-runbook.md")


def test_uses_tools_then_answers(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    client = FakeClient([
        response([tool_use("t1", "list_documents", {"title_contains": "ADR"})], "tool_use"),
        response([tool_use("t2", "search_knowledge", {"query": "Kafka cluster owner"})], "tool_use"),
        response([text("The data-platform team owns Kafka [S9] [S99].")], "end_turn"),
    ])
    answer = ask("Who owns Kafka?", ["everyone"], settings=settings, client=client)
    assert answer.steps == 3
    assert [c["name"] for c in answer.tool_calls] == ["list_documents", "search_knowledge"]
    # tool results were sent back to the model
    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "ADR-007" in tool_result["content"]
    # unknown labels are ignored
    assert all(s.label != "S99" for s in answer.sources)


def test_step_budget_forces_final_answer(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    s = settings.model_copy(update={"agent_max_steps": 2})
    client = FakeClient([
        response([tool_use("t1", "search_knowledge", {"query": "x"})], "tool_use"),
        response([text("Best effort answer.")], "end_turn"),
    ])
    answer = ask("q", ["everyone"], settings=s, client=client)
    assert client.requests[-1]["tool_choice"] == {"type": "none"}
    assert answer.text == "Best effort answer."
