"""Agent loop tests with a fake chat model (no API key needed)."""

import copy

from kb.agent import ask
from kb.ingest import ingest_path
from kb.llm import Reply, ToolCall


class FakeModel:
    """Plays back scripted replies and records the requests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, model, messages, **options):
        self.requests.append({"messages": copy.deepcopy(messages), **options})
        return self.replies.pop(0)


def test_answers_from_initial_results_in_one_call(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    client = FakeModel([Reply("Run deployctl rollback [S1].")])
    answer = ask("How do I roll back payments?", ["everyone"], settings=settings, client=client)

    first_message = client.requests[0]["messages"][-1]["content"]
    assert "<initial_search_results>" in first_message and 'label="S1"' in first_message
    assert answer.steps == 1
    assert [s.label for s in answer.sources] == ["S1"]
    assert answer.sources[0].source_uri.endswith("deploy-runbook.md")


def test_uses_tools_then_answers(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    client = FakeModel([
        Reply(tool_calls=[ToolCall("t1", "list_documents", {"title_contains": "ADR"})]),
        Reply(tool_calls=[ToolCall("t2", "search_knowledge", {"query": "Kafka cluster owner"})]),
        Reply("The data-platform team owns Kafka [S9] [S99]."),
    ])
    answer = ask("Who owns Kafka?", ["everyone"], settings=settings, client=client)
    assert answer.steps == 3
    assert [c["name"] for c in answer.tool_calls] == ["list_documents", "search_knowledge"]
    # tool results were sent back to the model
    tool_result = client.requests[1]["messages"][-1]
    assert tool_result["role"] == "tool" and tool_result["tool_call_id"] == "t1" and "ADR-007" in tool_result["content"]
    # unknown labels are ignored
    assert all(s.label != "S99" for s in answer.sources)


def test_step_budget_forces_final_answer(settings, samples_copy):
    ingest_path(samples_copy, source_name="kb", settings=settings)
    s = settings.model_copy(update={"agent_max_steps": 2})
    client = FakeModel([
        Reply(tool_calls=[ToolCall("t1", "search_knowledge", {"query": "x"})]),
        Reply("Best effort answer."),
    ])
    answer = ask("q", ["everyone"], settings=s, client=client)
    assert client.requests[-1]["allow_tools"] is False
    assert answer.text == "Best effort answer."
