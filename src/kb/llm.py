"""The chat model. Callers depend on the `ChatModel` protocol, so another provider can be added here
without touching the agent or the extractors. Messages and tools use the OpenAI chat format."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .config import Settings, get_settings

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
# Reasoning models spend part of the output limit on thinking before they write anything.
REASONING_ALLOWANCE = 4000


class LLMError(Exception):
    """The model could not be used. The message is safe to show: it holds no key and no document text."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class ChatModel(Protocol):
    def chat(self, model: str, messages: list[dict], *, max_tokens: int, tools: list[dict] | None = None,
             allow_tools: bool = True) -> Reply: ...


def assistant_message(reply: Reply) -> dict:
    """The model's own turn, in the form it must be sent back."""
    message: dict = {"role": "assistant", "content": reply.text or None}
    if reply.tool_calls:
        message["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                                 for c in reply.tool_calls]
    return message


def llm_ready(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    return bool(settings.azure_openai_api_key and settings.azure_openai_endpoint)


def get_chat_model(settings: Settings | None = None) -> ChatModel:
    settings = settings or get_settings()
    if not llm_ready(settings):
        raise LLMError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY are not set")
    return AzureOpenAI(settings)


class AzureOpenAI:
    """Azure OpenAI chat completions. The model name is the Azure deployment name."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.base = settings.azure_openai_endpoint.rstrip("/")
        self.params = {"api-version": settings.azure_gpt_api_version}
        self.headers = {"api-key": settings.azure_openai_api_key}
        self.reasoning_effort = settings.reasoning_effort
        self.http = http or httpx.Client(timeout=120)

    def chat(self, model: str, messages: list[dict], *, max_tokens: int, tools: list[dict] | None = None,
             allow_tools: bool = True) -> Reply:
        body: dict = {"messages": messages, "max_completion_tokens": max_tokens}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
            body["max_completion_tokens"] += REASONING_ALLOWANCE
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto" if allow_tools else "none"
        data = self._post(f"{self.base}/openai/deployments/{model}/chat/completions", body)
        choice = data["choices"][0]
        if choice.get("finish_reason") == "content_filter":
            raise LLMError("Azure's content filter blocked this answer")
        calls = []
        for call in choice["message"].get("tool_calls") or []:
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}  # the tool then reports what is missing and the model can try again
            calls.append(ToolCall(call["id"], call["function"]["name"], arguments if isinstance(arguments, dict) else {}))
        used = data.get("usage") or {}
        return Reply((choice["message"].get("content") or "").strip(), calls,
                     used.get("prompt_tokens", 0), used.get("completion_tokens", 0))

    def _post(self, url: str, body: dict, attempts: int = 4) -> dict:
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = self.http.post(url, params=self.params, headers=self.headers, json=body)
            except httpx.TransportError as exc:
                if last:
                    raise LLMError(f"Could not reach Azure OpenAI ({type(exc).__name__})") from None
                time.sleep(2 ** attempt)
                continue
            if response.status_code == 200:
                return response.json()
            if response.status_code in RETRY_STATUS and not last:
                wait = response.headers.get("retry-after", "")
                time.sleep(min(int(wait), 30) if wait.isdigit() else 2 ** attempt)
                continue
            try:
                error = response.json().get("error") or {}
            except ValueError:
                error = {}
            if error.get("code") == "content_filter":
                raise LLMError("Azure's content filter blocked this question or one of the files it matched")
            raise LLMError(f"Azure OpenAI returned {response.status_code} ({error.get('code') or 'no code'})")
        raise AssertionError("unreachable")
