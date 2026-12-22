"""The answering agent.

Tier 2 (cheap path): one hybrid search runs before the model is called, and its results go
into the first message. Many questions are answered in a single model call.
Tier 3 (agent loop): if that is not enough, Claude calls tools to search again with other
terms, browse the catalog, or read a whole document, within a step budget.
Every answer cites sources as [S1], [S2] ... and the API returns the cited sources.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .chunking import place
from .config import Settings, get_settings
from .llm import claude_client
from .search import Hit, get_document, hybrid_search, list_documents

SYSTEM_PROMPT = """You are the internal knowledge assistant for this company.
Answer employees' questions using ONLY the sources you are given or retrieve with your tools.

Rules:
- Cite every factual statement with its source label, e.g. [S1] or [S2][S4]. Never cite a label you were not given.
- If the initial results are not enough, use the tools: search again with different wording, \
acronyms or likely document titles; list documents to see what exists; read a whole document when a chunk \
is cut off or you need the full procedure.
- If the sources do not contain the answer, say clearly that you could not find it, and mention the closest \
related sources if any. Do not use outside knowledge to fill gaps.
- When sources disagree, prefer the most recently updated one and point out the conflict.
- Be concise and practical. Use short lists for steps."""

TOOLS = [
    {
        "name": "search_knowledge",
        "description": "Hybrid keyword + semantic search over the knowledge base. Returns the most relevant "
                       "chunks with source labels. Use specific terms: system names, error codes, team names.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "tags": {"type": "array", "items": {"type": "string"},
                         "description": "Optional: only documents with all these tags"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_documents",
        "description": "Browse the document catalog (titles, paths, tags) without reading content. "
                       "Use to discover what exists, e.g. all runbooks or documents about a system.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title_contains": {"type": "string", "description": "Text to match in title or path"},
                "tag": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
        },
    },
    {
        "name": "read_document",
        "description": "Read the full text of one document by id (from search results or the catalog). "
                       "Long documents come in pages; pass start_char to continue.",
        "input_schema": {
            "type": "object",
            "properties": {
                "document_id": {"type": "string"},
                "start_char": {"type": "integer", "minimum": 0},
            },
            "required": ["document_id"],
        },
    },
]


@dataclass
class Source:
    label: str
    document_id: str
    title: str
    source_uri: str
    heading_path: str
    snippet: str


@dataclass
class Answer:
    text: str
    sources: list[Source]
    steps: int
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


class SourceRegistry:
    """Gives every retrieved chunk or document page a stable label for citation."""

    def __init__(self):
        self.by_key: dict[str, Source] = {}

    def add(self, key: str, **fields) -> Source:
        if key not in self.by_key:
            self.by_key[key] = Source(label=f"S{len(self.by_key) + 1}", **fields)
        return self.by_key[key]

    def format_hits(self, hits: list[Hit]) -> str:
        if not hits:
            return "No results."
        blocks = []
        for h in hits:
            src = self.add(f"chunk:{h.chunk_id}", document_id=h.document_id, title=h.title,
                           source_uri=h.source_uri, heading_path=h.heading_path, snippet=h.content[:300])
            blocks.append(
                f'<source label="{src.label}" document_id="{h.document_id}" updated="{h.updated_at[:10]}">\n'
                f"{place(h.title, h.heading_path)}\n{h.content}\n</source>"
            )
        return "\n\n".join(blocks)

    def cited(self, text: str) -> list[Source]:
        labels = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", text)))
        by_label = {s.label: s for s in self.by_key.values()}
        return [by_label[label] for label in labels if label in by_label]


def _run_tool(name: str, args: dict, user_groups: list[str], registry: SourceRegistry,
              settings: Settings) -> str:
    if name == "search_knowledge":
        hits = hybrid_search(args.get("query", ""), user_groups, tags=args.get("tags"),
                             top_k=min(int(args.get("max_results") or settings.search_top_k), 20),
                             settings=settings)
        return registry.format_hits(hits)
    if name == "list_documents":
        docs = list_documents(user_groups, title_contains=args.get("title_contains"), tag=args.get("tag"),
                              limit=min(int(args.get("limit") or 50), 100), settings=settings)
        return json.dumps(docs, indent=1) if docs else "No documents found."
    if name == "read_document":
        doc = get_document(str(args.get("document_id", "")), user_groups, settings=settings)
        if not doc:
            return "Document not found or not accessible."
        start = max(0, int(args.get("start_char") or 0))
        end = start + settings.read_document_max_chars
        page = doc["markdown"][start:end]
        src = registry.add(f"doc:{doc['id']}:{start}", document_id=doc["id"], title=doc["title"],
                           source_uri=doc["source_uri"], heading_path="", snippet=page[:300])
        more = (f"\n[Document continues. Call read_document with start_char={end} for more.]"
                if end < len(doc["markdown"]) else "")
        return (f'<source label="{src.label}" document_id="{doc["id"]}" updated="{doc["updated_at"][:10]}">\n'
                f"{doc['title']}\n{page}{more}\n</source>")
    return f"Unknown tool: {name}"


def _text_of(content) -> str:
    return "".join(getattr(b, "text", "") for b in content if getattr(b, "type", "") == "text").strip()


def ask(question: str, user_groups: list[str], *, history: list[dict] | None = None,
        settings: Settings | None = None, client=None) -> Answer:
    """Answer a question. `history` is prior turns as [{"role": "user"|"assistant", "content": str}]."""
    settings = settings or get_settings()
    if client is None:
        client = claude_client(settings)

    registry = SourceRegistry()
    initial = registry.format_hits(hybrid_search(question, user_groups, settings=settings))
    messages: list[dict] = list(history or [])
    messages.append({"role": "user", "content": (
        f"<initial_search_results>\n{initial}\n</initial_search_results>\n\nQuestion: {question}"
    )})
    system = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    tool_calls: list[dict] = []
    usage = {"input_tokens": 0, "output_tokens": 0}

    for step in range(1, settings.agent_max_steps + 1):
        last_step = step == settings.agent_max_steps
        response = client.messages.create(
            model=settings.answer_model,
            max_tokens=settings.agent_max_tokens,
            system=system,
            tools=TOOLS,
            # On the last step, force a final answer with what has been gathered.
            tool_choice={"type": "none"} if last_step else {"type": "auto"},
            messages=messages,
        )
        for key in usage:
            usage[key] += getattr(response.usage, key, 0) or 0

        if response.stop_reason != "tool_use":
            text = _text_of(response.content)
            return Answer(text, registry.cited(text), step, tool_calls, usage)

        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if getattr(block, "type", "") != "tool_use":
                continue
            tool_calls.append({"name": block.name, "input": block.input})
            try:
                output = _run_tool(block.name, dict(block.input), user_groups, registry, settings)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            except Exception as exc:
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": f"Tool error: {exc}", "is_error": True})
        messages.append({"role": "user", "content": results})

    text = "I could not finish within the step budget."
    return Answer(text, [], settings.agent_max_steps, tool_calls, usage)
