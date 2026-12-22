"""Contextual chunk notes (Anthropic's "Contextual Retrieval" idea).

For each chunk, a small Claude model writes 1-2 sentences placing it within its document.
The note is indexed for keyword search and included in the embedding text.
The whole document is sent once per chunk with prompt caching, so repeated reads are cheap.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .chunking import Chunk
from .config import Settings, get_settings
from .llm import claude_client

MAX_DOC_CHARS = 150_000
MAX_NOTE_TOKENS = 200

INSTRUCTION = (
    "Here is a chunk from the document above:\n<chunk>\n{chunk}\n</chunk>\n"
    "Write one or two short sentences that situate this chunk within the overall document, "
    "naming the system, team, product or policy it is about, to improve search retrieval. "
    "Answer with only the sentences."
)


def contextualize_chunks(title: str, markdown: str, chunks: list[Chunk],
                         settings: Settings | None = None, client=None, workers: int = 4) -> list[str | None]:
    settings = settings or get_settings()
    if not chunks:
        return []
    if client is None:
        client = claude_client(settings)

    doc_block = {
        "type": "text",
        "text": f"<document title=\"{title}\">\n{markdown[:MAX_DOC_CHARS]}\n</document>",
        "cache_control": {"type": "ephemeral"},
    }

    def one(chunk: Chunk) -> str | None:
        try:
            response = client.messages.create(
                model=settings.fast_model,
                max_tokens=MAX_NOTE_TOKENS,
                messages=[{"role": "user", "content": [
                    doc_block, {"type": "text", "text": INSTRUCTION.format(chunk=chunk.content)},
                ]}],
            )
            text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()
            return text or None
        except Exception:  # a missing note must never block ingestion
            return None

    # The first call writes the cache; the rest can then read it in parallel.
    first = one(chunks[0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rest = list(pool.map(one, chunks[1:]))
    return [first, *rest]
