"""Contextual chunk notes.

For each chunk, the fast model writes 1-2 sentences placing it within its document.
The note is indexed for keyword search and included in the embedding text.
The whole document comes first in every request, so providers that cache repeated prefixes charge less for it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .chunking import Chunk
from .config import Settings, get_settings
from .llm import ChatModel, get_chat_model

MAX_DOC_CHARS = 150_000
MAX_NOTE_TOKENS = 200

INSTRUCTION = (
    "Here is a chunk from the document above:\n<chunk>\n{chunk}\n</chunk>\n"
    "Write one or two short sentences that situate this chunk within the overall document, "
    "naming the system, team, product or policy it is about, to improve search retrieval. "
    "Answer with only the sentences."
)


def contextualize_chunks(title: str, markdown: str, chunks: list[Chunk],
                         settings: Settings | None = None, client: ChatModel | None = None, workers: int = 4) -> list[str | None]:
    settings = settings or get_settings()
    if not chunks:
        return []
    client = client or get_chat_model(settings)
    document = f"<document title=\"{title}\">\n{markdown[:MAX_DOC_CHARS]}\n</document>\n\n"

    def one(chunk: Chunk) -> str | None:
        try:
            prompt = document + INSTRUCTION.format(chunk=chunk.content)
            return client.chat(settings.fast_model, [{"role": "user", "content": prompt}],
                               max_tokens=MAX_NOTE_TOKENS).text or None
        except Exception:  # a missing note must never block ingestion
            return None

    # The first call lets the provider cache the document; the rest run in parallel.
    first = one(chunks[0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rest = list(pool.map(one, chunks[1:]))
    return [first, *rest]
