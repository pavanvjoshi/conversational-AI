"""Structure-aware markdown chunking.

Splits on headings first (each chunk keeps its heading path, e.g. "Deploy > Rollback"),
then packs paragraphs/code blocks up to a target size. Code fences are never split mid-block
unless a single block is larger than the hard maximum.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
TABLE_RULE_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")

MIN_ROOM = 50  # tokens of content always allowed, even under a very long title


@dataclass
class Chunk:
    ord: int
    heading_path: str
    content: str
    token_count: int


def estimate_tokens(text: str) -> int:
    """Rough estimate (about 4 characters per token for English), used when the embedder has no tokenizer."""
    return max(1, (len(text) + 3) // 4)


def _sections(markdown: str) -> list[tuple[str, list[str]]]:
    """Return (heading_path, lines) per section."""
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []
    lines: list[str] = []
    in_fence = False

    def flush() -> None:
        if any(line.strip() for line in lines):
            sections.append((" > ".join(title for _, title in stack), list(lines)))
        lines.clear()

    for line in markdown.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            lines.append(line)
            continue
        match = None if in_fence else HEADING_RE.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            continue
        lines.append(line)
    flush()
    return sections


def _blocks(lines: list[str]) -> list[str]:
    """Paragraphs, list runs and fenced code blocks, split on blank lines outside fences."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current).strip("\n"))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current).strip("\n"))
    return [b for b in blocks if b.strip()]


def _cut_line(line: str, max_tokens: int, count: Callable[[str], int]) -> int:
    """How many characters of a very long line fit, ending at a sentence or word if possible."""
    size = min(len(line), max_tokens * 4)
    while size > 1 and count(line[:size]) > max_tokens:
        size = max(1, min(size - 1, size * max_tokens // count(line[:size])))
    if size < len(line):
        for mark in (". ", " "):
            end = line.rfind(mark, size // 2, size)
            if end != -1:
                return end + len(mark)
    return size


def _hard_split(text: str, max_tokens: int, count: Callable[[str], int] = estimate_tokens) -> list[str]:
    """Split an oversized block by lines, then inside a line as a last resort.
    When a table is split, every piece repeats its header so the values keep their column names."""
    pieces: list[str] = []
    current, size = "", 0
    header, header_size, previous = "", 0, ""
    in_fence = False
    for line in text.splitlines(keepends=True):
        if FENCE_RE.match(line):
            in_fence = not in_fence
        is_row = not in_fence and line.lstrip().startswith("|")
        if not is_row:
            header, header_size = "", 0
        elif TABLE_RULE_RE.match(line) and previous.lstrip().startswith("|"):
            header, header_size = previous + line, count(previous + line)
            if header_size > max_tokens // 2:  # not worth repeating: it would fill most of a piece
                header, header_size = "", 0
        previous = line

        line_size = count(line)
        while line_size > max_tokens:
            if current:
                pieces.append(current)
                current, size = "", 0
            end = _cut_line(line, max_tokens, count)
            pieces.append(line[:end])
            line = line[end:]
            line_size = count(line) if line else 0
        if current and size + line_size > max_tokens:
            pieces.append(current)
            current, size = "", 0
            if is_row and header_size + line_size <= max_tokens:
                current, size = header, header_size
        current += line
        size += line_size
    if current.strip():
        pieces.append(current)
    return [p.strip("\n") for p in pieces if p.strip()]


def _common_path(paths: list[str]) -> str:
    split = [p.split(" > ") if p else [] for p in paths]
    common = []
    for names in zip(*split):
        if len(set(names)) > 1:
            break
        common.append(names[0])
    return " > ".join(common)


def _join(parts: list[tuple[str, str]]) -> tuple[str, str]:
    """One chunk from several sections: the shared heading path, with each section's own heading kept in the text."""
    common = _common_path([path for path, _ in parts])
    blocks = []
    last = common
    for path, content in parts:
        if path != last and path != common:
            blocks.append("## " + (path[len(common) + 3:] if common else path))
        last = path
        blocks.append(content)
    return common, "\n\n".join(blocks)


def _merge_small(parts: list[tuple[str, str]], min_tokens: int, fits: Callable[[str, str], bool],
                 count: Callable[[str], int]) -> list[tuple[str, str]]:
    """Join sections that are too short to mean much alone with the section next to them."""
    groups: list[list[tuple[str, str]]] = []
    for part in parts:
        if groups and count(_join(groups[-1])[1]) < min_tokens and fits(*_join([*groups[-1], part])):
            groups[-1].append(part)
        else:
            groups.append([part])
    if len(groups) > 1 and count(_join(groups[-1])[1]) < min_tokens and fits(*_join(groups[-2] + groups[-1])):
        last = groups.pop()
        groups[-1].extend(last)
    return [_join(group) for group in groups]


def chunk_markdown(markdown: str, target_tokens: int = 400, max_tokens: int = 700, *, min_tokens: int = 0,
                   count: Callable[[str], int] = estimate_tokens,
                   room_for: Callable[[str], int] | None = None) -> list[Chunk]:
    """`count` measures text the way the embedding model does. `room_for(heading_path)` is how many tokens
    of content the model can still read once the title and heading are added. Sections shorter than
    `min_tokens` are joined with a neighbour."""

    def limit(heading_path: str) -> int:
        return max(MIN_ROOM, min(max_tokens, room_for(heading_path))) if room_for else max_tokens

    parts: list[tuple[str, str]] = []

    def emit(heading_path: str, text: str) -> None:
        text = text.strip()
        if text:
            parts.append((heading_path, text))

    for heading_path, lines in _sections(markdown):
        buffer: list[str] = []
        size = 0
        hard_max = limit(heading_path)
        target = min(target_tokens, hard_max)
        for block in _blocks(lines):
            block_tokens = count(block)
            if block_tokens > hard_max:
                if buffer:
                    emit(heading_path, "\n\n".join(buffer))
                    buffer, size = [], 0
                for piece in _hard_split(block, hard_max, count):
                    emit(heading_path, piece)
                continue
            if buffer and size + block_tokens > target:
                emit(heading_path, "\n\n".join(buffer))
                buffer, size = [], 0
            buffer.append(block)
            size += block_tokens
        if buffer:
            emit(heading_path, "\n\n".join(buffer))

    if min_tokens:
        parts = _merge_small(parts, min_tokens,
                             lambda path, text: count(text) <= min(target_tokens, limit(path)), count)
    return [Chunk(i, path, text, count(text)) for i, (path, text) in enumerate(parts)]


def place(doc_title: str, heading_path: str) -> str:
    """'Title > Section > Subsection', without repeating the title when the H1 is the title."""
    if heading_path == doc_title:
        return doc_title
    if heading_path.startswith(doc_title + " > "):
        return heading_path
    return doc_title + (f" > {heading_path}" if heading_path else "")


def embedding_text(doc_title: str, chunk_heading_path: str, content: str, context: str | None) -> str:
    """What gets embedded: title and heading path give the chunk its place, context adds meaning."""
    parts = [place(doc_title, chunk_heading_path)]
    if context:
        parts.append(context)
    parts.append(content)
    return "\n\n".join(parts)
