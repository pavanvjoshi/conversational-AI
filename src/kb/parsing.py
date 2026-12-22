"""Turn any supported file into clean markdown plus a title and frontmatter metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

MARKDOWN_EXTS = {".md", ".markdown", ".mdx"}
PLAIN_TEXT_EXTS = {".txt", ".rst", ".log"}
CODE_EXTS = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx",
    ".java": "java", ".kt": "kotlin", ".go": "go", ".rs": "rust", ".rb": "ruby", ".cs": "csharp",
    ".cpp": "cpp", ".c": "c", ".h": "c", ".sql": "sql", ".sh": "bash", ".yaml": "yaml",
    ".yml": "yaml", ".json": "json", ".toml": "toml", ".tf": "hcl", ".proto": "protobuf",
}
# Converted with MarkItDown
RICH_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".html", ".htm", ".csv", ".epub", ".msg"}

SUPPORTED_EXTS = MARKDOWN_EXTS | PLAIN_TEXT_EXTS | set(CODE_EXTS) | RICH_EXTS

MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".html": "text/html", ".htm": "text/html", ".csv": "text/csv",
}


@dataclass
class ParsedDocument:
    title: str
    markdown: str
    mime_type: str
    frontmatter: dict[str, str] = field(default_factory=dict)


class UnsupportedFileType(Exception):
    pass


_markitdown = None


def _convert_rich(path: Path) -> str:
    global _markitdown
    if _markitdown is None:
        from markitdown import MarkItDown

        _markitdown = MarkItDown()
    return _markitdown.convert(str(path)).text_content or ""


FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Simple `key: value` frontmatter. Good enough for owner/tags/team; use PyYAML if you need more."""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip("\"'")
    return meta, text[match.end():]


def guess_title(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()[:300]
        if stripped:
            break
    return fallback


def parse_file(path: Path, data: bytes | None = None, display_name: str | None = None) -> ParsedDocument:
    path = Path(path)
    name = display_name or path.name
    ext = Path(name).suffix.lower() or path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise UnsupportedFileType(f"Unsupported file type: {ext or '(none)'}")
    data = data if data is not None else path.read_bytes()
    frontmatter: dict[str, str] = {}

    if ext in MARKDOWN_EXTS:
        frontmatter, markdown = split_frontmatter(data.decode("utf-8", errors="replace"))
        mime = "text/markdown"
    elif ext in PLAIN_TEXT_EXTS:
        markdown, mime = data.decode("utf-8", errors="replace"), "text/plain"
    elif ext in CODE_EXTS:
        code = data.decode("utf-8", errors="replace")
        markdown = f"# {name}\n\n```{CODE_EXTS[ext]}\n{code}\n```\n"
        mime = "text/x-code"
    else:
        markdown = _convert_rich(path)
        mime = MIME_TYPES.get(ext, "application/octet-stream")

    markdown = markdown.replace("\r\n", "\n").strip()
    title = frontmatter.get("title") or guess_title(markdown, Path(name).stem.replace("_", " ").replace("-", " "))
    return ParsedDocument(title=title, markdown=markdown, mime_type=mime, frontmatter=frontmatter)
