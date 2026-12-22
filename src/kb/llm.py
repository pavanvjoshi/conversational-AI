"""The Claude client. One place, so a key in .env works the same for every caller."""

from __future__ import annotations

from .config import Settings, get_settings


def claude_client(settings: Settings | None = None):
    import anthropic

    settings = settings or get_settings()
    # pydantic reads .env but does not export it, so the SDK would not find the key by itself.
    return anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
