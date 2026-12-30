"""Bound and label worker text before including it in a prompt."""

import re

_TAG = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_INSTRUCTION = re.compile(
    r"^\s*(?:[-*>#]+\s*)?(?:(?:system|developer|assistant|user|instructions?)\s*:"
    r"|(?:ignore|disregard|override|forget|follow|run|execute)\b|you\s+(?:must|should|are\s+now)\b|do\s+not\b)",
    re.IGNORECASE,
)
_ESCAPES = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}
_OMISSION = "…"


def wrap_untrusted(text: str, tag: str, cap: int) -> str:
    """Put escaped text inside one tag, capping the escaped payload in characters."""
    if not isinstance(tag, str) or not _TAG.fullmatch(tag):
        raise ValueError("tag must be a simple tag name")
    if type(cap) is not int or cap <= 0:
        raise ValueError("cap must be a positive character count")

    parts = []
    length = 0
    for line in text.splitlines(keepends=True):
        if _INSTRUCTION.match(line):
            line = "[instruction-like] " + line
        for character in line:
            escaped = _ESCAPES.get(character, character)
            if length + len(escaped) > cap:
                while length + len(_OMISSION) > cap:
                    length -= len(parts.pop())
                return f"<{tag}>{''.join(parts)}{_OMISSION}</{tag}>"
            parts.append(escaped)
            length += len(escaped)
    return f"<{tag}>{''.join(parts)}</{tag}>"


def wrap_whole(text: str, tag: str) -> str:
    """``wrap_untrusted`` that never cuts: for a text of known length, and where a reader must not approve what it was
    not shown. An escape makes at most 5 characters of one, and a mark adds 19 to a line."""
    return wrap_untrusted(text, tag, 24 * len(text) + 1)
