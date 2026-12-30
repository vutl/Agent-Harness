"""Bounded redaction of test output and test diagnostics."""

import os
import re
from collections.abc import Iterator
from heapq import merge

from .core.tools import secret_env_name

MARKER = "[REDACTED]"
LIMIT = 64 * 1024 * 1024  # characters; a sandboxed run captures far less, the output of a host run has no cap

# Word characters may stand directly before a secret: an escape as repr and JSON print it, or a terminal colour.
_START = r"(?:(?<![\w-])|\\[abfnrtv]|\x1b\[[0-9;]{0,20}m)"

_TOKEN = re.compile(
    _START + r"(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|sk-[A-Za-z0-9_-]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16}(?![\w-])|(?:xox[aboprs]|xapp)-[A-Za-z0-9-]{10,}"
    r"|AIza[A-Za-z0-9_-]{35}(?![\w-])|eyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)"
)
_PARTIAL_TOKEN = re.compile(
    _START + r"(gh[pousr]_[A-Za-z0-9]*|github_pat_[A-Za-z0-9_]*"
    r"|sk-[A-Za-z0-9_-]*|(?:AKIA|ASIA)[A-Z0-9]*|(?:xox[aboprs]|xapp)-[A-Za-z0-9-]*"
    r"|AIza[A-Za-z0-9_-]*|eyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]*)?)\Z"
)
_KEY_KIND = r"(?:(?:[A-Z0-9]+ ){0,4}PRIVATE KEY|PGP PRIVATE KEY BLOCK)"
_KEY_END = re.compile(rf"\A(?:(?!-----BEGIN ).)*?-----END {_KEY_KIND}-----", re.S)
_KEY_FOOT = re.compile(rf"-----END {_KEY_KIND}-----")
_KEY = re.compile(rf"-----BEGIN {_KEY_KIND}-----.*?(?:-----END {_KEY_KIND}-----|\Z)", re.S)
# Up to the last @ before the host ends: a password may itself hold an @.
_USERINFO = _START + r"[A-Za-z][A-Za-z0-9+.-]{0,30}://[^:/@\s]*:([^/\s\"'<>]+)"
_PASSWORD = re.compile(_USERINFO + r"(?=@)")
_PARTIAL_PASSWORD = re.compile(_USERINFO + r"\Z")


def _literal_spans(text: str, value: str) -> Iterator[tuple[int, int]]:
    end = 0
    while (start := text.find(value, end)) != -1:
        end = start + len(value)
        yield start, end


# With the lines of base64 after it: they can belong to a key whose header is lost and whose footer never came.
_FIRST_WORD = re.compile(
    r"\A\S*(?:(?:\r?\n[A-Za-z0-9+/=]{48,}(?=\r?\n|\Z))+(?:\r?\n[A-Za-z0-9+/=]+(?=\r?\n|\Z))?)?")


def clip(text: str, limit: int, *, tail: bool = False) -> str:
    """The start of ``text``, or its end, without the word that the cut splits: nobody can recognise half a secret or
    half a path afterwards."""
    if len(text) <= limit:
        return text
    return re.sub(r"\A\S+", "", text[-limit:]) if tail else re.sub(r"\S+\Z", "", text[:limit])


def _prefix_at_end(text: str, value: str) -> int:
    """Length of a prefix of value cut off at the end of text."""
    # Use the prefix table to avoid rescanning repeated text on a mismatch.
    prefix = [0] * len(value)
    matched = 0
    for index in range(1, len(value)):
        while matched and value[index] != value[matched]:
            matched = prefix[matched - 1]
        if value[index] == value[matched]:
            matched += 1
        prefix[index] = matched
    matched = 0
    for char in text[1 - len(value):]:
        while matched and char != value[matched]:
            matched = prefix[matched - 1]
        if char == value[matched]:
            matched += 1
    return matched


class Redactor:
    def __init__(self) -> None:
        values = (os.environ.get(name, "") for name in os.environ if secret_env_name(name))
        self._values = {value for value in values if len(value) >= 8}

    def cut(self, head: str, tail: str) -> tuple[str, str]:
        """Both parts of an output that lacks its middle."""
        opened = False
        for match in _KEY.finditer(head):
            opened = not _KEY_FOOT.search(match.group())
        safe = self.text(head, truncated=True)
        if opened and tail and not _KEY_END.match(tail):  # nothing tells where the key ends
            return safe, MARKER
        return safe, self.text(tail, truncated=True, continued=True)

    def text(self, text: str, *, truncated: bool = False, continued: bool = False) -> str:
        """``truncated``: something is missing after the text. ``continued``: something is missing before it."""
        clipped = len(text) > LIMIT
        text = text[:LIMIT]
        spans = [
            (match.span(1) for match in _TOKEN.finditer(text)),
            (match.span() for match in _KEY.finditer(text)),
            (match.span(1) for match in _PASSWORD.finditer(text)),
        ]
        spans.extend(_literal_spans(text, value) for value in self._values)
        if continued:  # the text can start inside a secret, and nothing tells a token's end from another word
            start = max((_prefix_at_end(text[:len(value) - 1][::-1], value[::-1]) for value in self._values), default=0)
            for pattern in (_FIRST_WORD, _KEY_END):
                start = max(start, match.end() if (match := pattern.match(text)) else 0)
            if start:
                spans.append(iter([(0, start)]))
        if truncated or clipped:
            cut = max((_prefix_at_end(text, value) for value in self._values), default=0)
            if cut:
                spans.append(iter([(len(text) - cut, len(text))]))
            spans.extend((
                (match.span(1) for match in _PARTIAL_TOKEN.finditer(text)),
                (match.span(1) for match in _PARTIAL_PASSWORD.finditer(text)),
            ))
        parts = []
        end = 0
        for left, right in merge(*spans):
            if left >= end:
                parts.extend((text[end:left], MARKER))
            end = max(right, end)
        parts.append(text[end:])
        if clipped:
            parts.append("\n[redaction input limit reached]\n")
        return "".join(parts)
