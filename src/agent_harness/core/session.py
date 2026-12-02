"""Durable sessions: a conversation saved between runs, and compaction when it grows long.

The always-on service ends a run whenever it must wait (an approval, the next event). The
session's messages are saved as JSON and loaded by the next run, so a conversation can span days
without anything running in between.

Compaction keeps the prompt bounded: when the history passes a token estimate, older turns are
replaced by one summary message written by the model. Recent turns stay verbatim, and a turn's
tool calls are never split from their results.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .providers import Message, Provider, ToolCall, Usage

SUMMARY_PREFIX = "Summary of the earlier conversation (older turns were compacted):\n"
COMPACT_SYSTEM = """You compact an agent's conversation. Write a concise summary that lets the agent continue:
the user's goals and constraints, decisions made, what was done (files, commands, results), what is
pending, and open questions. Keep exact names, paths, numbers and identifiers. No preamble."""


def to_json(messages: list[Message]) -> list[dict[str, Any]]:
    return [asdict(message) for message in messages]


def from_json(data: list[dict[str, Any]]) -> list[Message]:
    messages = []
    for item in data:
        calls = [ToolCall(**call) for call in item.get("tool_calls") or []]
        messages.append(Message(**{**item, "tool_calls": calls}))
    return messages


class SessionStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, session: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,120}", session):
            raise ValueError(f"bad session id {session!r}")
        return self.root / f"{session.replace(':', '_')}.json"

    def load(self, session: str) -> tuple[list[Message], dict[str, Any]]:
        path = self._path(session)
        if not path.exists():
            return [], {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return from_json(data.get("messages") or []), data.get("state") or {}

    def save(self, session: str, messages: list[Message], state: dict[str, Any] | None = None) -> None:
        path = self._path(session)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"messages": to_json(messages), "state": state or {}}, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)

    def sessions(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json")) if self.root.exists() else []


def estimate_tokens(messages: list[Message]) -> int:
    """About four characters per token: enough to decide when to compact."""
    total = 0
    for message in messages:
        total += len(message.content) + sum(len(json.dumps(call.arguments)) for call in message.tool_calls)
    return total // 4


def split_point(messages: list[Message], keep_last: int) -> int:
    """Index where the kept tail starts: never inside a tool-call/tool-result group."""
    cut = max(0, len(messages) - keep_last)
    while 0 < cut < len(messages) and messages[cut].role == "tool":
        cut -= 1
    return cut


def compact(messages: list[Message], provider: Provider, model: str, *, limit_tokens: int, keep_last: int = 10,
            role: str | None = None, session: str | None = None) -> tuple[list[Message], Usage | None]:
    """Messages with older turns summarised when over ``limit_tokens``; unchanged otherwise."""
    if estimate_tokens(messages) <= limit_tokens:
        return messages, None
    cut = split_point(messages, keep_last)
    if cut <= 1:
        return messages, None
    old = messages[:cut]
    transcript = "\n\n".join(
        f"[{m.role}{' ' + m.tool_name if m.tool_name else ''}] " + m.content[:4000]
        + "".join(f"\n(call {c.name} {json.dumps(c.arguments)[:400]})" for c in m.tool_calls)
        for m in old)
    reply = provider.complete(model=model, system=COMPACT_SYSTEM, messages=[Message("user", transcript)],
                              tools=[], max_tokens=2000, role=role, session=session)
    tail = messages[cut:]
    summary = Message("user", SUMMARY_PREFIX + reply.text.strip())
    # The kept tail must start after a user turn: providers expect user/assistant alternation.
    if tail and tail[0].role == "user":
        tail = [Message("user", summary.content + "\n\n" + tail[0].content)] + tail[1:]
        return tail, reply.usage
    return [summary] + tail, reply.usage
