"""Project memory: what cannot be looked up again (decisions, preferences, gotchas).

Layout under ``.agent-harness/memory/`` (git-ignored unless the project opts in):

- ``INDEX.md``: one line per note (``- name — description``), loaded whole into every run, so it
  stays small and its order is stable (it is part of the cached prompt prefix);
- ``notes/<name>.md``: one fact each, read on demand with the ``memory_read`` tool;
- ``progress/<task>.md``: what a long task has done, so a resumed session continues.

Code and history are stored as pointers (file, commit, PR), never copied.
"""

from __future__ import annotations

import re
from pathlib import Path

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
MAX_NOTE = 4000
MAX_INDEX_LINES = 200


class MemoryError(ValueError):
    pass


class Memory:
    def __init__(self, root: Path, *, shared: bool = False) -> None:
        """``shared``: the project commits its memory; otherwise the folder ignores itself in git."""
        self.root = Path(root)
        self.shared = shared

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        ignore = self.root / ".gitignore"
        if not self.shared and not ignore.exists():
            ignore.write_text("# agent-harness memory stays local; set [memory] commit = true to share it\n*\n",
                              encoding="utf-8")

    @property
    def index_path(self) -> Path:
        return self.root / "INDEX.md"

    def _note(self, name: str) -> Path:
        if not NAME.fullmatch(name or ""):
            raise MemoryError("note names are lowercase letters, digits and dashes (max 64)")
        return self.root / "notes" / f"{name}.md"

    def entries(self) -> dict[str, str]:
        """name → description, in index order."""
        if not self.index_path.exists():
            return {}
        found = {}
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"- ([a-z0-9-]+) — (.*)$", line)
            if match:
                found[match.group(1)] = match.group(2)
        return found

    def _write_index(self, entries: dict[str, str]) -> None:
        self._ensure_root()
        lines = [f"- {name} — {description}" for name, description in sorted(entries.items())]
        self.index_path.write_text("# Memory index\n\n" + "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def index_text(self) -> str:
        """For the system prompt: the whole index (sorted, so it is byte-stable between runs)."""
        entries = self.entries()
        if not entries:
            return ""
        return "Project memory (read a note with memory_read):\n" + "\n".join(
            f"- {name} — {description}" for name, description in sorted(entries.items()))

    def read(self, name: str) -> str:
        path = self._note(name)
        if not path.exists():
            raise MemoryError(f"no note {name!r}; known: {', '.join(self.entries()) or 'none'}")
        return path.read_text(encoding="utf-8")

    def write(self, name: str, description: str, text: str) -> None:
        description = " ".join(str(description).split())[:150]
        if not description or not str(text).strip():
            raise MemoryError("a note needs a description and text")
        if len(text) > MAX_NOTE:
            raise MemoryError(f"a note holds one fact (max {MAX_NOTE} characters); store a pointer instead")
        entries = self.entries()
        if name not in entries and len(entries) >= MAX_INDEX_LINES:
            raise MemoryError("memory is full; merge or forget notes first")
        path = self._note(name)
        self._ensure_root()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(text).strip() + "\n", encoding="utf-8")
        entries[name] = description
        self._write_index(entries)

    def forget(self, name: str) -> bool:
        path = self._note(name)
        entries = self.entries()
        existed = path.exists() or name in entries
        path.unlink(missing_ok=True)
        entries.pop(name, None)
        self._write_index(entries)
        return existed

    def progress(self, task: str, text: str | None = None) -> str:
        """Read (text=None) or replace a task's progress file."""
        path = self.root / "progress" / f"{re.sub(r'[^A-Za-z0-9._-]+', '-', task)[:80]}.md"
        if text is None:
            return path.read_text(encoding="utf-8") if path.exists() else ""
        self._ensure_root()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text
