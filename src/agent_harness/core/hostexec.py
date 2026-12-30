"""Policy for running a repository's test command on the host.

``[tests] command`` comes from the repository, so running it is running code the repository chose, with
the user's privileges and no sandbox. It therefore needs one of two things:

- the **user-layer opt-in** ``[projects."<project id>".tests] unsandboxed = true`` (the project id is the
  absolute path of the main checkout: user-controlled, not something a repository can name itself), honoured
  **only inside a foreground ``ah do`` run** (``foreground_run``, entered by ``pipeline.pipeline``: the one
  context that may also ask for a run approval) **with a person at the terminal** (``tty_available``).
  Orchestrate, goal resume, ``ah serve``, MCP jobs, background processes, threads and every other caller are
  ``blocked`` with the opt-in set or not. The opt-in is **bound to the command**: with a user-layer
  ``[projects."<project id>".tests] command`` the effective ``[tests] command`` must equal it; without one, the
  hash of the command is recorded in the **user config directory** (next to the user config, where a repository
  and the agents in its worktrees do not write) the first time the opt-in is used and a changed command is refused
  (the run then asks for its per-run approval, below). Or
- a **per-run approval** that a foreground ``ah do`` asks for before any model call and the user gives with
  ``ah approve <id>`` from a terminal (never from the web page). The approval is bound to the run, the base
  commit and the exact command. It is held in a ``ContextVar`` set by ``ah do`` only: threads, subprocesses,
  ``ah serve`` and the orchestrate path never inherit it, so they end ``blocked`` instead of running host code.
  An MCP job (``AGENT_HARNESS_SURFACE=mcp``) never asks: ``request_run_approval`` refuses at once.

A test command with control, invisible or format characters (an escape sequence, a zero-width or bidi character)
is never run and never asked about: what the approval would show is not what would run.

This is a stop-gap, not a sandbox: an agent that can run code as the same user can write the approval
store too. A real sandbox (S3) is the fix; see docs/DESIGN.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import signal
import sqlite3
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import user_dir
from .events import EventStore
from .shell_policy import BLANK_LOOKING, HIDDEN_CATEGORIES, command_too_long, unusual_characters
from .tools import scrub_env

ACTION = "host_tests"
DEFAULT_TIMEOUT = 1800.0
DEFAULT_POLL = 2.0
MIN_POLL = 0.5
MAX_TIMEOUT = 86400.0  # an approval nobody answers for a day is not coming; never wait forever
SURFACE_ENV = "AGENT_HARNESS_SURFACE"

POLICY_LINE = ("host tests run unsandboxed: they need your approval for each `ah do --host-tests` run "
               "(ah approve <id> from a terminal) or, in a foreground `ah do` only, the user-layer opt-in "
               '[projects."<project id>".tests] unsandboxed = true')


UNUSUAL_COMMAND = ("the test command ([tests] command) has control, invisible or format characters (an escape "
                   "sequence, a zero-width or bidi character): an approval could not show what would run, so it is "
                   "never run or asked about; write the command with plain characters")


class HostTestsRefused(RuntimeError):
    """The user denied the host-test approval, or nobody answered in time."""


@dataclass
class HostGrant:
    approval: str
    run_id: str
    root: str
    project: str
    base: str
    command: str
    used: bool = field(default=False, compare=False)
    # The thread that asked: a thread that inherited the context anyway (Python 3.14 free-threaded builds
    # can) still cannot use the grant.
    thread: int = field(default_factory=threading.get_ident, compare=False)


@dataclass(frozen=True)
class Permission:
    allowed: bool
    mode: str  # not_needed | opt_in | approved | blocked
    reason: str = ""


_GRANT: ContextVar[HostGrant | None] = ContextVar("host_tests_grant", default=None)
_FOREGROUND: ContextVar[int | None] = ContextVar("host_tests_foreground", default=None)  # the owner's thread id


@contextmanager
def foreground_run() -> Iterator[None]:
    """Mark the code in the block (this thread only) as a foreground ``ah do`` run. Only ``pipeline.pipeline``
    calls it. It is the one context in which the user-layer opt-in is honoured."""
    token = _FOREGROUND.set(threading.get_ident())
    try:
        yield
    finally:
        _FOREGROUND.reset(token)


def foreground() -> bool:
    """True inside ``foreground_run`` on the thread that entered it, with a person at the terminal (a tty on stdin
    and an openable /dev/tty), and not in a job the MCP server started (``AGENT_HARNESS_SURFACE=mcp``). Nobody is
    at the terminal of a background process, so an opt-in never stands in for the user there: an ``ah do`` an
    agent starts in the background is blocked even with the opt-in set."""
    return (_FOREGROUND.get() == threading.get_ident() and os.environ.get(SURFACE_ENV) != "mcp"
            and tty_available())


@contextmanager
def run_grant(grant: HostGrant | None) -> Iterator[None]:
    """Hold ``grant`` for the code in the block (this thread only). Only ``pipeline.pipeline`` calls it."""
    token = _GRANT.set(grant)
    try:
        yield
    finally:
        _GRANT.reset(token)


def current_grant() -> HostGrant | None:
    return _GRANT.get()


def project_id(settings: Any) -> str:
    """The resolved absolute path of the main checkout: set by the user's own machine, not by the repo."""
    return str(Path(settings.root).resolve()) if settings.root is not None else ""


def opt_in(settings: Any) -> bool:
    """True only for ``[projects."<id>".tests] unsandboxed = true`` from the user layer (see ``opt_in_honoured``)."""
    projects = settings.data.get("projects")
    project = projects.get(project_id(settings)) if isinstance(projects, dict) else None
    tests = project.get("tests") if isinstance(project, dict) else None
    return isinstance(tests, dict) and tests.get("unsandboxed") is True


OPT_IN_RECORDS = "host-tests-optin"


def opt_in_record_path(settings: Any) -> Path:
    """Where the command the opt-in was first used with is recorded: in the **user config directory** (one file per
    project, next to the user config that holds the opt-in), not in the project's state directory, which the
    repository's worktrees and the agents working in them sit beside."""
    name = hashlib.sha256(project_id(settings).encode("utf-8")).hexdigest()[:16]
    return user_dir() / OPT_IN_RECORDS / f"{name}.json"


def _expand(settings: Any, template: str) -> str:
    """A test command template with ``{root}`` filled in, as ``pipeline.tests_command`` does."""
    try:
        return template.format(root=shlex.quote(str(settings.root)))
    except (KeyError, IndexError, ValueError):
        return template


def opt_in_pin(settings: Any) -> str | None:
    """The command the user's opt-in is bound to: ``[projects."<id>".tests] command`` of the **user layer**
    (``None`` when the user set none). A repository cannot set it (``config`` keeps it apart from the merged
    ``command``, which a repository can set)."""
    projects = settings.data.get("projects")
    project = projects.get(project_id(settings)) if isinstance(projects, dict) else None
    tests = project.get("tests") if isinstance(project, dict) else None
    pinned = tests.get("user_command") if isinstance(tests, dict) else None
    return pinned if isinstance(pinned, str) and pinned.strip() else None


def opt_in_command_refusal(settings: Any, command: str, *, record: bool = True) -> str:
    """Why the opt-in does not cover ``command`` ("" when it does).

    The opt-in is for one command, not for whatever the repository's config says today:

    - with a user-layer ``[projects."<id>".tests] command``, the effective command must equal it;
    - without one, the hash of the command is recorded in the user config directory (``opt_in_record_path``) the first
      time the opt-in is used (``record=True``) and a different command is refused from then on: the run asks for
      its per-run approval instead, until the user sets the command in their config or deletes the record."""
    pinned = opt_in_pin(settings)
    if pinned is not None:
        if _expand(settings, pinned) != command:
            return ("the test command is not the one named by your user-layer "
                    '[projects."<id>".tests] command')
        return ""
    digest = hashlib.sha256(command.encode("utf-8")).hexdigest()
    path = opt_in_record_path(settings)
    try:
        recorded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, ValueError):
        return f"the record of the command the opt-in was first used with ({path}) is unreadable"
    if recorded is not None:
        if not (isinstance(recorded, dict) and recorded.get("project") == project_id(settings)
                and isinstance(recorded.get("command_sha256"), str)):
            return f"the record of the command the opt-in was first used with ({path}) is malformed"
        if recorded["command_sha256"] != digest:
            return (f"the test command changed since the opt-in was first used (record: {path}; set "
                    '[projects."<id>".tests] command in your user config, or delete the record, to use a new one)')
        return ""
    if record:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"project": project_id(settings), "command_sha256": digest}),
                                 encoding="utf-8")
            os.replace(temporary, path)
        except OSError as error:
            return f"cannot record the command the opt-in is first used with ({path}): {error}"
    return ""


def opt_in_honoured(settings: Any, command: str) -> bool:
    """The opt-in counts only in a foreground ``ah do`` run, and only for the command it is bound to
    (``opt_in_command_refusal``); anywhere else it is set and still refused. ``command`` has no default: an opt-in is
    never judged without the command it would run."""
    return opt_in(settings) and foreground() and not opt_in_command_refusal(settings, command)


def _store(settings: Any) -> EventStore:
    return EventStore(settings.state_dir / "serve.db")


def _under(path: Path, parent: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(Path(parent).resolve())
    except OSError:
        return False


def _grant_valid(settings: Any, grant: HostGrant, command: str, cwd: Path) -> str:
    """"" when the grant covers this call, else the reason it does not."""
    if grant.thread != threading.get_ident():
        return "the grant belongs to the thread that asked"
    if not _under(cwd, settings.state_dir / "wt"):
        return "the grant only covers the run's own worktrees"
    row = _store(settings).approval(grant.approval)
    if row is None or row["action"] != ACTION or row["session"] != f"run:{grant.run_id}":
        return "no matching approval"
    if row["status"] != "approved":
        return f"approval {grant.approval} is {row['status']}"
    detail = row["detail"]
    expected = {"root": grant.root, "project": grant.project, "run": grant.run_id, "command": command,
                "base": grant.base}
    if grant.command != command or grant.root != str(settings.root) or grant.project != project_id(settings) \
            or any(detail.get(key) != value for key, value in expected.items()):
        return "the approval does not cover this command"
    pinned = _pinned_base(settings, grant.run_id)
    if pinned is None:
        # Fail closed: without the run's own record there is nothing to compare the approved base with.
        return "the run's pinned base cannot be read from its run.json; the approval cannot be checked against it"
    if pinned != grant.base:
        return f"the run's base moved from {grant.base[:12]} to {pinned[:12]}; the approval was for the first"
    return ""


def _pinned_base(settings: Any, run_id: str) -> str | None:
    """The base commit the run recorded in its ``run.json`` (``None`` when the file or the value cannot be read)."""
    try:
        meta = json.loads((settings.state_dir / "runs" / run_id / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    base = meta.get("base") if isinstance(meta, dict) else None
    return str(base) if base else None


def permission(settings: Any, command: str, cwd: Path) -> Permission:
    """May ``command`` run on the host in ``cwd`` now?"""
    if not command:
        return Permission(True, "not_needed")
    if unusual_characters(command):
        return Permission(False, "blocked", UNUSUAL_COMMAND)
    if opt_in_honoured(settings, command):
        return Permission(True, "opt_in")
    grant = current_grant()
    why = "there is no approval for this run"
    if grant is not None:
        why = _grant_valid(settings, grant, command, cwd)
        if not why:
            return Permission(True, "approved")
    refused = ""
    if opt_in(settings):
        refused = (" (the user-layer opt-in is set, but only a foreground `ah do` honours it)" if not foreground()
                   else f" (the user-layer opt-in does not apply: "
                        f"{opt_in_command_refusal(settings, command, record=False)})")
    return Permission(False, "blocked", f"{POLICY_LINE}; {why}{refused}. Only a foreground `ah do` asks; "
                                        "orchestrate, goal resume, serve, MCP jobs and background work never run "
                                        "host tests until the sandbox (S3) exists")


def mark_used() -> None:
    """Record that a test command is running under the current run grant (call after ``permission``)."""
    grant = current_grant()
    if grant is not None:
        grant.used = True


def report_lines() -> list[str]:
    grant = current_grant()
    if grant is not None and grant.used:
        return [f"host tests ran unsandboxed, approved for this run (approval {grant.approval})"]
    return []


def scrubbed_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """The environment without secret-looking variables (API keys, tokens, passwords, connection strings,
    ``CODEX_HOME``) and without ``SSH_AUTH_SOCK``: a test command that can reach the user's SSH agent can sign
    with their keys, so the agent socket is never inherited. Git identity (``GIT_AUTHOR_*``, ``GIT_COMMITTER_*``)
    and ``TOKENIZERS_PARALLELISM`` are kept: test suites need them and they hold no secret."""
    return scrub_env(dict(os.environ if env is None else env))


def _escape(char: str) -> str:
    code = ord(char)
    return f"\\x{code:02x}" if code <= 0xFF else f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"


def reason_text(text: object) -> str:
    """A single line for logs, prompts and terminals, including visible tabs in worker-chosen names."""
    return printable(str(text).replace("\t", "\\t"))


def printable(text: Any, *, multiline: bool = False) -> str:
    """``text`` made safe to show in an approval prompt (terminal or web), **without deleting anything**: every
    control character (C0, DEL and C1, so the ESC that starts an ANSI/OSC/DCS/APC/PM/SOS sequence and the 8-bit
    CSI too), every format character (zero-width, bidi controls, tag characters, soft hyphen), every line and
    paragraph separator, every lone surrogate and every blank-looking letter (the Hangul fillers, the blank Braille
    pattern) is written as a visible escape (``\\x1b``, ``\\u200b``, ``\\u202e``, ``\\u3164``), except the newline and
    the tab. What is displayed therefore maps one-to-one to what runs: nothing
    can redraw the screen, reorder the text or hide part of a command. A newline becomes a visible ``\\n`` (a real
    line break with ``multiline=True``, for the harness's own multi-line summary); a tab becomes a space."""
    out = []
    for char in str(text):
        if char == "\n":
            out.append("\n" if multiline else "\\n")
        elif char == "\t":
            out.append(" ")
        elif char in BLANK_LOOKING or unicodedata.category(char) in HIDDEN_CATEGORIES:
            out.append(_escape(char))
        else:
            out.append(char)
    return "".join(out)


TITLE_LIMIT = 120
PREVIEW_LIMIT = 400
NOTE_LIMIT = 600
NOTE_SHOWN = 200          # characters of the agent's note an approval shows
MAX_BLANK_RUN = 2         # more blank lines than this in a row are collapsed in an approval


def collapse_blank_lines(text: str, keep: int = MAX_BLANK_RUN) -> str:
    """``text`` with every run of more than ``keep`` blank lines replaced by one visible ``[N blank lines]``, so a
    command padded with newlines cannot push the part that matters off the screen."""
    out: list[str] = []
    blanks: list[str] = []

    def flush() -> None:
        out.extend([f"[{len(blanks)} blank lines]"] if len(blanks) > keep else blanks)
        blanks.clear()

    for line in text.split("\n"):
        if line.strip():
            flush()
            out.append(line)
        else:
            blanks.append(line)
    flush()
    return "\n".join(out)


def _multiline(text: str) -> str:
    return collapse_blank_lines(printable(text, multiline=True))


LINE_SHOWN = 64           # characters of one displayed row. With the widest prefix any caller uses (indent "    " +
                          # "  " + a 4-digit line number + "| " = 12 columns) a row is at most 76 columns, so an
                          # 80-column terminal never wraps it itself (a space at a terminal's own wrap column would be
                          # hidden); a longer line continues on rows marked ``+``
FIRST_LINE_SHOWN = LINE_SHOWN   # characters of the first line the footer shows (its tail may take a second row)
TERMINAL_COLUMNS = 80     # no displayed row of a command, a note or a reason is wider than this
CONTINUATION = "    » "    # the prefix of every continuation row of a labelled line (``»`` is never raw content)
LEGEND = "⟨…⟩ and ⟦…⟧ are added by ah; everything else is the command exactly"
_SPACES_OR_CHAR = re.compile(r" +|[^ ]")


def _spaces_marker(count: int) -> str:
    return f"⟦{count} space{'s' if count != 1 else ''}⟧"


def command_tokens(line: str, *, trailing: bool = True) -> list[str]:
    """One line of a bash command as the tokens a person reads in an approval. A printable ASCII character is shown
    as itself, **verbatim** (a backslash, a quote or a ``[`` is the command's own, never escaped or doubled). Every
    other thing is one whole marker made of characters outside ASCII, which can never appear as themselves because
    every non-ASCII character of the command is itself a marker: a tab is ``⟨TAB⟩``, any other character (control,
    format, combining mark, variation selector, right-to-left letter, look-alike letter, blank-looking letter, even
    ``⟨`` or ``⟦``) is ``⟨U+034F⟩`` (uppercase hex, 4 to 6 digits), and a run of 3+ spaces or any spaces at the end of
    the line (``trailing``) is ``⟦N spaces⟧``. A run of one or two spaces elsewhere is plain here; ``_wrap`` turns one
    that would end a row or start a ``+`` row into a marker."""
    tokens: list[str] = []
    for match in _SPACES_OR_CHAR.finditer(line):
        text = match.group()
        if text[0] == " ":
            if len(text) >= 3 or (trailing and match.end() == len(line)):
                tokens.append(_spaces_marker(len(text)))
            else:
                tokens.extend(text)
        elif " " <= text <= "~":
            tokens.append(text)
        else:
            tokens.append("⟨TAB⟩" if text == "\t" else f"⟨U+{ord(text):04X}⟩")
    return tokens


def command_line(line: str, *, trailing: bool = True) -> str:
    """``command_tokens`` joined: one line of a bash command made safe to show."""
    return "".join(command_tokens(line, trailing=trailing))


def _wrap(tokens: list[str], width: int = LINE_SHOWN, first: int | None = None, *,
          mark_start: bool = False) -> list[str]:
    """``tokens`` as rows of up to ``width`` characters (the first row up to ``first`` when given), never splitting a
    marker (one longer than a row stays whole on a row of its own). Nothing is cut: a person approves the whole
    command (bash over ``MAX_COMMAND_CHARS`` is denied before anyone is asked, so the rows are bounded).

    A space is invisible at the end of a row (a terminal, a web ``<pre>``) and a ``+``/``»`` row reads as joined to
    the row above, so **a run of plain spaces never ends a row and never starts a continuation row**: when a run (one
    or two spaces: longer ones are already markers) has no visible character after it in its row, or none before it,
    the whole run is one ``⟦N space(s)⟧`` marker, counted like any token and never split. ``mark_start``: a run at
    the very start of the first row is a marker too (for text that follows a label)."""
    rows: list[str] = []
    row: list[str] = []
    size = 0
    limit = width if first is None else first
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token != " ":
            if row and size + len(token) > limit:
                rows.append("".join(row))
                row, size, limit = [], 0, width
            row.append(token)
            size += len(token)
            index += 1
            continue
        end = index
        while end < len(tokens) and tokens[end] == " ":
            end += 1
        run = end - index
        following = tokens[end] if end < len(tokens) else None
        starts_line = not row and not rows and not mark_start       # leading spaces of a line: read after its prefix
        if following is not None and (row or starts_line) and size + run + len(following) <= limit:
            row.extend(" " * run)
            size += run
        else:
            marker = _spaces_marker(run)
            if row and size + len(marker) > limit:
                rows.append("".join(row))
                row, size, limit = [], 0, width
            row.append(marker)
            size += len(marker)
        index = end
    rows.append("".join(row))
    return rows


def _text_tokens(text: Any) -> list[str]:
    """One logical line of free text (a policy reason, the agent's note) as the tokens of ``command_tokens``: ASCII
    verbatim, every non-ASCII character and every tab a marker, 3+ spaces and spaces at its end a marker, and what
    ``printable`` writes as an ASCII escape (``\\x1b``, ``\\u200b``, a newline as ``\\n``) stays that escape."""
    parts = str(text).split("\t")
    tokens: list[str] = []
    for position, part in enumerate(parts):
        if position:
            tokens.append("⟨TAB⟩")
        tokens.extend(command_tokens(printable(part), trailing=position == len(parts) - 1))
    return tokens


def labelled_lines(label: str, text: Any, tail: str = "", *, tokens: list[str] | None = None) -> list[str]:
    """``label`` + ``text`` (+ ``tail``, one token such as ``…(+N chars)`` added by ah) hard-wrapped into rows of at
    most ``TERMINAL_COLUMNS`` columns. The label stays on the first row; every continuation row starts with
    ``CONTINUATION``. The text goes through ``command_tokens``, so it cannot pose as a row of the command block or as
    another labelled line: a look-alike is a marker, padding is a marker, and ``»`` (the continuation prefix) can never
    appear raw in it. ``tokens``: ready-made tokens (``command_tokens`` of a command's line, so it reads exactly as in
    the command block) used instead of ``text``."""
    tokens = _text_tokens(text) if tokens is None else list(tokens)
    if tail:
        tokens.append(tail)
    budget = min(LINE_SHOWN, TERMINAL_COLUMNS - len(label))
    rows = _wrap(tokens, LINE_SHOWN, budget, mark_start=True)
    return [label + rows[0], *(CONTINUATION + row for row in rows[1:])]


def command_block(command: str, indent: str = "") -> str:
    """A command made safe to show (``command_tokens``), every line numbered from 1 (``  12| ``), so a line count
    that does not match the footer is visible. Padding is defeated: runs of 3+ spaces and trailing spaces are shown
    as ``⟦N spaces⟧``, a line over ``LINE_SHOWN`` characters continues on rows marked ``+`` in the prefix (never cut,
    never inside a marker; a space run at the end of a row or the start of a ``+`` row is a marker too, so a
    wrap never hides a space), and a run of more than ``MAX_BLANK_RUN`` empty lines becomes ``⟦N blank lines⟧`` (the
    next line's number still shows how many there were)."""
    lines = [command_tokens(line) for line in command.split("\n")]
    width = max(2, len(str(len(lines))))
    out: list[str] = []
    blanks: list[str] = []

    def flush() -> None:
        out.extend([f"{indent}⟦{len(blanks)} blank lines⟧"] if len(blanks) > MAX_BLANK_RUN else blanks)
        blanks.clear()

    for number, line in enumerate(lines, 1):
        first, *rest = _wrap(line)
        shown = f"{indent}  {number:>{width}}| {first}"
        if line:
            flush()
            out.append(shown)
            out.extend(f"{indent}  {'':>{width}}+ {row}" for row in rest)   # the same line, continued
        else:
            blanks.append(shown)
    flush()
    return "\n".join(out)


def clipped_block(command: str, reason: str, indent: str = "") -> list[str]:
    """A command over the review limit, shown short and saying so: its first 10 lines, one row each, then a line
    that it cannot be approved. Only for commands nobody may approve (the policy never asks about them)."""
    head = command_block("\n".join(command.split("\n")[:10]), indent)
    rows = [row for row in head.split("\n") if not row.lstrip().startswith("+ ")]
    return [*rows[:12], f"{indent}⟦not shown in full: {reason}; it cannot be approved⟧"]


def _preview(text: Any, limit: int = PREVIEW_LIMIT, *, full: bool = False) -> str:
    text = str(text)
    if full or len(text) <= limit:
        return _multiline(text)
    return _multiline(text[:limit]) + f"\n…(+{len(text) - limit} chars)"


def note_line(note: Any, limit: int = NOTE_SHOWN) -> str:
    """The model's own words about a call: **one logical line** (newlines shown as ``\\n``), clipped, labelled
    untrusted. It is shown like a command (``command_tokens``: look-alikes, tabs and padding are markers) and
    hard-wrapped into rows of at most ``TERMINAL_COLUMNS`` columns: the label stays on the first row and every
    continuation row starts with ``CONTINUATION``, so no row of it can pass for a row of the command block."""
    note = str(note).strip()
    return "\n".join(labelled_lines("agent's note (untrusted): ", note[:limit],
                                    f"…(+{len(note) - limit} chars)" if len(note) > limit else ""))


def tool_call_text(tool: str, arguments: dict[str, Any], *, reason: str = "", digest: str = "",
                   agent_note: str = "", full: bool = False) -> str:
    """What a tool call will do, from the call itself (never from the model's words), for an approval prompt: the
    tool, then the model's note when there is one (one logical line, clipped, labelled untrusted: before the command,
    so it cannot sit below padding), and for ``bash`` or ``exec`` the command (every line numbered, with the line
    count; padding
    made visible: blank-line runs and space runs are collapsed to counts, over-long lines wrap on ``+`` rows), for
    ``edit``/``write`` the path and a short preview of the text (the whole text with ``full``), otherwise the
    arguments, and the policy reason (``Asked because:``, wrapped like the note). Made safe to show by ``printable``
    (the note and the reason also by ``command_tokens``)."""
    lines = [f"Tool: {printable(tool)}"]
    if str(agent_note).strip():
        lines.extend(note_line(agent_note).split("\n"))
    if tool in ("bash", "exec"):
        if tool == "exec":
            lines.append("Runs in the sandbox.")
            if "timeout" in arguments:
                lines.append(f"Timeout in seconds: {printable(arguments['timeout'])}")
        command = str(arguments.get("command", ""))
        count = command.count("\n") + 1
        lines.append(f"Command ({count} line{'s' if count != 1 else ''}, {len(command)} characters):")
        lines.append(LEGEND)
        too_long = command_too_long(command)
        if too_long:  # never asked by the policy; a stored row like this is shown clipped and cannot be approved
            lines += clipped_block(command, too_long)
        else:
            lines.append(command_block(command))                    # within the limit: every character shown
    elif tool in ("edit", "write"):
        lines.append(f"Path: {printable(arguments.get('path', ''))}")
        if tool == "write":
            content = str(arguments.get("content", ""))
            lines += [f"Content ({len(content)} characters), " + ("in full:" if full else "start:"),
                      _preview(content, full=full)]
        else:
            lines += ["Replace:", _preview(arguments.get("old_string", ""), 200, full=full), "With:",
                      _preview(arguments.get("new_string", ""), 200, full=full)]
            if arguments.get("replace_all"):
                lines.append("(every occurrence)")
    else:
        dumped = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
        lines.append("Arguments: " + printable(dumped))
    if reason:
        lines += labelled_lines("Asked because: ", reason)      # a reason can embed an argument: never a fake row
    if digest:
        lines.append(f"Call: sha256 {digest[:16]}")
    return "\n".join(lines)


def approver_reason(call: Any, shown: str) -> str:
    """The policy reason ``tools.run_tool`` appends, in parentheses, to the subject it hands an interactive approver
    (``ah chat``); "" when there is none."""
    from .tools import subject

    return shown[len(subject(call)):].strip().removeprefix("(").removesuffix(")")


def tool_approval_title(call: Any) -> str:
    """``tool: subject`` for the approval list; a subject over ``TITLE_LIMIT`` characters is cut with the number of
    characters left out, so a title never looks complete when it is not."""
    from .tools import subject

    text = printable(subject(call))
    if len(text) > TITLE_LIMIT:
        text = f"{text[:TITLE_LIMIT]}…(+{len(text) - TITLE_LIMIT} chars)"
    name = "exec (sandbox)" if call.name == "exec" else call.name
    return f"{name}: {text}"


def tool_approval_detail(call: Any, root: Path | None, reason: str = "", agent_note: str = "") -> dict[str, Any]:
    """The record stored with a serve chat's tool approval: the full tool name and arguments, ``call_hash`` (what the
    approval is bound to), whether only a terminal may answer it, and a summary made from the call. The model's own
    text, if any, is kept apart as ``agent_note`` and shown only as an untrusted note."""
    from .tools import call_hash, needs_terminal

    arguments = dict(call.arguments)
    digest = call_hash(call)
    detail: dict[str, Any] = {
        "call_id": call.id, "tool": call.name, "arguments": arguments, "call_hash": digest, "reason": reason,
        "human_only": needs_terminal(call, root),
        "summary": tool_call_text(call.name, arguments, reason=reason, digest=digest)}
    if call.name in ("bash", "exec"):
        detail["command"] = str(arguments.get("command", ""))
    elif call.name in ("edit", "write"):
        detail["path"] = str(arguments.get("path", ""))
        detail["preview"] = str(arguments.get("content" if call.name == "write" else "new_string", ""))[:PREVIEW_LIMIT]
    if agent_note.strip():
        detail["agent_note"] = agent_note.strip()[:NOTE_LIMIT]
    return detail


def structured_tool_approval(approval: dict[str, Any]) -> bool:
    detail = approval.get("detail")
    return (approval.get("action") == "tool" and isinstance(detail, dict) and bool(detail.get("tool"))
            and isinstance(detail.get("arguments"), dict))


def describe_approval(approval: dict[str, Any], *, title_fallback: bool = True, full: bool = False) -> str:
    """The text a person reads before answering an approval: for a tool call, the tool, the model's note (one line,
    clipped, labelled untrusted) and the whole command (or path and text) rebuilt from the stored call; for anything
    else the stored summary. Multi-line, control characters shown as escapes, nothing deleted. ``full``: an ``edit``
    or ``write`` is shown in full, not as a preview (``ah approve`` of a protected path)."""
    detail = approval.get("detail") or {}
    if not structured_tool_approval(approval):
        return _multiline(str(detail.get("summary") or (approval.get("title", "") if title_fallback else "")))
    return tool_call_text(detail["tool"], detail["arguments"], reason=str(detail.get("reason") or ""),
                          digest=str(detail.get("call_hash") or ""), agent_note=str(detail.get("agent_note") or ""),
                          full=full)


def unreviewable(approval: dict[str, Any]) -> str:
    """Why a stored shell approval cannot be approved at all ("" when it can): a command the policy would deny for
    its size or for hidden characters is never asked about, so a row holding one was not made by the policy."""
    detail = approval.get("detail") or {}
    if not structured_tool_approval(approval) or detail.get("tool") not in ("bash", "exec"):
        return ""
    command = str((detail.get("arguments") or {}).get("command", ""))
    if unusual_characters(command):
        return "the command has control, invisible or blank-looking characters"
    return command_too_long(command)


def approval_footer(approval: dict[str, Any]) -> str:
    """The lines printed right before the confirmation prompt of ``ah approve`` (``_footer``): the tool, how many
    lines and characters the text to run has, a hash prefix, and its first line. The numbers are of the stored call,
    not of what was displayed above (which may have collapsed padding), so a person can check one against the other."""
    detail = approval.get("detail") or {}
    if structured_tool_approval(approval):
        return tool_footer(str(detail["tool"]), detail["arguments"], str(detail.get("call_hash") or ""))
    return _footer(str(approval.get("action") or ""), str(detail.get("command") or ""), None, "")


def tool_footer(tool: str, arguments: dict[str, Any], digest: str = "") -> str:
    """The ``approval_footer`` lines for a tool call given as its tool, arguments and digest (``ah chat`` prints them
    before asking, like ``ah approve``)."""
    text = arguments.get({"bash": "command", "exec": "command", "write": "content", "edit": "new_string"}.get(tool, ""))
    if text is None:
        text = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    path = str(arguments.get("path", "")) if tool in ("edit", "write") else None
    return _footer(tool, str(text), path, digest)


FOOTER_HEAD = "Check before you answer:"


def _footer(tool: str, text: str, path: str | None, digest: str) -> str:
    """The footer: several lines of at most ``TERMINAL_COLUMNS`` columns each (a terminal that wraps a row itself
    would hide a space at its wrap column). First the facts (``Check before you answer: tool T · N lines · M
    characters · hash H``, continued on an indented row where one more fact would pass the width), then a
    ``  path:`` line for an edit or write and a ``  tool:`` line only for a tool name too long for the first row, and
    last the first line of the text (``  first line:``, hard-wrapped like the agent's note, with a ``…(+N chars)``
    tail when cut). The first line of a command (bash, host tests) is made of the same tokens as the command block
    (tabs, non-ASCII and spaces at its end are markers; a space at the cut is a marker too, as the tail follows it)."""
    digest = digest or hashlib.sha256(text.encode("utf-8")).hexdigest()
    first = text.split("\n", 1)[0]
    head = first[:FIRST_LINE_SHOWN]
    tail = f"…(+{len(first) - FIRST_LINE_SHOWN} chars)" if len(first) > FIRST_LINE_SHOWN else ""
    count = text.count("\n") + 1
    fields = [f"{count} line{'s' if count != 1 else ''}", f"{len(text)} characters", f"hash {digest[:16]}"]
    named = f"tool {printable(tool)}"
    own_lines: list[str] = []
    if len(f"{FOOTER_HEAD} {named}") <= TERMINAL_COLUMNS:
        fields.insert(0, named)
    else:
        own_lines += labelled_lines("  tool: ", tool)
    rows = [f"{FOOTER_HEAD} {fields[0]}"]
    for fact in fields[1:]:
        joined = f"{rows[-1]} · {fact}"
        if len(joined) <= TERMINAL_COLUMNS:
            rows[-1] = joined
        else:
            rows.append(f"  {fact}")
    if path is not None:
        own_lines += labelled_lines("  path: ", path)
    tokens = command_tokens(head) if tool in ("bash", "exec", ACTION) else None
    return "\n".join([*rows, *own_lines, *labelled_lines("  first line: ", head, tail, tokens=tokens)])


def _number(value: Any, default: float, minimum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, number) if math.isfinite(number) else default


def approval_summary(settings: Any, run_id: str, base: str, command: str) -> str:
    count = command.count("\n") + 1
    too_long = command_too_long(command)
    shown = "\n".join(clipped_block(command, too_long, "    ")) if too_long else command_block(command, "    ")
    return "\n".join([
        "Run the repository's test command on this machine, with no sandbox:",
        f"  repository: {settings.root}",
        f"  project id: {project_id(settings)}",
        f"  run:        {run_id}",
        f"  base:       {base}",
        f"  command ({count} line{'s' if count != 1 else ''}, {len(command)} characters):",
        f"  {LEGEND}",
        shown,
        "The command comes from the repository's config and runs with your privileges, "
        "in the run's worktree, many times (baseline and every fix round).",
        "It runs code the agents wrote in that worktree (the tests import and execute it): the command line "
        "alone does not say what will run, so look at the worktree's changes before you approve.",
    ])


def request_run_approval(settings: Any, run: Any, command: str, base: str, *, explicit_host: bool = False,
                         clock: Callable[[], float] | None = None,
                         sleep: Callable[[float], None] | None = None,
                         say: Callable[[str], None] | None = None) -> HostGrant | None:
    """Ask for the per-run approval and wait for the answer; ``None`` when none is needed.

    The wait ends in a grant or in ``HostTestsRefused`` (denied, no answer within the timeout, or SIGTERM from
    ``harness_cancel`` or a kill). Whatever ends it, a still-pending approval is expired before this returns
    or raises: nobody can approve a run that is no longer waiting."""
    if not command and not explicit_host:
        return None
    if unusual_characters(command):
        raise HostTestsRefused(UNUSUAL_COMMAND)
    if os.environ.get(SURFACE_ENV) == "mcp":
        # A job the MCP server started has no person at its terminal, and any agent that can call the MCP tools
        # could otherwise sit behind the approval prompt: it never asks, it never runs the repository's tests.
        raise HostTestsRefused("MCP jobs never run host tests (nobody is at the terminal); run "
                               "`ah do --host-tests` yourself in a terminal, or leave the flag out: then the "
                               "tests run in the sandbox")
    if not command:
        return None
    if opt_in_honoured(settings, command):
        run.meta(host_tests="user_opt_in")
        return None
    if too_long := command_too_long(command):   # nobody can review it in an approval, so nobody is asked
        raise HostTestsRefused(f"the test command cannot be approved: {too_long}")
    clock, sleep, say = clock or time.monotonic, sleep or time.sleep, say or run.log  # looked up now: tests swap time
    if opt_in(settings) and foreground() and (why := opt_in_command_refusal(settings, command, record=False)):
        say(f"the user-layer opt-in does not apply: {why}; asking for approval")
    tests = settings.section("tests")
    timeout = min(_number(tests.get("approval_timeout", DEFAULT_TIMEOUT), DEFAULT_TIMEOUT, 0.0), MAX_TIMEOUT)
    poll = _number(tests.get("approval_poll", DEFAULT_POLL), DEFAULT_POLL, MIN_POLL)
    project = project_id(settings)
    detail = {"root": str(settings.root), "project": project, "run": run.id, "base": base, "command": command,
              "summary": approval_summary(settings, run.id, base, command)}
    store = _store(settings)
    session = f"run:{run.id}"
    try:
        with _sigterm_refuses():
            approval = store.request_approval(session, ACTION, f"Run host tests for run {run.id}", detail)
            run.meta(host_tests="approval_pending", host_tests_approval=approval)
            say(f"host tests need approval: ah approve {approval}")
            deadline = clock() + timeout
            while True:
                row = store.approval(approval)
                status = row["status"] if row else "denied"
                if status == "approved":
                    run.meta(host_tests="approved", host_tests_approval=approval)
                    return HostGrant(approval, run.id, str(settings.root), project, base, command)
                if status != "pending":
                    raise HostTestsRefused(f"host tests were {status} (approval {approval})")
                if clock() >= deadline:
                    store.cancel(approval)
                    if (row := store.approval(approval)) and row["status"] == "approved":  # answered at the last moment
                        continue
                    raise HostTestsRefused(f"no answer to approval {approval} within {timeout:.0f}s; expired")
                sleep(poll)
    except BaseException:  # refusal, timeout, Ctrl-C, SIGTERM: the run is not waiting any more
        store.expire(session, ACTION)
        raise


_held_sigterm: list[Any] = []  # the handler to restore once the cleanup after a SIGTERM is done


@contextmanager
def _sigterm_refuses() -> Iterator[None]:
    """While a run waits for its approval, SIGTERM (``harness_cancel``, a kill) ends the wait as a refusal, so the
    run finishes ``blocked`` and its caller's cleanup runs. Only the main thread can install a handler.

    The handler sets SIGTERM to ``SIG_IGN`` before it raises, and it stays ignored after this block ends: a second
    SIGTERM (a retry of the cancel, a supervisor that signals twice) must not interrupt the cleanup that writes the
    blocked status and the report. ``restore_sigterm`` (the run's ``finally``, once both are written) puts the
    previous handler back. A wait that ends without a signal restores it here."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous: Any = None

    def refuse(_signum: int, _frame: Any) -> None:
        try:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        except (ValueError, OSError):
            pass
        if not _held_sigterm:
            _held_sigterm.append(previous if previous is not None else signal.SIG_DFL)
        raise HostTestsRefused("cancelled (SIGTERM) while waiting for the approval")

    try:
        previous = signal.signal(signal.SIGTERM, refuse)
    except (ValueError, OSError):
        yield
        return
    try:
        yield
    finally:
        if not _held_sigterm:  # no SIGTERM arrived: back to the handler we found
            signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)


def restore_sigterm() -> None:
    """Put back the SIGTERM handler that a cancelled approval wait left ignored. ``pipeline`` calls it last in its
    ``finally``, after the blocked status and the report are written. Does nothing when nothing is held."""
    while _held_sigterm:
        handler = _held_sigterm.pop()
        try:
            signal.signal(signal.SIGTERM, handler)
        except (ValueError, OSError):
            pass


def expire_run_approvals(settings: Any, run_id: str) -> int:
    """Expire every still-pending host-test approval of ``run_id`` (the run ended, was cancelled or killed).

    Cleanup that runs in ``finally`` blocks: a store that cannot be opened or written must not replace the run's
    own outcome with an error (the approval is bound to a run that no longer exists, so it cannot be used)."""
    if not (settings.state_dir / "serve.db").exists():
        return 0
    try:
        return _store(settings).expire(f"run:{run_id}", ACTION)
    except (OSError, sqlite3.Error):
        return 0


def tty_available() -> bool:
    """A human can answer a confirmation: a terminal on stdin and an openable /dev/tty."""
    return sys.stdin.isatty() and _tty_openable()


def _tty_openable() -> bool:
    try:
        with open("/dev/tty"):
            return True
    except OSError:
        return False


def write_tty(text: str) -> bool:
    """Write ``text`` on the controlling terminal (not stdout, which a script or a redirect can swallow), so the
    person sees what they are asked to approve even when stdout goes to a file or a pipe. False when there is
    no terminal to write to."""
    try:
        with open("/dev/tty", "w", encoding="utf-8") as tty:
            tty.write(text if text.endswith("\n") else text + "\n")
            tty.flush()
        return True
    except OSError:
        return False


def read_tty_line(prompt: str) -> str:
    """One line typed on the controlling terminal (not on stdin, which a script could feed)."""
    with open("/dev/tty", "r+", encoding="utf-8") as tty:
        tty.write(prompt)
        tty.flush()
        return tty.readline().strip()
