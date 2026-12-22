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
  hash of the command is recorded in the state directory (``host-tests-optin.json``) the first time the opt-in is
  used and a changed command is refused (the run then asks for its per-run approval, below). Or
- a **per-run approval** that a foreground ``ah do`` asks for before any model call and the user gives with
  ``ah approve <id>`` from a terminal (never from the web page). The approval is bound to the run, the base
  commit and the exact command. It is held in a ``ContextVar`` set by ``ah do`` only: threads, subprocesses,
  ``ah serve`` and the orchestrate path never inherit it, so they end ``blocked`` instead of running host code.
  An MCP job (``AGENT_HARNESS_SURFACE=mcp``) never asks: ``request_run_approval`` refuses at once.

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

from .events import EventStore
from .tools import scrub_env

ACTION = "host_tests"
DEFAULT_TIMEOUT = 1800.0
DEFAULT_POLL = 2.0
MIN_POLL = 0.5
MAX_TIMEOUT = 86400.0  # an approval nobody answers for a day is not coming; never wait forever
SURFACE_ENV = "AGENT_HARNESS_SURFACE"

POLICY_LINE = ("host tests run unsandboxed: they need your approval for each `ah do` run "
               "(ah approve <id> from a terminal) or, in a foreground `ah do` only, the user-layer opt-in "
               '[projects."<project id>".tests] unsandboxed = true')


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


OPT_IN_RECORD = "host-tests-optin.json"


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
    - without one, the hash of the command is recorded in the state directory the first time the opt-in is used
      (``record=True``) and a different command is refused from then on: the run asks for its per-run approval
      instead, until the user sets the command in their config or deletes the record."""
    pinned = opt_in_pin(settings)
    if pinned is not None:
        if _expand(settings, pinned) != command:
            return ("the test command is not the one named by your user-layer "
                    '[projects."<id>".tests] command')
        return ""
    digest = hashlib.sha256(command.encode("utf-8")).hexdigest()
    path = settings.state_dir / OPT_IN_RECORD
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


def opt_in_honoured(settings: Any, command: str = "") -> bool:
    """The opt-in counts only in a foreground ``ah do`` run, and only for the command it is bound to
    (``opt_in_command_refusal``); anywhere else it is set and still refused."""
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


_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x9b[0-?]*[ -/]*[@-~]"          # CSI
                   r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?"                      # OSC (title, hyperlinks, ...)
                   r"|\x1b[P^_X][^\x1b]*(?:\x1b\\)?"                           # DCS, PM, APC, SOS
                   r"|\x1b[ -/]*[0-~]")                                        # any other two-byte escape
_BIDI = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
# Invisible characters that would hide or reshape part of a command: line/paragraph separators (U+2028/2029) and
# zero-width / format characters (U+200B-U+200D, U+2060, U+FEFF). The Unicode categories Zl, Zp and Cf cover these
# (and bidi controls, tag characters, soft hyphens) without listing them one by one.
_INVISIBLE = frozenset("\u2028\u2029\u200b\u200c\u200d\u2060\ufeff")
_INVISIBLE_CATEGORIES = frozenset(("Cc", "Cf", "Zl", "Zp"))


def printable(text: Any, *, multiline: bool = False) -> str:
    """``text`` made safe to show in an approval prompt (terminal or web): ANSI escape sequences, control
    characters, bidi overrides, zero-width and other format characters and Unicode line/paragraph separators
    are removed so a command cannot redraw the screen, hide part of itself or look like a different command.
    Newlines become a visible ``\\n`` (kept as real line breaks with ``multiline=True``, for the harness's own
    multi-line summary); tabs become a space."""
    text = _ANSI.sub("", str(text))
    out = []
    for char in text:
        if char == "\n":
            out.append("\n" if multiline else "\\n")
        elif char == "\t":
            out.append(" ")
        elif char in _BIDI or char in _INVISIBLE or unicodedata.category(char) in _INVISIBLE_CATEGORIES:
            continue
        else:
            out.append(char)
    return "".join(out)


TITLE_LIMIT = 120
PREVIEW_LIMIT = 400
NOTE_LIMIT = 600


def _preview(text: Any, limit: int = PREVIEW_LIMIT) -> str:
    text = str(text)
    shown = printable(text[:limit], multiline=True)
    return shown + (f"\n…(+{len(text) - limit} chars)" if len(text) > limit else "")


def tool_call_text(tool: str, arguments: dict[str, Any], *, reason: str = "", digest: str = "") -> str:
    """What a tool call will do, from the call itself (never from the model's words), for an approval prompt: the
    tool, and for ``bash`` the whole command (every line, with its line count), for ``edit``/``write`` the path and
    a short preview of the text, otherwise the arguments. Made safe to show by ``printable``."""
    lines = [f"Tool: {printable(tool)}"]
    if tool == "bash":
        command = str(arguments.get("command", ""))
        count = command.count("\n") + 1
        lines += [f"Command ({count} line{'s' if count != 1 else ''}, {len(command)} characters):",
                  printable(command, multiline=True)]
    elif tool in ("edit", "write"):
        lines.append(f"Path: {printable(arguments.get('path', ''))}")
        if tool == "write":
            content = str(arguments.get("content", ""))
            lines += [f"Content ({len(content)} characters), start:", _preview(content)]
        else:
            lines += ["Replace:", _preview(arguments.get("old_string", ""), 200), "With:",
                      _preview(arguments.get("new_string", ""), 200)]
            if arguments.get("replace_all"):
                lines.append("(every occurrence)")
    else:
        dumped = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
        lines.append("Arguments: " + printable(dumped))
    if reason:
        lines.append(f"Asked because: {printable(reason)}")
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
    return f"{call.name}: {text}"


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
    if call.name == "bash":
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


def describe_approval(approval: dict[str, Any], *, title_fallback: bool = True) -> str:
    """The text a person reads before answering an approval: for a tool call, the tool and the whole command (or
    path and text) rebuilt from the stored call, then the model's note labelled untrusted; for anything else the
    stored summary. Multi-line, nothing cut, control characters and escapes removed."""
    detail = approval.get("detail") or {}
    if not structured_tool_approval(approval):
        return printable(detail.get("summary") or (approval.get("title", "") if title_fallback else ""),
                         multiline=True)
    text = tool_call_text(detail["tool"], detail["arguments"], reason=str(detail.get("reason") or ""),
                          digest=str(detail.get("call_hash") or ""))
    if detail.get("agent_note"):
        text += "\nagent's note (untrusted): " + printable(detail["agent_note"], multiline=True)
    return text


def _number(value: Any, default: float, minimum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, number) if math.isfinite(number) else default


def approval_summary(settings: Any, run_id: str, base: str, command: str) -> str:
    return "\n".join([
        "Run the repository's test command on this machine, with no sandbox:",
        f"  repository: {settings.root}",
        f"  project id: {project_id(settings)}",
        f"  run:        {run_id}",
        f"  base:       {base}",
        f"  command:    {printable(command)}",
        "The command comes from the repository's config and runs with your privileges, "
        "in the run's worktree, many times (baseline and every fix round).",
        "It runs code the agents wrote in that worktree (the tests import and execute it): the command line "
        "alone does not say what will run, so look at the worktree's changes before you approve.",
    ])


def request_run_approval(settings: Any, run: Any, command: str, base: str, *,
                         clock: Callable[[], float] | None = None,
                         sleep: Callable[[float], None] | None = None,
                         say: Callable[[str], None] | None = None) -> HostGrant | None:
    """Ask for the per-run approval and wait for the answer; ``None`` when none is needed.

    The wait ends in a grant or in ``HostTestsRefused`` (denied, no answer within the timeout, or SIGTERM from
    ``harness_cancel`` or a kill). Whatever ends it, a still-pending approval is expired before this returns
    or raises: nobody can approve a run that is no longer waiting."""
    if not command:
        return None
    if os.environ.get(SURFACE_ENV) == "mcp":
        # A job the MCP server started has no person at its terminal, and any agent that can call the MCP tools
        # could otherwise sit behind the approval prompt: it never asks, it never runs the repository's tests.
        raise HostTestsRefused("MCP jobs never run host tests (nobody is at the terminal); run `ah do` yourself "
                               "in a terminal, or wait for the sandbox (S3)")
    if opt_in_honoured(settings, command):
        run.meta(host_tests="user_opt_in")
        return None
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
