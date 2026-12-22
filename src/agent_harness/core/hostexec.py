"""Policy for running a repository's test command on the host.

``[tests] command`` comes from the repository, so running it is running code the repository chose, with
the user's privileges and no sandbox. It therefore needs one of two things:

- the **user-layer opt-in** ``[projects."<project id>".tests] unsandboxed = true`` (the project id is the
  absolute path of the main checkout: user-controlled, not something a repository can name itself), honoured
  **only inside a foreground ``ah do`` run** (``foreground_run``, entered by ``pipeline.pipeline``: the one
  context that may also ask for a run approval) **with a person at the terminal** (``tty_available``).
  Orchestrate, goal resume, ``ah serve``, MCP jobs, background processes, threads and every other caller are
  ``blocked`` with the opt-in set or not, or
- a **per-run approval** that a foreground ``ah do`` asks for before any model call and the user gives with
  ``ah approve <id>`` from a terminal (never from the web page). The approval is bound to the run, the base
  commit and the exact command. It is held in a ``ContextVar`` set by ``ah do`` only: threads, subprocesses,
  ``ah serve`` and the orchestrate path never inherit it, so they end ``blocked`` instead of running host code.
  An MCP job (``AGENT_HARNESS_SURFACE=mcp``) never asks: ``request_run_approval`` refuses at once.

This is a stop-gap, not a sandbox: an agent that can run code as the same user can write the approval
store too. A real sandbox (S3) is the fix; see docs/DESIGN.md.
"""

from __future__ import annotations

import json
import os
import re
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


def opt_in_honoured(settings: Any) -> bool:
    """The opt-in counts only in a foreground ``ah do`` run; anywhere else it is set and still refused."""
    return opt_in(settings) and foreground()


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
    if pinned is not None and pinned != grant.base:
        return f"the run's base moved from {grant.base[:12]} to {pinned[:12]}; the approval was for the first"
    return ""


def _pinned_base(settings: Any, run_id: str) -> str | None:
    """The base commit the run recorded in its ``run.json`` (``None`` while it has not recorded one)."""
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
    if opt_in_honoured(settings):
        return Permission(True, "opt_in")
    grant = current_grant()
    why = "there is no approval for this run"
    if grant is not None:
        why = _grant_valid(settings, grant, command, cwd)
        if not why:
            return Permission(True, "approved")
    refused = (" (the user-layer opt-in is set, but only a foreground `ah do` honours it)"
               if opt_in(settings) else "")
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


def _number(value: Any, default: float, minimum: float) -> float:
    try:
        return max(minimum, float(value))
    except (TypeError, ValueError):
        return default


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
    if opt_in_honoured(settings):
        run.meta(host_tests="user_opt_in")
        return None
    clock, sleep, say = clock or time.monotonic, sleep or time.sleep, say or run.log  # looked up now: tests swap time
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
