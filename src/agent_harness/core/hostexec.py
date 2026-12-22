"""Policy for running a repository's test command on the host.

``[tests] command`` comes from the repository, so running it is running code the repository chose, with
the user's privileges and no sandbox. It therefore needs one of two things:

- the **user-layer opt-in** ``[projects."<project id>".tests] unsandboxed = true`` (the project id is the
  absolute path of the main checkout: user-controlled, not something a repository can name itself), or
- a **per-run approval** that ``ah do`` asks for before any model call and the user gives with
  ``ah approve <id>`` from a terminal. The approval is bound to the run, the base commit and the exact
  command. It is held in a ``ContextVar`` set by ``ah do`` only: threads, subprocesses, ``ah serve`` jobs
  and the orchestrate path never inherit it, so they end ``blocked`` instead of running host code.

This is a stop-gap, not a sandbox: an agent that can run code as the same user can write the approval
store too. A real sandbox (S3) is the fix; see docs/DESIGN.md.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .events import EventStore
from .tools import SECRET_ENV

ACTION = "host_tests"
DEFAULT_TIMEOUT = 1800.0
DEFAULT_POLL = 2.0
MIN_POLL = 0.5

POLICY_LINE = ("host tests run unsandboxed: they need your approval for each `ah do` run "
               "(ah approve <id> from a terminal) or the user-layer opt-in "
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
    """True only for ``[projects."<id>".tests] unsandboxed = true`` from the user layer."""
    projects = settings.data.get("projects")
    project = projects.get(project_id(settings)) if isinstance(projects, dict) else None
    tests = project.get("tests") if isinstance(project, dict) else None
    return isinstance(tests, dict) and tests.get("unsandboxed") is True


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
    expected = {"root": grant.root, "project": grant.project, "run": grant.run_id, "command": command}
    if grant.command != command or grant.root != str(settings.root) or grant.project != project_id(settings) \
            or any(detail.get(key) != value for key, value in expected.items()):
        return "the approval does not cover this command"
    return ""


def permission(settings: Any, command: str, cwd: Path) -> Permission:
    """May ``command`` run on the host in ``cwd`` now?"""
    if not command:
        return Permission(True, "not_needed")
    if opt_in(settings):
        return Permission(True, "opt_in")
    grant = current_grant()
    why = "there is no approval for this run"
    if grant is not None:
        why = _grant_valid(settings, grant, command, cwd)
        if not why:
            return Permission(True, "approved")
    return Permission(False, "blocked", f"{POLICY_LINE}; {why}. Only `ah do` asks; orchestrate, serve and "
                                        "background jobs stay blocked until the sandbox (S3) exists")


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
    """The environment without secret-looking variables (API keys, tokens, passwords)."""
    return {key: value for key, value in (os.environ if env is None else env).items()
            if not SECRET_ENV.search(key)}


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
        f"  command:    {command}",
        "The command comes from the repository's config and runs with your privileges, "
        "in the run's worktree, many times (baseline and every fix round).",
    ])


def request_run_approval(settings: Any, run: Any, command: str, base: str, *,
                         clock: Callable[[], float] | None = None,
                         sleep: Callable[[float], None] | None = None,
                         say: Callable[[str], None] | None = None) -> HostGrant | None:
    """Ask for the per-run approval and wait for the answer; ``None`` when none is needed."""
    if not command:
        return None
    if opt_in(settings):
        run.meta(host_tests="user_opt_in")
        return None
    clock, sleep, say = clock or time.monotonic, sleep or time.sleep, say or run.log  # looked up now: tests swap time
    tests = settings.section("tests")
    timeout = _number(tests.get("approval_timeout", DEFAULT_TIMEOUT), DEFAULT_TIMEOUT, 0.0)
    poll = _number(tests.get("approval_poll", DEFAULT_POLL), DEFAULT_POLL, MIN_POLL)
    project = project_id(settings)
    detail = {"root": str(settings.root), "project": project, "run": run.id, "base": base, "command": command,
              "summary": approval_summary(settings, run.id, base, command)}
    store = _store(settings)
    approval = store.request_approval(f"run:{run.id}", ACTION, f"Run host tests for run {run.id}", detail)
    run.meta(host_tests="approval_pending", host_tests_approval=approval)
    say(f"host tests need approval: ah approve {approval}")
    deadline = clock() + timeout
    try:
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
    except KeyboardInterrupt:
        store.cancel(approval)
        raise


def tty_available() -> bool:
    """A human can answer a confirmation: a terminal on stdin and an openable /dev/tty."""
    return sys.stdin.isatty() and _tty_openable()


def _tty_openable() -> bool:
    try:
        with open("/dev/tty"):
            return True
    except OSError:
        return False


def read_tty_line(prompt: str) -> str:
    """One line typed on the controlling terminal (not on stdin, which a script could feed)."""
    with open("/dev/tty", "r+", encoding="utf-8") as tty:
        tty.write(prompt)
        tty.flush()
        return tty.readline().strip()
