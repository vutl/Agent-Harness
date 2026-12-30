"""``ah serve``: the always-on service for one repository.

The service sleeps until something happens, then runs the agent for that event only.

Sources write events to the inbox:
- GitHub, by polling with ``gh`` (no public endpoint, no model call): a PR of yours whose checks
  failed becomes a ``ci_failed`` event, once per head commit;
- ``ah send`` (or the MCP server): a ``message`` for a chat session;
- timers (``ah timer``): any event at a time or on a schedule;
- ``ah approve`` / ``ah deny``: the answer to a question the service asked.

Handlers:
- ``ci_failed``: check out the PR head in a worktree, let the fixer role fix it, run the tests,
  commit safely, then ask **one** approval to push. Nothing is pushed without it.
- ``message``: the harness agent with project memory. A tool call that needs approval ends the run;
  the session resumes when the answer arrives.
- ``approval``: push the CI fix, or resume the waiting chat session.

Goals (``ah orchestrate``) need no event: the service goes on, in a background job, with every goal that can, one
that was approved, whose quota is back, or whose process died. The goals themselves say so.

What the user should see goes to the outbox (``ah notifications``), and on macOS also to the
notification centre. Progress is not reported, only outcomes and questions.

An idle service calls no model: polling uses ``gh`` and timers are a table.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from . import gitops, ship
from .config import Settings
from .core import hostexec
from .core.agent import CODING_SYSTEM, Agent, Budget, record_result
from .core.events import Event, EventStore
from .core.memory import Memory
from .core.providers import Message
from .core.session import SessionStore, compact
from .core.tools import Context, regular_file, tool_set
from .core.worker import Worker
from .engines import WorkerBlocked
from .pipeline import Run
from .workershell import WorkerShell

FAILED = {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ERROR", "ACTION_REQUIRED"}
PENDING = {"QUEUED", "IN_PROGRESS", "PENDING", "WAITING", "REQUESTED", "EXPECTED"}

ASSISTANT_SYSTEM = CODING_SYSTEM + """
You run inside an always-on service: the user is not watching. Work from the message, finish with a
short answer they can read later. When an action needs their approval the run pauses and resumes
with their answer; do not ask for permission in prose. Save durable facts (decisions, preferences,
gotchas) with memory_write; read notes listed in the memory index with memory_read.
{memory}"""


KEPT_IDS = 200   # approval and call ids a session's saved state remembers (the newest)

INTERRUPTED = ("interrupted: this call started, but the harness stopped before its result "
               "was recorded. It was NOT run again. Check the current state (read the file, list the directory) "
               "before deciding whether to try something else.")


class ConfigChanged(gitops.GitTamperError):
    pass


def check_chat_worktree(worktree: Path, state: dict[str, Any]) -> None:
    gitops.check_quarantine(worktree)
    if "exec_config" in state:
        if changed := gitops.agent_config_changes(worktree, state["exec_config"]):
            paths = ", ".join(hostexec.reason_text(path) for path in changed[:10])
            raise ConfigChanged(f"Restore the agent or shell configuration changed by exec: {paths}")
        state.pop("exec_config")


def id_list(value: Any) -> list[str]:
    """The strings of a saved list of ids (anything else is dropped)."""
    return [item for item in value or [] if isinstance(item, str)]


def approved_pairs(value: Any) -> set[tuple[str, str]]:
    """The (call id, call hash) pairs saved in a session's state. Anything else (an old plain call id) is dropped:
    an approval that is not bound to a call's arguments approves nothing."""
    return {(item[0], item[1]) for item in value or []
            if isinstance(item, list | tuple) and len(item) == 2 and all(isinstance(part, str) for part in item)}


def store_for(settings: Settings) -> EventStore:
    return EventStore(settings.state_dir / "serve.db")


def memory_for(settings: Settings) -> Memory:
    return Memory((settings.root or Path.cwd()) / ".agent-harness" / "memory",
                  shared=bool(settings.section("memory").get("commit", False)))


def sessions_for(settings: Settings) -> SessionStore:
    return SessionStore(settings.state_dir / "sessions")


def notify_desktop(title: str, body: str) -> None:
    """macOS notification centre; silently nothing elsewhere, and when it does not work."""
    if platform.system() != "Darwin":
        return
    # The texts are arguments of the script, not a part of it: AppleScript has no escapes for most characters.
    script = ("on run argv", "display notification (item 2 of argv) with title (item 1 of argv)", "end run")
    command = ["osascript", *(part for line in script for part in ("-e", line)),
               "ah: " + hostexec.printable(title[:80]), hostexec.printable(body[:200], multiline=True)]
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(command, capture_output=True, timeout=10, check=False)


def deliver(store: EventStore, config: dict[str, Any], desktop: Callable[[str, str], None] | None) -> None:
    """Push new outbox entries to the desktop (approvals and outcomes only)."""
    for note in store.take_undelivered():
        if desktop and config.get("notify", "desktop") == "desktop":
            desktop(note["title"], note["body"])


class Service:
    def __init__(self, settings: Settings, *, store: EventStore | None = None,
                 gh: Callable[..., subprocess.CompletedProcess[str]] = ship.gh,
                 fixer: Callable[[Path, str], str] | None = None,
                 provider_factory: Callable[[], Any] | None = None,
                 desktop: Callable[[str, str], None] | None = notify_desktop,
                 log: Callable[[str], None] = lambda line: print(line, flush=True)) -> None:
        if settings.root is None:
            raise ValueError("ah serve runs inside a git repository")
        self.settings, self.root = settings, settings.root
        self.store = store or store_for(settings)
        self.gh, self.desktop, self.log = gh, desktop, log
        self.fixer = fixer
        self.provider_factory = provider_factory or self._chat_provider
        self.sessions, self.memory = sessions_for(settings), memory_for(settings)
        self.config = settings.section("serve")
        self.owner = f"{platform.node()}:{os.getpid()}"
        self.worker = Worker(self.store, self.handlers, owner=self.owner, log=self.log)
        self.wake = self.worker.wake         # set by the web chat so a new message is handled at once

    def reload(self) -> None:
        """Read the configuration again (after the web setup stored a key or chose a model)."""
        from .config import load

        self.settings = load(self.root)
        self.config = self.settings.section("serve")

    # --- event sources ---------------------------------------------------------------

    def poll_github(self) -> int:
        """One ``ci_failed`` event per failed head commit of an open PR of yours. No model calls."""
        fields = "number,headRefName,headRefOid,isCrossRepository,statusCheckRollup,title"
        authors = self.config.get("pr_authors", ["@me"])
        found = 0
        for author in authors:
            listed = self.gh("pr", "list", "--state", "open", "--author", author, "--json", fields, "--limit", "50",
                             cwd=self.root, check=False, timeout=120)
            if listed.returncode != 0:
                self.log(f"github poll failed: {(listed.stderr or listed.stdout).strip()[:200]}")
                continue
            for pr in json.loads(listed.stdout or "[]"):
                checks = pr.get("statusCheckRollup") or []
                states = [(c.get("conclusion") or c.get("state") or "").upper() for c in checks]
                running = [(c.get("status") or "").upper() for c in checks if c.get("status")]
                if pr.get("isCrossRepository") or not any(s in FAILED for s in states) or any(
                        s in PENDING for s in running + states):
                    continue
                failed = [c.get("name") or c.get("context") or "check" for c in checks
                          if (c.get("conclusion") or c.get("state") or "").upper() in FAILED]
                event = self.store.put("ci_failed", {
                    "pr": pr["number"], "head": pr["headRefName"], "sha": pr["headRefOid"],
                    "title": pr.get("title", ""), "failed": failed}, dedupe=f"ci:{pr['number']}:{pr['headRefOid']}")
                if event:
                    found += 1
                    self.log(f"PR #{pr['number']}: checks failed on {pr['headRefOid'][:8]} ({', '.join(failed)})")
        return found

    # --- the worker ------------------------------------------------------------------

    def handlers(self) -> dict[str, Callable[[list[Event]], str]]:
        table = {"ci_failed": self.on_ci_failed, "message": self.on_message,
                 "approval": self.on_approval, "ship": self.on_ship}
        return {kind: self._blocked_on_tamper(handler) for kind, handler in table.items()}

    def _blocked_on_tamper(self, handler: Callable[[list[Event]], str]) -> Callable[[list[Event]], str]:
        """Finish the event and notify the user when the worktree is unsafe to use."""
        def run(events: list[Event]) -> str:
            try:
                return handler(events)
            except gitops.GitTamperError as exc:
                if isinstance(exc, gitops.SandboxQuarantineError):
                    title = "Blocked: test processes may still run"
                    reason = f"Inspect the quarantined worktree with ah quarantine. {exc}"
                elif isinstance(exc, ConfigChanged):
                    title = "Blocked: agent or shell configuration changed"
                    reason = str(exc)
                else:
                    title = "Blocked: worktree git directory changed"
                    reason = f"a worktree's git directory was changed: {exc}"
                self.tell("outcome", title, reason[:1500], session=events[-1].session)
                self.log(f"{events[0].kind} blocked: {reason}")
                return f"blocked: {reason}"[:300]
        return run

    def tick(self) -> bool:
        """Fire due timers and handle one batch of events. True if anything was handled."""
        handled = self.worker.tick()
        if handled:
            self.deliver()
        return handled

    def tell(self, kind: str, title: str, body: str = "", *, session: str | None = None,
             ref: str | None = None) -> None:
        self.store.notify(kind, title, body, session=session, ref=ref)

    def deliver(self) -> None:
        deliver(self.store, self.config, self.desktop)

    def wake_goals(self) -> None:
        """Go on with the goals that can (see ``Supervisor.due``), and show what goals had to say."""
        from .supervisor import Supervisor, wake

        @contextmanager
        def logged(what: str) -> Iterator[None]:
            try:
                yield
            except Exception as exc:  # the service and the other goals go on; the next round tries again
                self.log(f"{what}: {type(exc).__name__}: {exc}"[:300])

        with logged("goals"):
            for goal in Supervisor(self.settings).due():
                with logged(f"goal {goal}"):
                    if job := wake(self.settings, goal):
                        self.log(f"goal {goal} goes on in the background (job {job})")
        with logged("notifications"):
            self.deliver()

    @contextmanager
    def _stop_on_sigterm(self) -> Iterator[Callable[[], bool]]:
        """Yield a check whether SIGTERM came. The handler sets no event: the code it interrupts may hold its lock."""
        received: list[int] = []
        if threading.current_thread() is not threading.main_thread():
            yield lambda: False
            return

        previous = signal.signal(signal.SIGTERM, lambda signum, _frame: received.append(signum))
        try:
            yield lambda: bool(received)
        finally:
            signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)

    def run_once(self, *, github: bool = True) -> tuple[int, int]:
        with self._stop_on_sigterm() as stopped:
            found = self.poll_github() if github else 0
            handled = 0
            while not stopped() and self.tick():
                handled += 1
            if not stopped():
                self.wake_goals()
            return found, handled

    def run_forever(self, *, poll_seconds: float | None = None, github: bool = True) -> None:
        poll = float(poll_seconds or self.config.get("poll_seconds", 180))
        next_poll = 0.0
        self.log(f"ah serve: {self.root} (poll GitHub every {poll:.0f}s; idle makes no model calls)")
        with self._stop_on_sigterm() as stopped:
            while not stopped():
                if github and time.time() >= next_poll:
                    self.poll_github()
                    next_poll = time.time() + poll
                if stopped():
                    break
                if self.tick():
                    continue
                self.wake_goals()
                wake = self.store.next_wake()
                deadline = min(next_poll if github else time.time() + 60, wake if wake else time.time() + 60)
                # Short naps pick up external inbox writes and SIGTERM. The web chat wakes the loop at once.
                self.wake.wait(max(0.5, min(5.0, deadline - time.time())))
                self.wake.clear()

    # --- handlers ----------------------------------------------------------------------

    def _git(self, *args: str, cwd: Path) -> str:
        return gitops.git(*args, cwd=cwd)

    def _fix_with_role(self, worktree: Path, task: str, run: Run) -> str:
        from .engines import run_role

        role = self.config.get("fixer", "executor")
        result = run_role(self.settings, role, task, cwd=worktree, log_dir=self.settings.state_dir / "serve-logs",
                          add_dirs=[], timeout=5400, wait_for_quota=False,
                          shell=WorkerShell(self.settings, worktree, run))
        return result.text

    def on_ci_failed(self, events: list[Event]) -> str:
        from .pipeline import format_tests, run_tests, stage_and_commit, tests_state_of

        data = events[-1].payload
        pr, head, sha = data["pr"], data["head"], data["sha"]
        session = f"ci-{pr}-{sha[:8]}"
        remote = gitops.configured_remote(self.settings)
        gitops.check_ref(head, "PR head branch")
        self._git("fetch", "-q", remote, head, cwd=self.root)
        current = self._git("rev-parse", f"{remote}/{head}", cwd=self.root)
        if current != sha:
            return f"PR #{pr} moved on ({current[:8]}); the new head gets its own event"
        run = Run.new(self.settings, f"serve-{session}")
        worktree, base, branch = gitops.create_worktree(self.settings, run.id, base_ref=f"{remote}/{head}")
        log = ship.failed_log(worktree, head)
        checks = ", ".join(data.get("failed") or []) or "failed checks"
        base_name = gitops.configured_base(self.settings)
        task = ship.fix_ci_prompt(self.settings, worktree, branch=head, checks=checks, log=log,
                                  bases=[f"{remote}/{base_name}", base_name])
        config_before = gitops.agent_config_fingerprint(worktree)  # .claude/, .codex/, .mcp.json, .envrc (any case)
        safe = run.redactor.text  # for all text of a worker that the user, a commit or a pull request will show
        try:
            summary = safe(self.fixer(worktree, task) if self.fixer else self._fix_with_role(worktree, task, run))
        except WorkerBlocked as blocked:
            summary = safe(str(blocked))  # the checks below decide what becomes of the worktree
        gitops.check_quarantine(worktree)
        run.save("fix.md", summary)
        # Before the tests, a commit or a push: config the fixer left would run on the host the next time anything
        # starts in this worktree, so the fix is not offered at all.
        if changed := gitops.agent_config_changes(worktree, config_before):
            gitops.remove_worktree(self.settings, worktree, branch, force=True)
            self.tell("outcome", f"PR #{pr}: the fix added agent/shell configuration; not offered",
                      "\n".join(changed[:20]), session=session)
            return "unsafe"
        gitops.block_populated_gitlinks(worktree)  # a ``.git`` the fixer planted under a gitlink: blocked, not run
        # Committed before the tests, which may change the worktree: what they tested is what is offered.
        # Masked before it is cut, here and below: half a path is not recognised.
        about = ship.public_text(self.settings, summary.strip())[:2000]
        refused = stage_and_commit(self.settings, worktree, f"Fix CI on PR #{pr}\n\n{about}", run)
        if self._git("rev-parse", "HEAD", cwd=worktree) == sha:
            gitops.remove_worktree(self.settings, worktree, branch, force=True)
            self.tell("outcome", f"PR #{pr}: no fix found for the failing checks",
                      f"{checks}\n\n{summary.strip()[:1500]}", session=session)
            return "no change"
        problems = gitops.unsafe_changes(self.settings, worktree, base)
        if problems:
            gitops.remove_worktree(self.settings, worktree, branch, force=True)
            self.tell("outcome", f"PR #{pr}: the fix touched protected paths; not offered", "\n".join(problems),
                      session=session)
            return "unsafe"
        commit = self._git("rev-parse", "HEAD", cwd=worktree)
        result = run_tests(self.settings, worktree, run.dir / "tests.log", sandbox_tests=True, run=run, phase="ci_fix")
        passed, tests = result
        tests_status = tests_state_of(self.settings, result)
        test_report = format_tests(tests_status, tests)
        run.meta(tests_status=tests_status, tests_summary=tests)
        stat = safe(self._git("diff", "--stat", gitops.SUBMODULES_SEE, f"{base}..HEAD", cwd=worktree))
        report = stat + f"\n\n{test_report}" + (safe(f"\n\nNot staged: {', '.join(refused)}") if refused else "")
        detail = {"pr": pr, "head": head, "sha": sha, "commit": commit, "worktree": str(worktree), "branch": branch,
                  "run": run.id, "tests_passed": passed, "tests_status": tests_status,
                  "summary": f"{report}\n\n{summary.strip()[:1200]}"}
        approval = self.store.request_approval(session, "push", f"Push the CI fix to PR #{pr} ({head})", detail)
        run.meta(pr=pr, approval=approval, worktree=str(worktree), branch=branch, base=base)
        return f"asked approval {approval}"

    def on_approval(self, events: list[Event]) -> str:
        results = []
        for event in events:
            data = event.payload
            if data.get("action") == "push":
                results.append(self._push(event.session or "", data))
            elif data.get("action") == "tool":
                results.append(self._resume_chat(event.session or "", data))
            elif data.get("action") == "ship":
                results.append(self._open_pr(event.session or "", data))
        return "; ".join(results)

    def _push(self, session: str, data: dict[str, Any]) -> str:
        detail = data["detail"]
        worktree, pr, head = Path(detail["worktree"]), detail["pr"], detail["head"]
        remote = gitops.configured_remote(self.settings)
        gitops.check_ref(head, "PR head branch")
        if not data.get("approved"):
            gitops.remove_worktree(self.settings, worktree, detail["branch"], force=True)
            self.tell("outcome", f"PR #{pr}: fix discarded", data.get("note", ""), session=session)
            return "denied"
        if not worktree.exists() or self._git("rev-parse", "HEAD", cwd=worktree) != detail["commit"]:
            self.tell("outcome", f"PR #{pr}: the fix changed since you approved it; not pushed", session=session)
            return "stale"
        remote_head = self._git("ls-remote", remote, f"refs/heads/{head}", cwd=worktree).split()
        if not remote_head or remote_head[0] != detail["sha"]:
            self.tell("outcome", f"PR #{pr}: someone pushed to {head} meanwhile; fix not pushed",
                      f"approved fix kept in {worktree}", session=session)
            return "moved"
        self._git("push", "-q", remote, f"HEAD:refs/heads/{head}", cwd=worktree)
        gitops.remove_worktree(self.settings, worktree, detail["branch"], force=True)
        self.tell("outcome", f"PR #{pr}: CI fix pushed", detail.get("summary", "")[:800], session=session)
        return "pushed"

    # --- chat sessions ---------------------------------------------------------------

    def _chat_provider(self) -> tuple[Any, str]:
        from .engines import api_provider

        chat = self.settings.section("chat")
        if not chat.get("provider") or not chat.get("model"):
            raise ValueError("set [chat] provider and model to use `ah send`")
        return api_provider(self.settings, chat["provider"]), chat["model"]

    def workspace(self, session: str, state: dict[str, Any]) -> Path:
        """Where a chat session works. By default its own worktree on a ``harness/chat-…`` branch from the
        base branch, so the user's checkout is never touched and the session can be shipped as a PR;
        ``[chat] workspace = "checkout"`` works in the repository itself (no shipping)."""
        checkout = self.settings.section("chat").get("workspace", "worktree") == "checkout"
        if "exec_config" in state or (not checkout and state.get("worktree") and Path(state["worktree"]).exists()):
            worktree = Path(state["worktree"])
            check_chat_worktree(worktree, state)
            if not checkout:
                return worktree
        if checkout:
            return self.root
        base = gitops.configured_base(self.settings)
        verified = gitops.git_process("rev-parse", "--verify", "-q", "--end-of-options", base, cwd=self.root)
        ref = base if verified.returncode == 0 else "HEAD"
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", session)[:60]
        name = slug if slug.startswith("chat-") else "chat-" + slug
        worktree, base_sha, branch = gitops.create_worktree(self.settings, name, base_ref=ref)
        state.update(worktree=str(worktree), branch=branch, base=base_sha)
        return worktree

    def _agent(self, session: str, state: dict[str, Any]) -> tuple[Agent, WorkerShell | None]:
        from .engines import policy

        provider, model = self.provider_factory()  # first: a session without a model gets no worktree
        root = self.workspace(session, state)
        ctx = Context(root=root, policy=policy(self.settings, self.settings.section("chat")),
                      defer=True, memory=self.memory, approved=approved_pairs(state.get("approved")),
                      denied=set(id_list(state.get("denied"))), expired=set(id_list(state.get("expired"))),
                      edited=bool(state.get("edited", False)),
                      deny_runners=True)
        shell = None
        tools = tool_set(self.config.get("tools", "assistant"))
        if "exec" in tools and root != self.root and not state.get("audit_failed"):
            run = Run.new(self.settings, state["exec_run"]) if state.get("exec_run") else None
            shell = WorkerShell(self.settings, root, run)
            if shell.unavailable():
                shell = None
            else:
                ctx.shell = self._chat_shell(shell, state)
        index = self.memory.index_text()
        system = ASSISTANT_SYSTEM.format(root=self.root, rules=self.settings.rules_text(),
                                         memory="\n" + index if index else "")
        agent = Agent(provider, model, system, tools, ctx, role="serve",
                      session=session, budget=Budget(max_turns=int(self.config.get("max_turns", 40))))
        if "exec" in agent.tools:
            agent.system += "\nUse exec to run tests and builds in the sandbox without approval by default."
        return agent, shell

    @staticmethod
    def _chat_shell(shell: WorkerShell, state: dict[str, Any]) -> Callable[[str, int], tuple[str, bool]]:
        def execute(command: str, timeout: int) -> tuple[str, bool]:
            result = shell.execute(command, timeout)
            if shell.audit_failed:
                state["audit_failed"] = True
            check_chat_worktree(shell.worktree, state)
            return result

        return execute

    def _continue(self, session: str, messages: list[Message], state: dict[str, Any]) -> str:
        agent, shell = self._agent(session, state)
        self.sessions.save(session, messages, state)  # with a new worktree: a retry goes on there
        ctx = agent.ctx
        messages, _used = compact(messages, agent.provider, agent.model, role="serve", session=session,
                                  limit_tokens=int(self.config.get("compact_at_tokens", 60_000)))
        started = id_list(state.get("started"))

        def snapshot() -> dict[str, Any]:
            # ``edited`` travels with the session: a later turn (a new run, a resume after an approval) must not
            # forget that earlier turns changed files, or test runners would look like the user's own code again.
            return {**{k: v for k, v in state.items() if k != "waiting"},
                    "approved": sorted(ctx.approved), "denied": sorted(ctx.denied), "expired": sorted(ctx.expired),
                    "started": started[-KEPT_IDS:], "edited": ctx.edited}

        def on_start(call: Any) -> None:
            # Save the start of exec or an approved call before it runs. The approval is gone and the call
            # has a placeholder result ("interrupted, not re-run"). A provider error or a crash after the command ran
            # (the event is retried) finds the call answered and never runs it again; the real result replaces the
            # placeholder when the call finishes. If this cannot be saved, the call does not run.
            if call.name == "exec" and shell is not None:
                state["exec_run"] = shell.run.id
                state["exec_config"] = gitops.agent_config_fingerprint(ctx.root)
            started.append(call.id)
            record_result(messages, Message("tool", INTERRUPTED, tool_call_id=call.id, tool_name=call.name,
                                            is_error=True))
            self.sessions.save(session, messages, snapshot())

        ctx.on_start = on_start
        # Saved before each tool call, so the web chat shows the work as it happens, and when a result has replaced a
        # placeholder, so that a later error does not lose it.
        agent.on_event = lambda kind, *_args: (self.sessions.save(session, messages, snapshot())
                                               if kind in ("tool_call", "started_call_answered") else None)
        try:
            result = agent.run(messages)
        except Exception:
            if state.get("audit_failed"):
                self.sessions.save(session, messages, snapshot())
            raise
        state = snapshot()
        if result.stop == "approval":
            call = result.pending.call
            # The approval shows what will run (the tool and its full arguments), never the model's words about it;
            # those are kept apart as an untrusted note. It is bound to this exact call (id and ``call_hash``).
            # A shell command, or an edit of a protected path, is terminal-only (``ah approve``: tty and typed
            # confirmation): the web page and anything else that can reach the store cannot answer it
            # (``events.human_only``).
            approval = self.store.request_approval(
                session, "tool", hostexec.tool_approval_title(call),
                hostexec.tool_approval_detail(call, ctx.root, result.pending.reason, result.text))
            state["waiting"] = approval
            self.sessions.save(session, messages, state)
            return f"waiting for approval {approval}"
        self.sessions.save(session, messages, state)
        self._tell_reply(session, result.text or f"(stopped: {result.stop})")
        return result.stop

    def _tell_reply(self, session: str, text: str) -> None:
        self.tell("reply", f"Reply in {session}", text[:4000], session=session)

    def on_message(self, events: list[Event]) -> str:
        session = events[0].session or "chat"
        messages, state = self.sessions.load(session)
        received = [number for number in state.get("received") or [] if isinstance(number, int)]
        new = [event for event in events if event.id not in received]  # a retried event is in the session already
        if state.get("waiting"):
            # A new message while a question is open: it is answered first, the message waits.
            for event in new:
                self.store.put("message", event.payload, session=session, at=time.time() + 60,
                               dedupe=f"deferred:{event.id}")
            return "deferred: session waits for an approval"
        if new:
            messages.append(Message("user", "\n\n".join(str(e.payload.get("text", "")) for e in new).strip()))
            state["received"] = [*received, *(event.id for event in new)][-max(KEPT_IDS, len(new)):]
            self.sessions.save(session, messages, state)   # the message shows at once, and survives a crash
        elif messages[-1].role == "assistant" and not messages[-1].tool_calls:
            self._tell_reply(session, messages[-1].content)  # the first try may have failed before it told the user
            return "already answered"
        return self._continue(session, messages, state)

    def _resume_chat(self, session: str, data: dict[str, Any]) -> str:
        messages, state = self.sessions.load(session)
        detail = data["detail"]
        call_id, digest = detail["call_id"], detail.get("call_hash")
        approval = str(data.get("approval") or "")
        answered = id_list(state.get("answered"))
        if not approval or approval not in answered:
            if data.get("approved") and isinstance(digest, str) and digest:
                # The approval covers this call id with exactly these arguments, once (see ``Context.approved``).
                state["approved"] = sorted(approved_pairs(state.get("approved")) | {(call_id, digest)})
            elif data.get("approved"):
                # A row without a ``call_hash`` (an older one) cannot be bound to a call, so it approves nothing:
                # the model is told the approval expired and may ask again (not that the user declined).
                state["expired"] = sorted(set(id_list(state.get("expired"))) | {call_id})
            else:
                state["denied"] = sorted(set(id_list(state.get("denied"))) | {call_id})
            # Idempotent per approval id: the answer is applied and saved once, before anything runs. A retry of
            # this event (the handler failed after the command ran) finds the id here, adds no second approval, and
            # the call, already started, is reported as interrupted instead of being run again.
            state["answered"] = ([*answered, approval] if approval else answered)[-KEPT_IDS:]
            state.pop("waiting", None)
            self.sessions.save(session, messages, state)
        elif messages and messages[-1].role == "assistant" and not messages[-1].tool_calls:
            return f"approval {approval} was already applied and the run it resumed has finished"
        return self._continue(session, messages, state)


    # --- shipping a chat session as a PR ------------------------------------------------

    def session_diff(self, session: str) -> str:
        """What a chat session changed against its base: committed and uncommitted (for review)."""
        _messages, state = self.sessions.load(session)
        worktree = Path(state.get("worktree") or "")
        if not state.get("base") or not worktree.exists():
            return ""
        try:
            # Against the work tree: ``SUBMODULES_SKIP`` (git must not look inside a submodule the session's worker
            # wrote). A gitlink the session committed is listed below instead (commit against commit is safe).
            plain = ("--no-ext-diff", "--no-textconv")  # no program that the worktree's attributes name
            diff = gitops.git("diff", gitops.SUBMODULES_SKIP, *plain, state["base"], cwd=worktree, check=False)
            try:
                links = [entry.path for entry in gitops.branch_diff(worktree, state["base"], "HEAD")
                         if gitops.GITLINK_MODE in (entry.old_mode, entry.new_mode)]
            except gitops.GitTamperError:
                raise
            except gitops.GitError:  # a base that does not resolve: no note
                links = []
            if links:
                note = "(submodule/gitlink changes, not shown as text: " + ", ".join(links) + ")"
                diff += ("\n" if diff else "") + note
            # New files the agent has not committed yet (the index is left alone).
            others = gitops.bounded_process("ls-files", "-z", "--others", "--exclude-standard",
                                            cwd=worktree).stdout  # each name exactly as it is
            for path in filter(None, others.split("\0")):
                if not regular_file(worktree / path, worktree.resolve()):
                    continue
                added = gitops.git_process("diff", "--no-index", *plain, "--", "/dev/null", path, cwd=worktree)
                diff += ("\n" if diff else "") + added.stdout.strip()
        except gitops.GitTamperError as exc:  # blocked: git is not run in a worktree whose .git was changed
            return f"(diff not shown: the session's worktree git directory was changed: {exc})"
        except gitops.GitError as exc:
            return f"(diff not shown: {exc})"
        return diff

    def on_ship(self, events: list[Event]) -> str:
        """Commit a chat session's changes and ask one approval to push them and open a PR."""
        from .pipeline import format_tests, run_tests, stage_and_commit, tests_state_of

        session = events[-1].session or ""
        title = str(events[-1].payload.get("title") or "").strip()
        messages, state = self.sessions.load(session)
        worktree = Path(state.get("worktree") or "")
        if not state.get("base") or not worktree.exists():
            self.tell("outcome", f"{session}: nothing to ship", "this session has no worktree of its own",
                      session=session)
            return "no worktree"
        check_chat_worktree(worktree, state)
        asks = [m.content for m in messages if m.role == "user" and m.content.strip()]
        title = (ship.public_text(self.settings, title or f"Changes from {session}") if title or not asks
                 else ship.public_text(self.settings, asks[0].strip().splitlines()[0])[:72])
        run = Run.new(self.settings, prefix=f"ship-{session}-")
        refused = stage_and_commit(self.settings, worktree, title, run)
        if self._git("rev-list", "--count", f"{state['base']}..HEAD", cwd=worktree) == "0":
            self.tell("outcome", f"{session}: nothing to ship", "no changes against the base branch", session=session)
            return "no changes"
        problems = gitops.unsafe_changes(self.settings, worktree, state["base"])
        if problems:
            self.tell("outcome", f"{session}: not offered for shipping", "\n".join(problems), session=session)
            return "unsafe"
        result = run_tests(self.settings, worktree, run.dir / "tests.log", sandbox_tests=True, run=run, phase="ship")
        passed, tests = result
        tests_status = tests_state_of(self.settings, result)
        test_report = format_tests(tests_status, tests)
        run.meta(tests_status=tests_status, tests_summary=tests)
        safe = run.redactor.text
        stat = safe(self._git("diff", "--stat", gitops.SUBMODULES_SEE, f"{state['base']}..HEAD", cwd=worktree))
        replies = [m.content for m in messages if m.role == "assistant" and m.content.strip()]
        about = ship.public_text(self.settings, replies[-1].strip())[:3000] + "\n\n" if replies else ""
        body = (f"{about}```\n{stat}\n```\n\n{test_report}"
                + (safe(f"\n\nNot staged: {', '.join(refused)}") if refused else ""))
        detail = {"worktree": str(worktree), "branch": state["branch"], "base": state["base"], "title": title,
                  "commit": self._git("rev-parse", "HEAD", cwd=worktree), "run": run.id, "tests_passed": passed,
                  "tests_status": tests_status, "body": body, "summary": f"{stat}\n\n{test_report}"}
        approval = self.store.request_approval(session, "ship", f"Open a PR: {title}", detail)
        return f"asked approval {approval}"

    def _open_pr(self, session: str, data: dict[str, Any]) -> str:
        from .pipeline import Run

        detail = data["detail"]
        if not data.get("approved"):
            self.tell("outcome", f"{session}: PR not opened", data.get("note", "") or "declined; the session can go on",
                      session=session)
            return "denied"
        worktree = Path(detail["worktree"])
        if not worktree.exists() or self._git("rev-parse", "HEAD", cwd=worktree) != detail["commit"]:
            self.tell("outcome", f"{session}: changed since you approved; PR not opened", session=session)
            return "stale"
        check_chat_worktree(worktree, self.sessions.load(session)[1])  # a later command may have blocked the session
        ship.push(self.settings, worktree, detail["branch"])
        url = ship.open_pr(self.settings, worktree, detail["branch"], detail["title"], detail["body"],
                           Run.new(self.settings, detail["run"]).dir / "pr-body.md")
        self.tell("outcome", f"PR opened: {detail['title']}", url, session=session, ref=url)
        return url


# --- helpers for the CLI and the MCP server ---------------------------------------------

def parse_duration(text: str) -> float:
    """'90s', '15m', '2h', '1d' → seconds."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd])\s*", text or "")
    if not match:
        raise ValueError(f"bad duration {text!r}; use e.g. 30m, 2h, 1d")
    return float(match.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2)]


def send(settings: Settings, text: str, session: str | None = None) -> tuple[str, int | None]:
    session = session or f"chat-{uuid.uuid4().hex[:8]}"
    return session, store_for(settings).put("message", {"text": text}, session=session)


def request_ship(settings: Settings, session: str, title: str = "") -> int | None:
    """Ask the service to ship a chat session as a PR (it asks one approval before pushing)."""
    return store_for(settings).put("ship", {"title": title}, session=session)


LAUNCH_AGENT = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>{label}</string>
  <key>ProgramArguments</key><array>{args}</array>
  <key>WorkingDirectory</key><string>{cwd}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict></plist>
"""


def launch_agent(settings: Settings) -> tuple[str, str]:
    """(path, plist) of a macOS LaunchAgent that keeps ``ah serve`` running for this repository."""
    root = settings.root or Path.cwd()
    label = "dev.agent-harness.serve." + re.sub(r"[^A-Za-z0-9]+", "-", root.name).strip("-").lower()
    # -P: the agent runs in the repository, which must stay off sys.path. -E: PYTHON* variables are ignored.
    argv = [sys.executable, "-P", "-E", "-m", "agent_harness.cli", "serve"]
    args = "".join(f"<string>{shlex.quote(a) if ' ' in a else a}</string>" for a in argv)
    log = settings.state_dir / "serve.log"
    path = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    return str(path), LAUNCH_AGENT.format(label=label, args=args, cwd=root, log=log)
