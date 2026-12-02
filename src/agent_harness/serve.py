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
import time
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import gitops, ship
from .config import Settings
from .core.agent import CODING_SYSTEM, Agent, Budget
from .core.events import Event, EventStore
from .core.memory import Memory
from .core.providers import Message
from .core.session import SessionStore, compact
from .core.tools import Context, tool_set

FAILED = {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ERROR", "ACTION_REQUIRED"}
PENDING = {"QUEUED", "IN_PROGRESS", "PENDING", "WAITING", "REQUESTED", "EXPECTED"}

ASSISTANT_SYSTEM = CODING_SYSTEM + """
You run inside an always-on service: the user is not watching. Work from the message, finish with a
short answer they can read later. When an action needs their approval the run pauses and resumes
with their answer; do not ask for permission in prose. Save durable facts (decisions, preferences,
gotchas) with memory_write; read notes listed in the memory index with memory_read.
{memory}"""


def store_for(settings: Settings) -> EventStore:
    return EventStore(settings.state_dir / "serve.db")


def memory_for(settings: Settings) -> Memory:
    return Memory((settings.root or Path.cwd()) / ".agent-harness" / "memory",
                  shared=bool(settings.section("memory").get("commit", False)))


def sessions_for(settings: Settings) -> SessionStore:
    return SessionStore(settings.state_dir / "sessions")


def notify_desktop(title: str, body: str) -> None:
    """macOS notification centre; silently nothing elsewhere."""
    if platform.system() != "Darwin":
        return
    script = f"display notification {json.dumps(body[:200])} with title {json.dumps('ah: ' + title[:80])}"
    subprocess.run(["osascript", "-e", script], capture_output=True, timeout=10, check=False)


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
        self.fixer = fixer or self._fix_with_role
        self.provider_factory = provider_factory or self._chat_provider
        self.sessions, self.memory = sessions_for(settings), memory_for(settings)
        self.config = settings.section("serve")
        self.owner = f"{platform.node()}:{os.getpid()}"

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

    def tick(self) -> bool:
        """Fire due timers and handle one batch of events. True if anything was handled."""
        self.store.fire_due()
        events = self.store.claim(self.owner)
        if not events:
            return False
        kind = events[0].kind
        try:
            handler = {"ci_failed": self.on_ci_failed, "message": self.on_message,
                       "approval": self.on_approval}.get(kind)
            if handler is None:
                raise ValueError(f"no handler for event kind {kind!r}")
            result = handler(events)
            self.store.finish(events, result or "")
        except Exception as error:  # noqa: BLE001 (one bad event must not stop the service)
            self.log(f"{kind} failed: {error}")
            self.store.fail(events, f"{type(error).__name__}: {error}\n{traceback.format_exc()[-2000:]}")
            if events[0].attempts >= 3:
                self.tell("error", f"{kind} gave up", f"{type(error).__name__}: {error}", session=events[0].session)
        self.deliver()
        return True

    def tell(self, kind: str, title: str, body: str = "", *, session: str | None = None,
             ref: str | None = None) -> None:
        self.store.notify(kind, title, body, session=session, ref=ref)

    def deliver(self) -> None:
        """Push new outbox entries to the desktop (approvals and outcomes only)."""
        pending = self.store.undelivered()
        if self.desktop and self.config.get("notify", "desktop") == "desktop":
            for note in pending:
                self.desktop(note["title"], note["body"])
        self.store.mark_delivered([note["id"] for note in pending])

    def run_forever(self, *, poll_seconds: float | None = None, github: bool = True) -> None:
        poll = float(poll_seconds or self.config.get("poll_seconds", 180))
        stop = {"now": False}
        signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
        next_poll = 0.0
        self.log(f"ah serve: {self.root} (poll GitHub every {poll:.0f}s; idle makes no model calls)")
        while not stop["now"]:
            if github and time.time() >= next_poll:
                self.poll_github()
                next_poll = time.time() + poll
            if self.tick():
                continue
            wake = self.store.next_wake()
            deadline = min(next_poll if github else time.time() + 60, wake if wake else time.time() + 60)
            # Short naps so `ah send`/`ah approve` (written to the inbox by other processes) are picked up quickly.
            time.sleep(max(0.5, min(5.0, deadline - time.time())))

    # --- handlers ----------------------------------------------------------------------

    def _git(self, *args: str, cwd: Path) -> str:
        return gitops.git(*args, cwd=cwd)

    def _fix_with_role(self, worktree: Path, task: str) -> str:
        from .engines import run_role

        role = self.config.get("fixer", "executor")
        result = run_role(self.settings, role, task, cwd=worktree, log_dir=self.settings.state_dir / "serve-logs",
                          add_dirs=[self.root / ".git"], timeout=5400, wait_for_quota=False)
        return result.text

    def on_ci_failed(self, events: list[Event]) -> str:
        from .pipeline import Run, prompt, run_tests, stage_and_commit, tests_command

        data = events[-1].payload
        pr, head, sha = data["pr"], data["head"], data["sha"]
        session = f"ci-{pr}-{sha[:8]}"
        remote = self.settings.section("git").get("remote", "origin")
        self._git("fetch", "-q", remote, head, cwd=self.root)
        current = self._git("rev-parse", f"{remote}/{head}", cwd=self.root)
        if current != sha:
            return f"PR #{pr} moved on ({current[:8]}); the new head gets its own event"
        run = Run.new(self.settings, f"serve-{session}")
        worktree, base, branch = gitops.create_worktree(self.settings, run.id, base_ref=f"{remote}/{head}")
        log = ship.failed_log(worktree, head)
        checks = ", ".join(data.get("failed") or []) or "failed checks"
        task = prompt("fix_ci", self.settings, branch=head, checks=checks, log=log,
                      tests=tests_command(self.settings) or "no test command configured")
        summary = self.fixer(worktree, task)
        run.save("fix.md", summary)
        passed, tests = run_tests(self.settings, worktree, run.dir / "tests.log")
        stage_and_commit(self.settings, worktree, f"Fix CI on PR #{pr}\n\n{summary.strip()[:2000]}", run)
        if self._git("rev-parse", "HEAD", cwd=worktree) == sha:
            gitops.remove_worktree(self.settings, worktree, branch, force=True)
            self.tell("outcome", f"PR #{pr}: no fix found for the failing checks",
                      f"{checks}\n\n{summary.strip()[:1500]}", session=session)
            return "no change"
        problems = gitops.unsafe_changes(self.settings, worktree, base)
        stat = self._git("diff", "--stat", f"{base}..HEAD", cwd=worktree)
        if problems:
            gitops.remove_worktree(self.settings, worktree, branch, force=True)
            self.tell("outcome", f"PR #{pr}: the fix touched protected paths; not offered", "\n".join(problems),
                      session=session)
            return "unsafe"
        commit = self._git("rev-parse", "HEAD", cwd=worktree)
        detail = {"pr": pr, "head": head, "sha": sha, "commit": commit, "worktree": str(worktree), "branch": branch,
                  "run": run.id, "tests_passed": passed,
                  "summary": f"{stat}\n\nTests: {'pass' if passed else 'FAIL'} ({tests})\n\n{summary.strip()[:1200]}"}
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
        return "; ".join(results)

    def _push(self, session: str, data: dict[str, Any]) -> str:
        detail = data["detail"]
        worktree, pr, head = Path(detail["worktree"]), detail["pr"], detail["head"]
        remote = self.settings.section("git").get("remote", "origin")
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

    def _agent(self, session: str, state: dict[str, Any]) -> tuple[Agent, Context]:
        from .engines import policy

        provider, model = self.provider_factory()
        ctx = Context(root=self.root, policy=policy(self.settings, self.settings.section("chat")), defer=True,
                      memory=self.memory, approved=set(state.get("approved", [])), denied=set(state.get("denied", [])))
        index = self.memory.index_text()
        system = ASSISTANT_SYSTEM.format(root=self.root, rules=self.settings.rules_text(),
                                         memory="\n" + index if index else "")
        agent = Agent(provider, model, system, tool_set(self.config.get("tools", "assistant")), ctx, role="serve",
                      session=session, budget=Budget(max_turns=int(self.config.get("max_turns", 40))))
        return agent, ctx

    def _continue(self, session: str, messages: list[Message], state: dict[str, Any]) -> str:
        agent, ctx = self._agent(session, state)
        messages, _used = compact(messages, agent.provider, agent.model, role="serve", session=session,
                                  limit_tokens=int(self.config.get("compact_at_tokens", 60_000)))
        result = agent.run(messages)
        state = {"approved": sorted(ctx.approved), "denied": sorted(ctx.denied)}
        if result.stop == "approval":
            call = result.pending.call
            approval = self.store.request_approval(session, "tool", f"{call.name}: {result.pending.subject[:120]}",
                                                   {"call_id": call.id, "summary": result.text[:600]})
            state["waiting"] = approval
            self.sessions.save(session, messages, state)
            return f"waiting for approval {approval}"
        self.sessions.save(session, messages, state)
        self.tell("reply", f"Reply in {session}", (result.text or f"(stopped: {result.stop})")[:4000], session=session)
        return result.stop

    def on_message(self, events: list[Event]) -> str:
        session = events[0].session or "chat"
        messages, state = self.sessions.load(session)
        if state.get("waiting"):
            # A new message while a question is open: it is answered first, the message waits.
            for event in events:
                self.store.put("message", event.payload, session=session, at=time.time() + 60)
            return "deferred: session waits for an approval"
        text = "\n\n".join(str(event.payload.get("text", "")) for event in events).strip()
        messages.append(Message("user", text))
        return self._continue(session, messages, state)

    def _resume_chat(self, session: str, data: dict[str, Any]) -> str:
        messages, state = self.sessions.load(session)
        call_id = data["detail"]["call_id"]
        bucket = "approved" if data.get("approved") else "denied"
        state[bucket] = sorted(set(state.get(bucket, [])) | {call_id})
        state.pop("waiting", None)
        return self._continue(session, messages, state)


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
    argv = [sys.executable, "-m", "agent_harness.cli", "serve"]
    args = "".join(f"<string>{shlex.quote(a) if ' ' in a else a}</string>" for a in argv)
    log = settings.state_dir / "serve.log"
    path = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    return str(path), LAUNCH_AGENT.format(label=label, args=args, cwd=root, log=log)
