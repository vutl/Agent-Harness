"""Serial graph runner (S1a): approved task graph → attempts in worktrees → verified merges.

``Supervisor.start`` validates the graph, requires ``--approve <graph_hash>``, creates the integration
worktree/branch ``<branch_prefix><goal>`` and runs the nodes one at a time in dependency order. Each
node runs ``pipeline.execute`` on an attempt branch based on ``verified_head`` (a fix node on a
commit that already contains the failing child). The goal baseline, attempt tests, merged tree
and final verification run in the sandbox. The base branch is never written.

The heartbeat checks for cancellation and renews the fenced lease through final verification.
A failed renewal stops active tests and model calls. On exit the runner releases its lease.
``resume`` stops model processes left by a dead owner before repairing the integration worktree.
It repeats an interrupted merge with the finished attempt, takes over the result of an attempt that
ended just before the crash, and discards attempts that were still running.
Quarantine and unexpected errors during the run park the goal in the resumable phase ``halted``.
An empty quota parks it in ``parked``: the work so far is committed, the lease is released, and the
process waits up to ``park_hold`` seconds to go on by itself.

``Supervisor.submit`` stores a goal in phase ``approve`` with everything a start needs, and asks a person when
``approval.reasons`` finds any. ``resume`` starts it once it is approved, so a start that dies is started again.
``due`` lists the goals that can go on without a person, and ``wake`` goes on with one in the background.
"""

from __future__ import annotations

import contextlib
import hmac
import itertools
import json
import os
import secrets
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import approval, budget, gitops, integrate, integrity, jobs, pipeline, redact, verifiers
from .backends import get_backend
from .config import Settings
from .core import graph as g
from .core import hostexec, quarantine
from .core.events import EventStore
from .core.tools import _defer_sigterm
from .decompose import ValidatedGraph, validate_graph
from .engines import BudgetExhausted, QuotaExhausted


def _sources(edges: list[dict[str, Any]], node_id: str) -> list[str]:
    """Nodes that must be done before ``node_id`` (dependency and overlap edges)."""
    return [edge["src"] for edge in edges if edge["dst"] == node_id and edge["kind"] in ("dep", "overlap")]


def _recorded_calls(run_dir: Path) -> dict[str, int]:
    """Calls and tokens that ``pipeline.execute`` wrote to the run meta before it stopped (zeros when none), those of
    a call that raised included."""
    try:
        meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    result = {}
    for key in ("executor_calls", "reviewer_calls", "tokens_used", "unmeasured_calls"):
        value = meta.get(key) if isinstance(meta, dict) else None
        result[key] = value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0
    return result


class StartRefused(RuntimeError):
    """The goal may not start (empty allowlist, wrong approval mode, goal not resumable, ...)."""


class ApprovalRefused(StartRefused):
    def __init__(self, graph_hash: str) -> None:
        self.graph_hash = graph_hash
        super().__init__(f"approval required: rerun with --approve {graph_hash}")


# Tries to go on with a goal that gets nowhere, and the seconds between two background jobs for it.
WAKES, WAKE_AGAIN = 3, 600


def wake(settings: Settings, goal: str) -> str | None:
    """Go on with ``goal`` in a background job; the job's id, or ``None`` when there is nothing to start.

    The goal's lease decides who runs it, this only saves a process that would find it taken. A job ends when its goal
    has ended or stopped, so a goal that still can go on after ``WAKES`` of them, with nothing done since the first,
    takes its process (or the machine) down, or is refused each time: that is for a person. So is a job that somebody
    cancelled, until somebody takes the goal again or cancels it as well.
    """
    ended: list[dict[str, Any]] = []
    for number in itertools.count(1):
        name = f"{goal}.r{number}"
        job = jobs.status(settings, name)
        if job is None:
            try:
                jobs.check_name(settings, name)
            except jobs.JobCollision:  # reserved by a start that died before it had a process
                continue
            break
        if job["state"] in jobs.ACTIVE_STATES:
            return None
        ended.append(job)
    if ended and time.time() - ended[-1]["started"] < WAKE_AGAIN:
        return None
    database = settings.state_dir / "serve.db"
    store = g.GraphStore(database)
    if ended and ended[-1]["state"] == "cancelled":
        row = store.goal(goal)
        if store.claimed(goal) <= ended[-1].get("cancel_requested", 0) and not (row and row["cancel_requested"]):
            return None
    since = store.progressed(goal)
    if sum(job["started"] >= since for job in ended) >= WAKES:
        EventStore(database).notify(
            "outcome", f"goal {goal} does not go on by itself",
            f"{WAKES} background runs ended early; output of the last one: {ended[-1]['log']}\n"
            f"Next: ah goal resume {goal}", session=f"goal:{goal}", ref=f"stuck:{name}", once=True)
        return None
    # -P -E: see jobs.start
    command = [sys.executable, "-P", "-E", "-m", "agent_harness.cli", "goal", "resume", goal, "--wait"]
    try:
        jobs.start(settings, name, "goal", command, cwd=gitops._root(settings))
    except jobs.JobCollision:  # started by somebody else since
        return None
    return name


class Supervisor:
    """Runs one goal at a time: a second one needs its own instance."""

    def __init__(self, settings: Settings, store: g.GraphStore | None = None,
                 clock: Callable[[], float] = time.time, owner: str | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings
        self.clock, self.sleep = clock, sleep
        self.store = store or g.GraphStore(settings.state_dir / "serve.db", clock)
        self.events = EventStore(self.store.path, clock)
        self.owner = owner or f"supervisor-{os.getpid()}-{secrets.token_hex(3)}"
        self._cancel = g.GoalCancellation()
        self.last_goal: str | None = None  # the goal row ``start`` created, once it exists
        self._background = False           # nobody watches: ``resume(wait=True)``

    # --- start / resume -------------------------------------------------------------

    def _check_graph(self, graph: dict[str, Any]) -> tuple[ValidatedGraph, str]:
        """The validated graph and the commit it would start from."""
        settings = self.settings
        if not settings.section("models").get("allowed"):
            raise StartRefused("[models] allowed is empty: set the model allowlist in the user config")
        self._check_options()
        base = gitops.configured_base(settings)
        return validate_graph(graph, settings), gitops.git(
            "rev-parse", "--verify", "--end-of-options", f"refs/heads/{base}^{{commit}}", cwd=gitops._root(settings))

    def _create(self, goal: str, validated: ValidatedGraph, base_sha: str, spec: str, *, mode: str,
                asked: str | None = None) -> None:
        self.store.create_goal(
            goal, spec=spec or validated.graph["goal_summary"], graph=validated.graph,
            graph_hash=validated.graph_hash, approved_hash=None if asked else validated.graph_hash, approval_mode=mode,
            approval_id=asked, base_sha=base_sha, budget=validated.limits)
        self.last_goal = goal

    @staticmethod
    def _check_hash(validated: ValidatedGraph, approve: str | None) -> None:
        if approve is None or not hmac.compare_digest(str(approve), validated.graph_hash):
            raise ApprovalRefused(validated.graph_hash)

    def submit(self, graph: dict[str, Any], *, spec: str = "", summary: str = "", approve: str | None = None) -> str:
        """Store ``graph`` as a goal that ``resume`` starts once it is approved; ``summary`` is what a person reads.
        ``approve``: the hash, like for ``start``; then nobody is asked.

        The question comes first: a goal that nobody was asked about could never be approved.
        """
        validated, base_sha = self._check_graph(graph)
        goal = g.new_goal_id(self.clock())
        if approve is not None:
            self._check_hash(validated, approve)
            self._create(goal, validated, base_sha, spec, mode="cli_flag")
        elif why := approval.reasons(self.settings, validated):
            asked = self.events.request_approval(
                f"goal:{goal}", approval.ACTION, f"start goal {goal}: {validated.graph['goal_summary'][:80]}",
                {"goal": goal, "graph_hash": validated.graph_hash, "base_sha": base_sha, "reasons": why,
                 "summary": "\n".join([summary, *(f"asked because: {reason}" for reason in why)]).strip()})
            self._create(goal, validated, base_sha, spec, mode="approval", asked=asked)
        else:
            self._create(goal, validated, base_sha, spec, mode="risk_based")
        return goal

    def answer(self, row: dict[str, Any]) -> str:
        """``approved``, ``pending`` or ``denied`` for the graph the goal holds now."""
        if row["approved_hash"] == row["graph_hash"]:
            return "approved"
        asked = self.events.approval(row["approval_id"]) if row["approval_id"] else None
        if asked is None or asked["detail"].get("graph_hash") != row["graph_hash"]:
            return "denied"
        return asked["status"] if asked["status"] in ("approved", "pending") else "denied"

    def start(self, graph: dict[str, Any], *, approve: str | None = None, spec: str = "") -> str:
        """Validate, check the approval, create the goal and run it to a stopping point; returns the goal id."""
        validated, base_sha = self._check_graph(graph)
        self._check_hash(validated, approve)
        goal = g.new_goal_id(self.clock())
        with contextlib.ExitStack() as lease:
            with contextlib.ExitStack() as init:
                with _defer_sigterm():  # Make the new goal resumable before handling SIGTERM.
                    self._create(goal, validated, base_sha, spec, mode="cli_flag")
                    fence = lease.enter_context(self._lease(goal))
                    ctx = init.enter_context(self._initialize(fence, validated, base_sha))
                self._baseline(ctx, base_sha)
            self._run(fence)
        self.follow(goal)
        return goal

    def _begin(self, fence: g.Fence, row: dict[str, Any]) -> None:
        """Start an approved goal that has no nodes yet, also after an earlier start that died or failed."""
        if (answer := self.answer(row)) != "approved":
            raise StartRefused(f"goal {fence.goal}: its graph is not approved ({answer})")
        try:
            validated = validate_graph(row["graph"], self.settings)  # the configuration may have changed since
            if validated.graph_hash != row["graph_hash"]:
                raise StartRefused(f"goal {fence.goal}: its graph is not the one that was approved")
            self._clear_start(fence.goal, row["base_sha"])
        except (g.FenceLost, gitops.SandboxQuarantineError):
            raise
        except Exception as exc:  # a person approved this goal, and may not see this process
            self._halt(fence, f"error:{type(exc).__name__}: {exc}"[:200], phase=g.HALTED)
            raise
        with self._initialize(fence, validated, row["base_sha"], keep=True):
            pass

    def _clear_start(self, goal: str, base_sha: str) -> None:
        """Remove the worktree and branch of a start that died. No work was done there, so a branch that moved is
        not the harness's."""
        root = gitops._root(self.settings)
        worktree, branch = integrate.integration_names(self.settings, goal)
        mine = gitops.branch_exists(root, branch)
        if mine and gitops.git("rev-parse", f"refs/heads/{branch}", cwd=root) != base_sha:
            raise StartRefused(f"goal {goal}: branch {branch} exists and is not at {base_sha[:12]}")
        if gitops.path_occupied(worktree):
            gitops.remove_worktree(self.settings, worktree, None, delete_branch=False, force=True)
        if mine:
            gitops.git("branch", "-D", branch, cwd=root)

    @contextlib.contextmanager
    def _initialize(self, fence: g.Fence, validated: ValidatedGraph, base_sha: str, *,
                    keep: bool = False) -> Iterator[integrate.Context]:
        """The goal's worktree, branch and nodes. A failure removes them, and the goal too unless ``keep``."""
        settings = self.settings
        root = gitops._root(settings)
        wt_path, branch = integrate.integration_names(settings, fence.goal)
        # Only names free before creation belong to this start, even if creation failed partway.
        owned_path = None if gitops.path_occupied(wt_path) else wt_path
        owned_branch = None if gitops.branch_exists(root, branch) else branch
        try:
            self._alive(fence)
            worktree, _base, branch = gitops.create_worktree(settings, fence.goal, base_sha, branch=branch)
            ctx = self._context(fence, worktree, branch)
            with self.store.transaction(fence) as tx:
                self._add_nodes(tx, validated, base_sha)
                # What ``ah ship`` compares with before anything starts in this worktree again.
                tx.set_goal(delivery={"agent_config": gitops.agent_config_fingerprint(worktree)},
                            approved_hash=validated.graph_hash)
                tx.set_phase(g.RUN)
            self._alive(fence)
            yield ctx
        except (g.FenceLost, KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            quarantined = isinstance(exc, gitops.SandboxQuarantineError)
            if quarantined and self.store.goal(fence.goal)["phase"] == g.RUN:
                raise  # the baseline's: the goal is parked and goes on after the release
            self._alive(fence)
            self._abandon(fence, owned_path, owned_branch, f"error:{type(exc).__name__}: {exc}"[:200] if keep else "")
            if quarantined:
                raise gitops.SandboxQuarantineError(f"{wt_path}: {exc}") from exc
            raise

    def _baseline(self, ctx: integrate.Context, base_sha: str) -> None:
        if any(get_backend(node["backend"]).commits for node in self.store.nodes(ctx.goal)):
            baseline = integrate.goal_baseline(self.settings, ctx.worktree, base_sha, ctx.log_dir, ctx=ctx)
        else:  # nothing will be merged, so no test runs
            baseline = {"base_sha": base_sha, "outcome": "skipped", "failing": []}
        self._alive(ctx.fence)
        with self.store.transaction(ctx.fence) as tx:
            tx.set_goal(baseline=baseline)

    def _abandon(self, fence: g.Fence, worktree: Path | None, branch: str | None, halted: str) -> None:
        """Best effort: remove the worktree and branch this start created (when it did) and the goal row, which stays
        with the reason ``halted`` when there is one."""
        with self.store.transaction(fence) as tx:
            if halted:
                tx.set_phase(g.HALTED, halted)
            else:
                tx.discard_goal()
        if halted:
            self._tell(fence.goal)
        root = gitops._root(self.settings)
        if worktree is not None and gitops.path_occupied(worktree):
            with contextlib.suppress(Exception):
                gitops.remove_worktree(self.settings, worktree, None, delete_branch=False, force=True)
        if branch is not None and gitops.branch_exists(root, branch):
            with contextlib.suppress(Exception):
                if worktree is not None:
                    gitops.check_quarantine(worktree)
                gitops.git("branch", "-D", branch, cwd=root)

    def resumable(self, goal: str | None) -> bool:
        """True when the goal row exists in a phase ``resume`` accepts (a halted goal, for one)."""
        if goal is None:
            return False
        try:
            row = self.store.goal(goal)
        except Exception:  # a broken store is not resumable news
            return False
        return row is not None and row["phase"] in g.RESUMABLE

    def check_resumable(self, goal: str) -> dict[str, Any]:
        """The goal row, or ``StartRefused`` when there is no such goal or its phase cannot resume."""
        row = self.store.goal(goal)
        if row is None:
            raise StartRefused(f"no goal {goal!r}")
        if row["phase"] not in g.RESUMABLE:
            raise StartRefused(f"goal {goal} is {row['phase']}; only {', '.join(sorted(g.RESUMABLE))} can resume")
        return row

    def due(self) -> list[str]:
        """Goals that can go on without a person and that no process has.

        One that was stopped gave up its lease and waits for ``ah goal resume``, also when that was before its first
        task. An expired lease was left by a runner that died. A cancel request that is still there was not applied by
        whoever had the goal or asked."""
        now, found = self.store.clock(), []
        for row in self.store.unfinished():
            held = row["lease_owner"] is not None and row["lease_until"] is not None
            if held and row["lease_until"] > now or row["phase"] == g.HALTED:
                continue
            if row["cancel_requested"] is not None:
                ready = True
            elif row["phase"] == g.APPROVE:
                ready = self.answer(row) != "pending" and (held or not row["lease_token"])
            elif row["phase"] == g.PARKED:
                ready = row["wake_at"] <= now
            else:
                ready = held
            if ready:
                found.append(row["id"])
        return found

    def resume(self, goal: str, announce: Callable[[], None] | None = None, *, wait: bool = False) -> str:
        """Claim a released or expired lease and continue.

        A node whose attempt finished (``ready``) and was being merged resumes into integration: the merge
        runs again, idempotent by its key, with no new model call. An attempt that was still running is
        discarded and re-run as attempt N+1, unless its run had ended: then its result counts. A parked attempt
        goes on from its checkpoint, also before its ``wake_at``. ``announce`` is called once the lease is held.
        ``wait``: nobody watches. Stay for as long as the quota takes, not only ``park_hold`` seconds, claim the goal
        again when its lease ran out (the machine slept), and leave a refusal in the notifications.
        """
        self._background = wait
        tries, since = 0, self.store.progressed(goal)
        while True:
            try:
                self._go_on(goal, announce)
                self.follow(goal, wait=wait)
                return goal
            except Exception as exc:
                if isinstance(exc, g.FenceLost):
                    if (now := self.store.progressed(goal)) > since:
                        tries, since = 0, now
                    tries += 1
                    if wait and tries < WAKES and goal in self.due():
                        continue
                if wait and goal in self.due():  # no process has it and nothing has told
                    reason = hostexec.reason_text(exc)
                    self.events.notify("outcome", f"goal {goal} did not go on",
                                       f"{reason}\nNext: ah goal resume {goal}", session=f"goal:{goal}",
                                       ref=f"refused:{goal}:{reason}"[:300], once=True)
                raise

    def _go_on(self, goal: str, announce: Callable[[], None] | None = None) -> None:
        row = self.check_resumable(goal)
        if row["cancel_requested"] is None:
            if row["phase"] == g.APPROVE and (answer := self.answer(row)) != "approved":
                if answer == "denied":
                    self.cancel(goal)
                    raise StartRefused(f"goal {goal}: its graph was not approved")
                raise StartRefused(f"goal {goal} waits for approval: ah approve {row['approval_id']}")
            self._check_quarantine(goal)
        self._check_options()
        try:
            with self._lease(goal) as fence:
                row = self.check_resumable(goal)
                self._stop_stale_processes(fence)
                self._alive(fence)
                if announce is not None:
                    announce()
                self._check_quarantine(goal)  # The last owner could start a test until the claim.
                if not self.store.nodes(goal):
                    self._begin(fence, row)
                elif row["phase"] in (g.HALTED, g.PARKED):
                    self._alive(fence)
                    with self.store.transaction(fence) as tx:
                        tx.set_goal(wake_at=None)
                        tx.set_phase(g.RUN)
                self._run(fence)
        except g.LeaseHeld as exc:
            raise StartRefused(str(exc)) from exc

    def follow(self, goal: str, *, wait: bool = False) -> None:
        """Wait for the quota of a parked goal and go on, for at most ``park_hold`` seconds in this process (``wait``:
        without a limit).

        The lease is free meanwhile: a cancel or another ``ah goal resume`` takes the goal at once, and the wait does
        not count as run time.
        """
        hold = float("inf") if wait else float(budget.option(self.settings, "park_hold"))
        while (row := self.store.goal(goal)) is not None and row["phase"] == g.PARKED:
            since, wake_at = self.clock(), row["wake_at"]
            if wake_at - since > hold:
                return
            while (left := wake_at - self.clock()) > 0 and row["cancel_requested"] is None:
                self.sleep(min(1.0, left))
                row = self.store.goal(goal)
                if (row is None or row["phase"] != g.PARKED or row["lease_owner"] is not None
                        or row["wake_at"] != wake_at):
                    return  # another process has it
            hold -= self.clock() - since
            try:
                self._go_on(goal)
            except StartRefused:
                if goal in self.due():  # nobody has it: it was refused for a reason
                    raise
                return

    def cancel(self, goal: str) -> bool:
        if not self.store.request_cancel(goal):
            row = self.store.goal(goal)
            raise StartRefused(f"goal {goal} is {row['phase']}" if row else f"no goal {goal!r}")
        deadline = time.monotonic() + 30
        while (remaining := deadline - time.monotonic()) > 0:
            row = self.store.goal(goal)
            if row is None:
                return False
            until = row["lease_until"]
            live = row["lease_owner"] is not None and until is not None and until > self.store.clock()
            if not live and row["phase"] in g.GOAL_TERMINAL:
                break
            if not live:
                try:
                    with self._lease(goal) as fence:
                        self._stop_stale_processes(fence)
                        self._alive(fence)
                except (g.LeaseHeld, g.FenceLost):
                    pass
                else:
                    break
            time.sleep(min(0.1, remaining))
        row = self.store.goal(goal)
        return row is not None and row["phase"] == g.GOAL_CANCELLED

    def _stop_stale_processes(self, fence: g.Fence) -> None:
        for node in self.store.nodes(fence.goal):
            pid, start = node["pid"], node["pid_start"]
            if node["status"] != g.RUNNING or not start or not pid or pid <= 1 or node["pgid"] != pid:
                continue
            self.store.check(fence)
            try:
                current_start = quarantine.process_start(pid)
            except OSError:
                continue
            # macOS refuses a signal to a group that has only zombies left.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                if current_start != start or os.getpgid(pid) != pid:
                    continue
                os.killpg(pid, signal.SIGTERM)
                deadline = time.monotonic() + 5
                while (remaining := deadline - time.monotonic()) > 0:
                    os.killpg(pid, 0)
                    time.sleep(min(0.1, remaining))
                self.store.check(fence)
                if quarantine.process_start(pid) in (start, None):
                    os.killpg(pid, signal.SIGKILL)

    def _check_quarantine(self, goal: str) -> None:
        gitops.check_quarantine(integrate.integration_names(self.settings, goal)[0])
        for attempt in self.store.attempts(goal):
            name = g.attempt_name(goal, attempt["node"], attempt["n"])
            worktree, _branch = gitops.worktree_names(self.settings, name)
            gitops.check_quarantine(worktree)
            for sample in worktree.parent.glob(f"base-{name}-*"):
                gitops.check_quarantine(sample / "wt")

    def _recover_interrupted(self, fence: g.Fence) -> str | None:
        """Settle what a dead runner left; returns a goal halt status, if any."""
        for node in self.store.nodes(fence.goal):
            if node["status"] not in (g.RUNNING, g.VERIFYING, g.MERGING):
                continue
            attempt = self.store.attempt(fence.goal, node["id"], node["attempt"])
            if (node["status"] == g.MERGING and attempt is not None and attempt["status"] == "ready"
                    and attempt["head_sha"]):
                continue  # the attempt is complete: only the merge has to run again
            if attempt is not None and attempt["status"] == g.RUNNING:
                outcome = get_backend(node["backend"]).reconcile(self.settings, node, attempt)
                if outcome is not None:  # the run ended and only its result was not recorded
                    if halt := self._settle(fence, node["id"], attempt["n"], outcome):
                        return halt
                    continue
            self._discard(fence, node, attempt)
        return None

    def _discard(self, fence: g.Fence, node: dict[str, Any], attempt: dict[str, Any] | None, reason: str = "") -> None:
        """Give up an attempt: its worktree goes, its branch stays, and the node starts again as attempt N+1."""
        self._alive(fence)
        if attempt is not None:
            get_backend(node["backend"]).cleanup(self.settings, node, attempt)
        name = g.attempt_name(fence.goal, node["id"], node["attempt"])
        self._alive(fence)
        with self.store.transaction(fence) as tx:
            tx.record_effect(f"discard:{name}", "done", node=node["id"], kind="discard")
            if attempt is not None and attempt["status"] in (g.RUNNING, g.QUOTA_PARKED):
                self._close_attempt(tx, attempt, self._uncounted(attempt), status="discarded")
            tx.set_node(node["id"], g.PENDING, **({"result": {"reason": reason[:500]}} if reason else {}))

    def _uncounted(self, attempt: dict[str, Any]) -> dict[str, int]:
        """What an open attempt spent that its goal does not know yet: a parked one was counted when it parked."""
        if attempt["status"] != g.RUNNING:
            return budget.empty_usage()
        return _recorded_calls(self.settings.state_dir / "runs"
                               / g.attempt_name(attempt["goal"], attempt["node"], attempt["n"]))

    @staticmethod
    def _close_attempt(tx: g.Tx, attempt: dict[str, Any], spent: dict[str, int], *, status: str,
                       head_sha: str | None = None, outcome: dict[str, Any] | None = None) -> None:
        """Record how an attempt ended and count what it spent since it last started, in the goal and in the attempt."""
        tx.set_goal(usage=budget.add_usage(tx.goal()["usage"], spent))
        tx.finish_attempt(attempt["node"], attempt["n"], status=status, head_sha=head_sha, outcome=outcome or {},
                          usage=budget.add_usage(attempt["usage"], spent))

    def _ttl(self) -> float:
        return float(budget.option(self.settings, "lease_seconds"))

    def _check_options(self) -> None:
        """The heartbeat must renew the lease well before it expires, or the runner would lose it while working."""
        try:
            lease = float(budget.option(self.settings, "lease_seconds"))
            beat = float(budget.option(self.settings, "heartbeat_seconds"))
            float(budget.option(self.settings, "park_hold"))
        except (TypeError, ValueError) as exc:
            raise StartRefused("[supervisor] lease_seconds, heartbeat_seconds and park_hold must be numbers") from exc
        if not 0 < beat < lease:
            raise StartRefused(f"[supervisor] heartbeat_seconds ({beat:g}) must be positive and less than "
                               f"lease_seconds ({lease:g})")

    def _context(self, fence: g.Fence, worktree: Any = None, branch: str | None = None) -> integrate.Context:
        names = integrate.integration_names(self.settings, fence.goal)
        return integrate.Context(
            settings=self.settings, store=self.store, fence=fence, goal=fence.goal, worktree=worktree or names[0],
            branch=branch or names[1], run=integrate.GoalRun.new(self.settings, f"{fence.goal}.supervisor"),
            cancel=self._cancel)

    def _add_nodes(self, tx: g.Tx, validated: ValidatedGraph, base_sha: str) -> None:
        contract = validated.graph.get("contract", "")
        for position, node in enumerate(validated.nodes):
            spec = {key: node[key] for key in ("task", "done_when", "inputs", "verify", "size")}
            spec["contract"] = contract
            tx.add_node(node["id"], idx=position, kind=node["kind"], backend=node["backend"], role=node["role"],
                        spec=spec, params=node["params"],
                        idem=g.idem_key(node["kind"], node["backend"], node["role"], node["task"], node["done_when"],
                                        node["params"], base_sha))
        for src, dst in validated.dep_edges:
            tx.add_edge(src, dst, "dep")
        for src, dst in validated.overlap_edges:
            tx.add_edge(src, dst, "overlap")

    # --- the run ------------------------------------------------------------------------

    @contextlib.contextmanager
    def _lease(self, goal: str) -> Iterator[g.Fence]:
        self._cancel = g.GoalCancellation()
        fence = None
        stop = threading.Event()
        beat, release = None, True
        try:
            with _defer_sigterm():
                fence = self.store.claim(goal, self.owner, self._ttl())
            beat = threading.Thread(target=self._heartbeat, args=(fence, stop), daemon=True)
            beat.start()
            try:
                try:
                    yield fence
                except g.FenceLost:
                    if self._cancel.lease_lost:
                        raise
                    self._refresh_cancel(fence)
                    if self._cancel.lease_lost or not self._cancel.requested:
                        raise
                    self._cancel_goal(fence)
            except gitops.SandboxQuarantineError as exc:
                if self.store.goal(fence.goal) is None:
                    raise
                self._park_quarantine(fence, exc)
        except SystemExit:
            # SIGTERM. In the background that is a logout or a shutdown, not a person who stops the goal: the lease is
            # left to run out, like that of a process that died.
            release = not self._background
            raise
        finally:
            stop.set()
            try:
                if beat is not None and beat.ident is not None:
                    beat.join()
            finally:
                if fence is not None and release:
                    with contextlib.suppress(Exception), _defer_sigterm():
                        self.store.release(fence)

    def _cancel_goal(self, fence: g.Fence) -> None:
        goal = fence.goal
        row = self.store.goal(goal)
        if row["phase"] in g.GOAL_TERMINAL:
            return
        self._check_quarantine(goal)
        nodes = self.store.nodes(goal)
        if row["phase"] == g.INTEGRATE or any(node["status"] == g.MERGING for node in nodes):
            try:
                integrate.recover(self._context(fence))
            except gitops.SandboxQuarantineError:
                raise
            except (gitops.GitError, integrate.NeedsHuman, OSError):
                pass
        attempts = self.store.attempts(goal)
        with self.store.transaction(fence, after_cancel=True) as tx:
            for attempt in attempts:
                if attempt["status"] in (g.RUNNING, g.QUOTA_PARKED):
                    self._close_attempt(tx, attempt, self._uncounted(attempt), status=g.CANCELLED,
                                        head_sha=attempt["head_sha"])
            for node in nodes:
                if node["status"] not in g.TERMINAL:
                    tx.set_node(node["id"], g.CANCELLED, ended=tx.now)
            tx.set_phase(g.GOAL_CANCELLED, "cancelled by request")
        self.events.expire(f"goal:{goal}", approval.ACTION)

    def _run(self, fence: g.Fence) -> None:
        try:
            row = self.store.goal(fence.goal)
            if not row["baseline"]:
                self._alive(fence)
                ctx = self._context(fence)
                integrate.recover(ctx)
                self._baseline(ctx, row["base_sha"])
            self._drive(fence)
        except g.FenceLost:
            raise  # no longer the owner: write nothing
        except integrate.NeedsHuman as exc:
            self._halt(fence, f"needs_human:{exc}"[:200])
        except gitops.SandboxQuarantineError:
            raise
        except gitops.GitTamperError as exc:
            # The integration worktree (or an attempt's) has a ``.git`` that git did not write: nothing more is
            # merged from it. The goal stops for a person with the reason; it is not ``ready``.
            self._halt(fence, f"blocked:worktree_tampered: {exc}"[:200])
        except Exception as exc:
            # An unexpected error is not a verdict on the goal: park it in a phase ``resume`` accepts, where
            # the next run reconciles the integration branch and the node states.
            with contextlib.suppress(g.IllegalTransition):
                self._halt(fence, f"error:{type(exc).__name__}: {exc}"[:200], phase=g.HALTED)
            raise

    def _heartbeat(self, fence: g.Fence, stop: threading.Event) -> None:
        try:
            interval = float(budget.option(self.settings, "heartbeat_seconds"))
            renew_at = time.monotonic() + interval
            while not stop.wait(min(1, max(0, renew_at - time.monotonic()))):
                self._refresh_cancel(fence)
                if self._cancel.lease_lost:
                    return
                if time.monotonic() >= renew_at:
                    if not self._beat(fence):
                        return
                    renew_at = time.monotonic() + interval
        except Exception:
            self._cancel.lease_lost = True

    def _beat(self, fence: g.Fence) -> bool:
        try:
            self.store.renew(fence, self._ttl())
        except Exception:  # a lost fence, but also a locked or broken database: the lease is no longer renewed
            self._cancel.lease_lost = True
            return False
        return True

    def _refresh_cancel(self, fence: g.Fence) -> None:
        row = self.store.goal(fence.goal)
        if (row is None or row["lease_owner"] != fence.owner or row["lease_token"] != fence.token
                or row["lease_until"] is None or row["lease_until"] <= self.store.clock()):
            self._cancel.lease_lost = True
        elif row["cancel_requested"] is not None:
            self._cancel.requested = True

    def _alive(self, fence: g.Fence) -> None:
        self._refresh_cancel(fence)
        if self._cancel.lease_lost:
            raise g.LeaseLost(f"goal {fence.goal}: lease lost")
        if self._cancel.requested:
            raise g.CallCancelled(f"goal {fence.goal}: cancelled by request")

    def _halt(self, fence: g.Fence, status: str, phase: str = g.GOAL_NEEDS_HUMAN) -> None:
        self._alive(fence)
        with self.store.transaction(fence) as tx:
            tx.set_phase(phase, status)
        self._tell(fence.goal)

    def _tell(self, goal: str) -> None:
        """Put the end of a goal, or a stop that needs a person, where ``ah notifications`` and ``ah serve`` find it."""
        row = self.store.goal(goal)
        done = "ship" if row["verified_head"] != row["base_sha"] else "goal report"
        then = {g.READY: done, g.PARTIAL: done, g.HALTED: "goal resume"}.get(row["phase"], "goal status")
        self.events.notify("outcome", f"goal {goal}: {row['phase']}",
                           f"{redact.clip(row['spec'], 200).strip()}\n{row['status']}\nNext: ah {then} {goal}",
                           session=f"goal:{goal}", ref=goal)

    def _park_quarantine(self, fence: g.Fence, exc: gitops.SandboxQuarantineError) -> None:
        if self._cancel.lease_lost:
            raise g.LeaseLost(f"goal {fence.goal}: lease lost")
        with self.store.transaction(fence, after_cancel=True) as tx:
            tx.set_phase(g.HALTED, f"blocked:sandbox_quarantine: {exc}")
        self._tell(fence.goal)

    def _ready(self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, Any] | None:
        by_id = {node["id"]: node for node in nodes}
        for node in nodes:
            if node["status"] != g.PENDING:
                continue
            if all(by_id[src]["status"] == g.DONE for src in _sources(edges, node["id"])):
                return node
        return None

    def _skip_unreachable(self, fence: g.Fence) -> None:
        """A node whose dependency can never finish (and has no replacement) is skipped."""
        while True:
            nodes = self.store.nodes(fence.goal)
            edges = self.store.edges(fence.goal)
            by_id = {node["id"]: node for node in nodes}
            for node in nodes:
                if node["status"] != g.PENDING:
                    continue
                dead = [src for src in _sources(edges, node["id"]) if by_id[src]["status"] in g.UNFINISHABLE]
                if dead:
                    with self.store.transaction(fence) as tx:
                        tx.set_node(node["id"], g.SKIPPED, expect=g.PENDING,
                                    result={"reason": f"dependency {dead[0]} is {by_id[dead[0]]['status']}"},
                                    ended=tx.now)
                    break
            else:
                return

    def _drive(self, fence: g.Fence) -> None:
        self._alive(fence)
        ctx = self._context(fence)
        halt = self._recover_interrupted(fence)
        while not halt:
            self._alive(fence)
            integrate.recover(ctx)
            self._skip_unreachable(fence)
            nodes = self.store.nodes(fence.goal)
            # A finished attempt is merged first, then a parked one goes on, then new work starts.
            node = next((node for status in (g.MERGING, g.QUOTA_PARKED) for node in nodes if node["status"] == status),
                        None) or self._ready(nodes, self.store.edges(fence.goal))
            if node is None:
                self._finish(fence, ctx)
                return
            halt = (self._integrate if node["status"] == g.MERGING else self._dispatch)(fence, ctx, node)
            if self.store.goal(fence.goal)["phase"] == g.PARKED:
                return
        self._halt(fence, halt)

    # --- one node -------------------------------------------------------------------------

    def _base_for(self, fence: g.Fence, node: dict[str, Any], verified: str) -> str:
        """The commit an attempt branches from: ``verified_head``, or a fix node's base containing its child."""
        if node["kind"] != "fix":
            return verified
        root = gitops._root(self.settings)
        base = node["params"].get("fix_base_sha")
        if not base or not gitops.is_ancestor(root, verified, base):
            # Another node merged since the fix base was built: rebuild it on the new verified head.
            base = integrate.prepare_fix_base(self.settings, self.store, fence, node)
        return base

    def _check_dependency_merges(self, fence: g.Fence, node: dict[str, Any], base: str) -> None:
        root = gitops._root(self.settings)
        for edge in self.store.edges(fence.goal):
            if edge["dst"] != node["id"] or edge["kind"] not in ("dep", "overlap"):
                continue
            effect = self.store.effect(f"merge:{fence.goal}.{edge['src']}")
            if effect is None or effect["state"] not in ("verified", "done") or not gitops.is_ancestor(
                    root, effect["sha"], base):
                raise integrate.NeedsHuman(f"dependency {edge['src']} is not merged into the base of {node['id']}")

    def _set_node(self, fence: g.Fence, node_id: str, status: str, reason: str = "") -> None:
        fields = {"result": {"reason": reason[:500]}} if reason else {}
        with self.store.transaction(fence) as tx:
            tx.set_node(node_id, status, ended=tx.now, **fields)

    def _dispatch(self, fence: g.Fence, ctx: integrate.Context, node: dict[str, Any]) -> str | None:
        """Run one attempt of a node: a new one, or the parked one from its checkpoint. Returns a halt status."""
        settings, store = self.settings, self.store
        backend = get_backend(node["backend"])
        max_attempts = int(budget.option(settings, "max_attempts"))
        node_id = node["id"]
        self._alive(fence)
        goal = store.goal(fence.goal)
        limit = budget.goal_limits(settings, goal)  # what the goal was approved with, not today's settings
        parked = store.attempt(fence.goal, node_id, node["attempt"]) if node["status"] == g.QUOTA_PARKED else None
        if parked and (refusal := backend.resume_refusal(settings, node, parked)):
            self._discard(fence, node, parked, f"attempt {parked['n']} cannot go on: {refusal}")
            return None
        n = parked["n"] if parked else node["attempt"] + 1
        if n > max_attempts:
            self._set_node(fence, node_id, g.FAILED, f"{max_attempts} attempts used")
            return None
        # The rounds of a parked attempt were admitted when it started; only its tokens and the time are checked again.
        admitted = dict(goal["usage"])
        for calls in ("executor_calls", "reviewer_calls") if parked else ():
            admitted[calls] -= parked["usage"][calls]
        stopped = budget.exhausted(limit, admitted, elapsed=budget.elapsed(goal, self.clock()))
        if stopped:
            with store.transaction(fence) as tx:
                if parked:
                    self._close_attempt(tx, parked, budget.empty_usage(), status="budget_stopped",
                                        head_sha=parked["head_sha"], outcome=parked["outcome"])
                tx.set_node(node_id, g.BUDGET_STOPPED, ended=tx.now, result={"reason": f"budget limit {stopped}"})
            return f"budget:{stopped}"
        if parked:
            base_sha = parked["base_sha"]
        else:
            try:
                base_ref = self._base_for(fence, node, goal["verified_head"])
            except gitops.GitError as exc:  # the fix base no longer merges cleanly with what has been verified since
                self._set_node(fence, node_id, g.NEEDS_HUMAN, f"cannot rebuild the fix base: {exc}")
                return f"fix_base_failed:{node_id}"
            self._check_dependency_merges(fence, node, base_ref)
            base_sha = gitops.git("rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}",
                                  cwd=gitops._root(settings))
        name = g.attempt_name(fence.goal, node_id, n)
        prefix = str(settings.section("git").get("branch_prefix", "harness/"))
        run = pipeline.Run.new(settings, name)
        with store.transaction(fence) as tx:
            tx.set_node(node_id, g.RUNNING, expect=node["status"], pid=None, pgid=None, pid_start=None, result={})
            if parked:
                run.reopen()  # with the attempt, and only as the owner: who closes it counts what the run says
                tx.resume_attempt(node_id, n)
            else:
                tx.begin_attempt(node_id, n, base_sha=base_sha, branch=f"{prefix}{name}" if backend.commits else "")
        fallback = settings.section("supervisor").get("fallback") or {}
        given = self._given(fence.goal, node_id)
        try:
            try:
                outcome = backend.run(
                    settings, node, run=run, given=given,
                    plan=backend.plan(settings, node, goal["graph"].get("contract", ""), given),
                    max_rounds=budget.round_cap(limit, admitted, int(budget.option(settings, "node_rounds"))),
                    base_ref=base_sha, on_child=lambda pid: self._record_pid(fence, node_id, pid),
                    token_cap=budget.token_cap(limit, goal["usage"]),
                    baseline_ref=goal["verified_head"] if node["kind"] == "fix" else None, cancel=ctx.cancel,
                    resume=parked is not None,
                    allow_fallback=fallback.get("code" if backend.commits else "read") != "park")
            except (QuotaExhausted, BudgetExhausted) as exc:
                self._alive(fence)
                self._park(fence, node_id, n, exc, run, backend.checkpoint(settings, node, run))
                return None
        except g.FenceLost:
            raise  # no longer the owner: write nothing
        except gitops.SandboxQuarantineError as exc:
            with contextlib.suppress(g.CallCancelled):
                self._end_attempt(fence, node_id, n, exc, run, "blocked",
                                  g.PENDING if n < max_attempts else g.FAILED, str(exc))
            raise
        except gitops.GitTamperError as exc:
            # The attempt's worktree no longer has the ``.git`` git wrote: blocked, never retried on its own and
            # never merged. The goal halts for a person (``resume`` runs the node again in a new worktree).
            self._end_attempt(fence, node_id, n, exc, run, "blocked", g.ENV_BLOCKED,
                              f"worktree git directory changed: {exc}")
            return f"blocked:worktree_tampered:{node_id}"
        except Exception as exc:
            # An unexpected error is not a verdict on the node: close the attempt, give the node back to
            # ``pending`` while attempts remain (``resume`` runs the next one) and let ``_run`` park the goal.
            self._end_attempt(fence, node_id, n, exc, run, "failed", g.PENDING if n < max_attempts else g.FAILED,
                              f"attempt {n} raised {type(exc).__name__}: {exc}")
            raise
        return self._settle(fence, node_id, n, outcome)

    def _given(self, goal: str, node_id: str) -> dict[str, dict[str, Any]]:
        """The reports of the nodes that ``node_id`` depends on, by node id."""
        nodes = {node["id"]: node for node in self.store.nodes(goal)}
        sources = [nodes[edge["src"]] for edge in self.store.edges(goal)
                   if edge["dst"] == node_id and edge["kind"] == "dep"]
        return {node["id"]: node["result"] for node in sources if node["result"].get("claims")}

    def _settle(self, fence: g.Fence, node_id: str, n: int, outcome: pipeline.ExecOutcome) -> str | None:
        """Record the outcome of an attempt and move its node on, in one step; returns a goal halt status, if any."""
        max_attempts = int(budget.option(self.settings, "max_attempts"))
        summary = f"attempt {n}: {outcome.status}; tests {outcome.tests_status}"
        self._alive(fence)
        with self.store.transaction(fence) as tx:
            self._close_attempt(
                tx, tx.attempt(node_id, n), {key: getattr(outcome, key) for key in budget.empty_usage()},
                status=outcome.status, head_sha=outcome.head,
                outcome={"status": outcome.status, "tests": outcome.tests_status, "rounds": outcome.rounds,
                         "open_issues": len(outcome.open_issues), "switches": outcome.switches})
            if outcome.status == "ready":
                tx.set_node(node_id, g.VERIFYING, expect=g.RUNNING, result=outcome.report or {})
                tx.set_node(node_id, g.MERGING, expect=g.VERIFYING)
                tx.set_phase(g.INTEGRATE)
                return None
            if outcome.status == "blocked":  # the environment cannot run the tests: no retry, no fix round
                status = g.ENV_BLOCKED
            elif outcome.status == "budget_stopped":
                status = g.BUDGET_STOPPED
            elif n >= max_attempts:
                status, summary = g.FAILED, f"{summary}; {max_attempts} attempts used"
            else:
                status = g.PENDING
            ended = {} if status == g.PENDING else {"ended": tx.now}
            tx.set_node(node_id, status, expect=g.RUNNING, result={"reason": summary}, **ended)
        return "budget:max_tokens" if status == g.BUDGET_STOPPED else None

    def _park(self, fence: g.Fence, node_id: str, n: int, exc: QuotaExhausted | BudgetExhausted, run: pipeline.Run,
              head: str) -> None:
        """The quota is empty and the work is saved at ``head``: the goal sleeps until the quota can be back."""
        quota = isinstance(exc, QuotaExhausted)
        reason = f"quota exhausted: {exc}" if quota else f"role budget: {exc}"
        self._alive(fence)
        with self.store.transaction(fence) as tx:
            attempt = tx.attempt(node_id, n)
            parks = attempt["outcome"].get("parks", 0) + 1
            wake_at = max(tx.now + 60, exc.retry_at or tx.now + min(60 * 2 ** (parks - 1), 1800))
            if head:
                tx.record_effect(f"checkpoint:{run.id}.{head[:12]}", "done", node=node_id, kind="checkpoint", sha=head)
            self._close_attempt(tx, attempt, _recorded_calls(run.dir), status=g.QUOTA_PARKED, head_sha=head or None,
                                outcome={"parks": parks, "error": f"{type(exc).__name__}: {exc}"[:300]})
            tx.set_node(node_id, g.QUOTA_PARKED, expect=g.RUNNING, result={"reason": reason[:500]})
            tx.set_goal(wake_at=wake_at)
            tx.set_phase(g.PARKED, "quota_exhausted" if quota else "budget:role")
        run.log(f"parked until {time.strftime('%Y-%m-%d %H:%M', time.localtime(wake_at))}: {reason}")

    def _integrate(self, fence: g.Fence, ctx: integrate.Context, node: dict[str, Any]) -> str | None:
        """Merge the node's latest attempt; returns a goal halt status, if any."""
        store = self.store
        with store.transaction(fence) as tx:
            tx.set_phase(g.INTEGRATE)
        attempt = store.attempt(fence.goal, node["id"], node["attempt"])
        result = get_backend(node["backend"]).integrate(ctx, node, attempt)
        self._alive(fence)
        if result.status == "halt":
            return result.goal_status
        with store.transaction(fence) as tx:
            tx.set_phase(g.RUN)
        return None

    def _end_attempt(self, fence: g.Fence, node_id: str, n: int, exc: BaseException, run: pipeline.Run,
                     attempt_status: str, node_status: str, reason: str) -> None:
        """An attempt ended by an exception: close it, count what it spent, set the node.

        ``execute`` records its calls after each one, so call and round limits do not undercount an attempt that
        did not return.
        """
        self._alive(fence)
        with self.store.transaction(fence) as tx:
            self._close_attempt(tx, tx.attempt(node_id, n), _recorded_calls(run.dir), status=attempt_status,
                                outcome={"error": f"{type(exc).__name__}: {exc}"[:300]})
            ended = {} if node_status == g.PENDING else {"ended": tx.now}
            tx.set_node(node_id, node_status, expect=g.RUNNING, result={"reason": reason[:500]}, **ended)

    def _record_pid(self, fence: g.Fence, node_id: str, pid: int) -> None:
        self._alive(fence)
        start = None
        with contextlib.suppress(OSError):
            start = quarantine.process_start(pid)
        with self.store.transaction(fence) as tx:
            tx.set_node(node_id, pid=pid, pgid=pid, pid_start=start)

    # --- the end of a goal ------------------------------------------------------------------

    def _finish(self, fence: g.Fence, ctx: integrate.Context) -> None:
        nodes = self.store.nodes(fence.goal)
        replaced = {node["replaces"] for node in nodes if node["replaces"] and node["status"] == g.DONE}
        unresolved = [node for node in nodes if node["status"] != g.DONE and node["id"] not in replaced]
        with self.store.transaction(fence) as tx:
            tx.set_phase(g.FINAL_VERIFY)
        done = [node for node in nodes if node["status"] == g.DONE]
        if not done:
            self._end(fence, g.GOAL_FAILED, "no node was merged")
            return
        reasons = [f"{node['id']}:{node['status']}" for node in unresolved]
        good = "reports only, nothing was changed"
        if any(get_backend(node["backend"]).commits for node in done):
            good = "final tests passed"
            outcome, summary = integrate.final_verify(ctx)
            changed = self._changed_tests(fence.goal, ctx.worktree)
            self._alive(fence)
            with self.store.transaction(fence) as tx:
                tx.set_goal(delivery={**tx.goal()["delivery"], "tests_status": outcome.replace("_", " "),
                                      "tests_summary": summary, "changed_tests": changed})
            if outcome != "passed":
                reasons.append(f"final_tests:{outcome}")
            if unaccepted := sum(not item["accepted"] for item in changed):
                reasons.append(f"tests_changed:{unaccepted}")
        if any(node["status"] == g.NEEDS_HUMAN for node in unresolved):
            self._end(fence, g.GOAL_NEEDS_HUMAN, "; ".join(reasons))
        elif reasons:
            self._end(fence, g.PARTIAL, "; ".join(reasons))
        else:
            self._end(fence, g.READY, good)

    def _end(self, fence: g.Fence, phase: str, status: str) -> None:
        with self.store.transaction(fence) as tx:
            tx.set_phase(phase, status)
        self._tell(fence.goal)

    def _changed_tests(self, goal: str, worktree: Path) -> list[dict[str, Any]]:
        """The existing tests that the merged nodes changed, with the reasons their reviewers accepted.

        Each node is compared with its own start, as its reviewer saw it. Compared over the whole goal, a test that one
        node renamed and another changed would be a finding nobody was asked about."""
        verified = self.store.goal(goal)["verified_head"]
        found: dict[str, dict[str, Any]] = {}
        for node in self.store.nodes(goal):
            attempt = self.store.attempt(goal, node["id"], node["attempt"])
            head = attempt["head_sha"] if attempt else None
            if not head or not gitops.is_ancestor(worktree, head, verified):
                continue
            reasons = {item["id"]: item["reason"] for item in self._attempt_meta(goal, node).get("changed_tests") or []
                       if item["accepted"]}
            for item in integrity.changed_tests(self.settings, worktree, attempt["base_sha"], head):
                accepted = item["id"] in reasons and found.get(item["id"], {}).get("accepted", True)
                found[item["id"]] = {**item, "accepted": accepted, "reason": reasons.get(item["id"], "")}
        return list(found.values())

    def _attempt_meta(self, goal: str, node: dict[str, Any]) -> dict[str, Any]:
        """What the run of the node's last attempt recorded; nothing when it never started or its logs were removed."""
        try:
            return pipeline.load_run(self.settings, g.attempt_name(goal, node["id"], node["attempt"]))
        except (OSError, ValueError):
            return {}

    # --- what leaves the goal --------------------------------------------------------------------

    def record(self, goal: str) -> dict[str, Any]:
        """Describe an ended goal in ``runs/<goal>/run.json`` like a run, and return that."""
        row = self.store.goal(goal)
        if row is None:
            raise StartRefused(f"no goal {goal!r}")
        if row["phase"] not in g.GOAL_TERMINAL:
            raise StartRefused(f"goal {goal} is {row['phase']}: go on with `ah goal resume {goal}` or end it with "
                               f"`ah goal cancel {goal}`")
        nodes = [{**{key: node.get(key) for key in ("id", "kind", "status", "tests", "claims")},
                  "reviewed": self._attempt_meta(goal, node).get("reviewed")} for node in self.status(goal)["nodes"]]
        worktree, branch = integrate.integration_names(self.settings, goal)
        pipeline.Run.new(self.settings, goal).meta(
            id=goal, kind="goal", worktree=str(worktree), branch=branch, base=row["base_sha"],
            verified_head=row["verified_head"], task=redact.clip(row["spec"], 2000), status=row["phase"],
            reason=row["status"], nodes=nodes,
            **row["delivery"])
        return pipeline.load_run(self.settings, goal)

    def delivery(self, goal: str, *, merging: bool = False) -> dict[str, Any]:
        """What ``ah ship``, or with ``merging`` ``ah merge``, needs of a finished goal, checked against its branch."""
        meta = self.record(goal)
        if meta["status"] != g.READY and (merging or meta["status"] != g.PARTIAL):
            way = f"; `ah ship {goal}` opens a pull request for a person" if meta["status"] == g.PARTIAL else ""
            raise StartRefused(f"goal {goal} is {meta['status']} ({meta['reason']}), not ready{way}")
        if meta["verified_head"] == meta["base"]:
            raise StartRefused(f"goal {goal} changed nothing, so there is nothing to ship: ah goal report {goal}")
        worktree = gitops.validate_resume_worktree(self.settings, Path(meta["worktree"]), meta["branch"])
        head = gitops.git("rev-parse", "HEAD", cwd=worktree)
        verified = self.store.goal(goal)["verified_head"]
        # A CI fix that ``ah ship`` committed was tested by the CI of its pull request, so only there it goes on.
        if head != verified and (merging or head != meta.get("shipped_head")):
            raise gitops.GitError(f"{meta['branch']} is at {head[:12]}, not at the verified head {verified[:12]}")
        base = gitops.configured_base(self.settings)
        if merging and not gitops.is_ancestor(worktree, meta["base"], f"refs/heads/{base}"):
            raise gitops.GitError(f"{base} no longer contains {meta['base'][:12]}, where the goal started")
        return meta

    # --- status ----------------------------------------------------------------------------------

    def report(self, goal: str) -> str:
        """What the reading nodes found, as Markdown: agents' words, with what the harness could check marked."""
        row = self.store.goal(goal)
        if row is None:
            raise StartRefused(f"no goal {goal!r}")
        nodes = [node for node in self.store.nodes(goal) if "claims" in node["result"]]
        if not nodes:
            raise StartRefused(f"goal {goal} has no report: no reading task has finished")
        return "\n".join(verifiers.markdown(node["id"], node["spec"]["task"], node["result"]) for node in nodes)

    def status(self, goal: str) -> dict[str, Any]:
        """Names, states and counts only: no absolute paths, accounts or costs."""
        row = self.store.goal(goal)
        if row is None:
            raise StartRefused(f"no goal {goal!r}")
        edges = self.store.edges(goal)
        attempts: dict[str, dict[str, Any]] = {}
        notes = []
        for attempt in self.store.attempts(goal):
            attempts[attempt["node"]] = attempt  # ordered by n: the last one wins
            notes += [f"{attempt['node']} attempt {attempt['n']}, {switch}"
                      for switch in attempt["outcome"].get("switches", [])]
        nodes = []
        for node in self.store.nodes(goal):
            attempt = attempts.get(node["id"])
            nodes.append({
                "id": node["id"], "kind": node["kind"], "status": node["status"], "attempt": node["attempt"],
                "deps": sorted(edge["src"] for edge in edges if edge["dst"] == node["id"] and edge["kind"] == "dep"),
                "replaces": node["replaces"],
                "branch": (attempt["branch"] or None) if attempt else None,
                "head": attempt["head_sha"] if attempt else None,
                "tests": (attempt["outcome"].get("tests") if attempt else None),
                "reason": node["result"].get("reason", ""),
                **({"claims": verifiers.counts(node["result"])} if "claims" in node["result"] else {}),
            })
        limit = budget.goal_limits(self.settings, row)
        usage = {**budget.empty_usage(), **row["usage"]}
        if usage["unmeasured_calls"]:
            notes.append(f"token budget is a lower bound: {usage['unmeasured_calls']} call(s) reported no token usage")
        return {
            "goal": goal, "phase": row["phase"], "status": row["status"], "graph_hash": row["graph_hash"],
            "wake_at": row["wake_at"] if row["phase"] == g.PARKED else None,
            "approval": row["approval_id"] if row["phase"] == g.APPROVE and self.answer(row) == "pending" else None,
            "base_sha": row["base_sha"], "verified_head": row["verified_head"],
            "branch": integrate.integration_names(self.settings, goal)[1],
            "budget": {"limits": limit, "used": usage, "remaining": budget.remaining(limit, usage)},
            "unmeasured_calls": usage["unmeasured_calls"], "notes": notes, "nodes": nodes,
        }
