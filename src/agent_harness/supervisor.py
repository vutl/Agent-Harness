"""Serial graph runner (S1a): approved task graph → attempts in worktrees → verified merges.

``Supervisor.start`` validates the graph, requires ``--approve <graph_hash>``, creates the integration
worktree/branch ``<branch_prefix><goal>`` and runs the nodes one at a time in dependency order. Each
node runs ``pipeline.execute`` on an attempt branch based on ``verified_head`` (a fix node on a
commit that already contains the failing child). The goal baseline, attempt tests, merged tree
and final verification run in the sandbox. The base branch is never written.

The heartbeat checks for cancellation and renews the fenced lease through final verification.
A failed renewal stops active tests and model calls. On exit the runner releases its lease.
``resume`` stops model processes left by a dead owner before repairing the integration worktree.
It repeats an interrupted merge with the finished attempt and discards attempts still running.
Quarantine and unexpected errors during the run park the goal in the resumable phase ``halted``.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import secrets
import signal
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import budget, gitops, integrate, pipeline
from .backends import get_backend
from .config import Settings
from .core import graph as g
from .core import quarantine
from .core.tools import _defer_sigterm
from .decompose import ValidatedGraph, validate_graph
from .engines import BudgetExhausted, QuotaExhausted, quota_tokens


def _sources(edges: list[dict[str, Any]], node_id: str) -> list[str]:
    """Nodes that must be done before ``node_id`` (dependency and overlap edges)."""
    return [edge["src"] for edge in edges if edge["dst"] == node_id and edge["kind"] in ("dep", "overlap")]


def _recorded_calls(run_dir: Path) -> dict[str, int]:
    """Calls and tokens that ``pipeline.execute`` wrote to the run meta before it stopped (zeros when none)."""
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


class Supervisor:
    """Runs one goal at a time: a second one needs its own instance."""

    def __init__(self, settings: Settings, store: g.GraphStore | None = None,
                 clock: Callable[[], float] = time.time, owner: str | None = None) -> None:
        self.settings = settings
        self.clock = clock
        self.store = store or g.GraphStore(settings.state_dir / "serve.db", clock)
        self.owner = owner or f"supervisor-{os.getpid()}-{secrets.token_hex(3)}"
        self._cancel = g.GoalCancellation()
        self.last_goal: str | None = None  # the goal row ``start`` created, once it exists

    # --- start / resume -------------------------------------------------------------

    def start(self, graph: dict[str, Any], *, approve: str | None = None, spec: str = "") -> str:
        """Validate, check the approval, create the goal and run it to a stopping point; returns the goal id."""
        settings = self.settings
        if not settings.section("models").get("allowed"):
            raise StartRefused("[models] allowed is empty: set the model allowlist in the user config")
        if settings.section("supervisor").get("approve_plan") != "always":
            raise StartRefused("supervisor.approve_plan must be 'always'")
        self._check_options()
        validated = validate_graph(graph, settings)
        if approve is None or not hmac.compare_digest(str(approve), validated.graph_hash):
            raise ApprovalRefused(validated.graph_hash)
        root = gitops._root(settings)
        base_branch = gitops.configured_base(settings)
        base_sha = gitops.git("rev-parse", "--verify", "--end-of-options", f"refs/heads/{base_branch}^{{commit}}",
                              cwd=root)
        goal = g.new_goal_id(self.clock())
        with contextlib.ExitStack() as lease:
            with contextlib.ExitStack() as init:
                with _defer_sigterm():  # Make the new goal resumable before handling SIGTERM.
                    self.store.create_goal(
                        goal, spec=spec or validated.graph["goal_summary"], graph=validated.graph,
                        graph_hash=validated.graph_hash, approved_hash=approve, approval_mode="cli_flag",
                        base_sha=base_sha, budget=validated.limits)
                    self.last_goal = goal
                    fence = lease.enter_context(self._lease(goal))
                    ctx = init.enter_context(self._initialize(fence, validated, base_sha))
                self._baseline(ctx, base_sha)
            self._run(fence)
        return goal

    @contextlib.contextmanager
    def _initialize(self, fence: g.Fence, validated: ValidatedGraph, base_sha: str) -> Iterator[integrate.Context]:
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
            self._abandon(fence, owned_path, owned_branch)
            if quarantined:
                raise gitops.SandboxQuarantineError(f"{wt_path}: {exc}") from exc
            raise

    def _baseline(self, ctx: integrate.Context, base_sha: str) -> None:
        baseline = integrate.goal_baseline(self.settings, ctx.worktree, base_sha, ctx.log_dir, ctx=ctx)
        self._alive(ctx.fence)
        with self.store.transaction(ctx.fence) as tx:
            tx.set_goal(baseline=baseline)

    def _abandon(self, fence: g.Fence, worktree: Path | None, branch: str | None) -> None:
        """Best effort: remove the worktree and branch this start created (when it did) and the goal row."""
        with self.store.transaction(fence) as tx:
            tx.discard_goal()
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

    def resume(self, goal: str, announce: Callable[[], None] | None = None) -> str:
        """Claim a released or expired lease and continue.

        A node whose attempt finished (``ready``) and was being merged resumes into integration: the merge
        runs again, idempotent by its key, with no new model call. Attempts that were still running are
        discarded and re-run as attempt N+1. ``announce`` is called once the lease is held.
        """
        row = self.check_resumable(goal)
        if row["cancel_requested"] is None:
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
                self._discard_interrupted(fence)
                if row["phase"] == g.HALTED:
                    self._alive(fence)
                    with self.store.transaction(fence) as tx:
                        tx.set_phase(g.RUN)
                self._run(fence)
        except g.LeaseHeld as exc:
            raise StartRefused(str(exc)) from exc
        return goal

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

    def _discard_interrupted(self, fence: g.Fence) -> None:
        goal = fence.goal
        backend = get_backend("coding")
        for node in self.store.nodes(goal):
            if node["status"] not in (g.RUNNING, g.VERIFYING, g.MERGING):
                continue
            attempt = self.store.attempt(goal, node["id"], node["attempt"])
            if (node["status"] == g.MERGING and attempt is not None and attempt["status"] == "ready"
                    and attempt["head_sha"]):
                continue  # the attempt is complete: only the merge has to run again
            self._alive(fence)
            if attempt is not None:
                backend.cleanup(self.settings, node, attempt)
            name = g.attempt_name(goal, node["id"], node["attempt"])
            spent = _recorded_calls(self.settings.state_dir / "runs" / name)
            self._alive(fence)
            with self.store.transaction(fence) as tx:
                tx.record_effect(f"discard:{name}", "done", node=node["id"], kind="discard")
                if attempt is not None and attempt["status"] == "running":  # its calls are not in the goal's usage yet
                    tx.set_goal(usage=budget.add_usage(tx.goal()["usage"], spent["executor_calls"],
                                                       spent["reviewer_calls"], spent["tokens_used"],
                                                       spent["unmeasured_calls"]))
                    tx.finish_attempt(node["id"], node["attempt"], status="discarded", head_sha=None,
                                      outcome={}, usage=spent)
                tx.set_node(node["id"], g.PENDING)

    def _ttl(self) -> float:
        return float(budget.option(self.settings, "lease_seconds"))

    def _check_options(self) -> None:
        """The heartbeat must renew the lease well before it expires, or the runner would lose it while working."""
        try:
            lease = float(budget.option(self.settings, "lease_seconds"))
            beat = float(budget.option(self.settings, "heartbeat_seconds"))
        except (TypeError, ValueError) as exc:
            raise StartRefused("[supervisor] lease_seconds and heartbeat_seconds must be numbers") from exc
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
        beat = None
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
        finally:
            stop.set()
            try:
                if beat is not None and beat.ident is not None:
                    beat.join()
            finally:
                if fence is not None:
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
            usage = row["usage"]
            for attempt in attempts:
                if attempt["status"] != g.RUNNING:
                    continue
                node, n = attempt["node"], attempt["n"]
                name = g.attempt_name(goal, node, n)
                spent = _recorded_calls(self.settings.state_dir / "runs" / name)
                usage = budget.add_usage(usage, spent["executor_calls"], spent["reviewer_calls"],
                                         spent["tokens_used"], spent["unmeasured_calls"])
                tx.finish_attempt(node, n, status=g.CANCELLED, head_sha=None, outcome={}, usage=spent)
            for node in nodes:
                if node["status"] not in g.TERMINAL:
                    tx.set_node(node["id"], g.CANCELLED, ended=tx.now)
            tx.set_goal(usage=usage)
            tx.set_phase(g.GOAL_CANCELLED, "cancelled by request")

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

    def _park_quarantine(self, fence: g.Fence, exc: gitops.SandboxQuarantineError) -> None:
        if self._cancel.lease_lost:
            raise g.LeaseLost(f"goal {fence.goal}: lease lost")
        with self.store.transaction(fence, after_cancel=True) as tx:
            tx.set_phase(g.HALTED, f"blocked:sandbox_quarantine: {exc}")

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
        while True:
            self._alive(fence)
            integrate.recover(ctx)
            self._skip_unreachable(fence)
            merging = next((node for node in self.store.nodes(fence.goal) if node["status"] == g.MERGING), None)
            if merging is not None:  # resumed with a finished attempt whose merge had not completed
                halt = self._integrate(fence, ctx, merging)
                if halt:
                    self._halt(fence, halt)
                    return
                continue
            node = self._ready(self.store.nodes(fence.goal), self.store.edges(fence.goal))
            if node is None:
                break
            halt = self._dispatch(fence, ctx, node)
            if halt:
                self._halt(fence, halt)
                return
        self._finish(fence, ctx)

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
        """Run attempts of one node until it is merged, failed or blocked. Returns a goal halt status, if any."""
        settings, store = self.settings, self.store
        backend = get_backend(node["backend"])
        max_attempts = int(budget.option(settings, "max_attempts"))
        node_rounds = int(budget.option(settings, "node_rounds"))
        prefix = str(settings.section("git").get("branch_prefix", "harness/"))
        node_id = node["id"]
        while True:
            self._alive(fence)
            goal = store.goal(fence.goal)
            limit = budget.goal_limits(settings, goal)  # what the goal was approved with, not today's settings
            node = store.node(fence.goal, node_id)
            n = node["attempt"] + 1
            if n > max_attempts:
                self._set_node(fence, node_id, g.FAILED, f"{max_attempts} attempts used")
                return None
            usage = goal["usage"]
            stopped = budget.exhausted(limit, usage, elapsed=budget.elapsed(goal, self.clock()))
            if stopped:
                self._set_node(fence, node_id, g.BUDGET_STOPPED, f"budget limit {stopped}")
                return f"budget:{stopped}"
            try:
                base_ref = self._base_for(fence, node, goal["verified_head"])
            except gitops.GitError as exc:  # the fix base no longer merges cleanly with what has been verified since
                self._set_node(fence, node_id, g.NEEDS_HUMAN, f"cannot rebuild the fix base: {exc}")
                return f"fix_base_failed:{node_id}"
            self._check_dependency_merges(fence, node, base_ref)
            base_sha = gitops.git("rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}",
                                  cwd=gitops._root(settings))
            name = g.attempt_name(fence.goal, node_id, n)
            branch = f"{prefix}{name}"
            with store.transaction(fence) as tx:
                tx.set_node(node_id, g.RUNNING, expect=g.PENDING, pid=None, pgid=None, pid_start=None)
                tx.begin_attempt(node_id, n, base_sha=base_sha, branch=branch)
            run = pipeline.Run.new(settings, name)
            try:
                outcome = backend.run(
                    settings, node, run=run, plan=backend.plan(settings, node, goal["graph"].get("contract", "")),
                    max_rounds=budget.round_cap(limit, usage, node_rounds), base_ref=base_sha,
                    on_child=lambda pid, node_id=node_id: self._record_pid(fence, node_id, pid),
                    token_cap=budget.token_cap(limit, usage),
                    baseline_ref=goal["verified_head"] if node["kind"] == "fix" else None, cancel=ctx.cancel)
            except g.FenceLost:
                raise  # no longer the owner: write nothing
            except QuotaExhausted as exc:
                self._end_attempt(fence, node_id, n, exc, run, "quota_exhausted", g.NEEDS_HUMAN,
                                  f"quota exhausted: {exc}")
                return "quota_exhausted"
            except BudgetExhausted as exc:
                self._end_attempt(fence, node_id, n, exc, run, "budget_stopped", g.BUDGET_STOPPED,
                                  f"role budget: {exc}")
                return "budget:role"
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
            self._alive(fence)
            with store.transaction(fence) as tx:
                tx.set_goal(usage=budget.add_usage(tx.goal()["usage"], outcome.executor_calls,
                                                   outcome.reviewer_calls, outcome.tokens_used,
                                                   outcome.unmeasured_calls))
                tx.finish_attempt(node_id, n, status=outcome.status, head_sha=outcome.head,
                                  outcome={"status": outcome.status, "tests": outcome.tests_status,
                                           "rounds": outcome.rounds, "open_issues": len(outcome.open_issues)},
                                  usage={"executor_calls": outcome.executor_calls,
                                         "reviewer_calls": outcome.reviewer_calls,
                                         "tokens_used": outcome.tokens_used,
                                         "unmeasured_calls": outcome.unmeasured_calls})
            summary = f"attempt {n}: {outcome.status}; tests {outcome.tests_status}"
            if outcome.status == "blocked":  # the environment cannot run the tests: no retry, no fix round
                self._set_node(fence, node_id, g.ENV_BLOCKED, summary)
                return None
            if outcome.status == "budget_stopped":
                self._set_node(fence, node_id, g.BUDGET_STOPPED, summary)
                return "budget:max_tokens"
            if outcome.status != "ready":
                if n >= max_attempts:
                    self._set_node(fence, node_id, g.FAILED, f"{summary}; {max_attempts} attempts used")
                    return None
                with store.transaction(fence) as tx:
                    tx.set_node(node_id, g.PENDING, expect=g.RUNNING, result={"reason": summary})
                continue
            with store.transaction(fence) as tx:
                tx.set_node(node_id, g.VERIFYING, expect=g.RUNNING)
                tx.set_node(node_id, g.MERGING, expect=g.VERIFYING)
                tx.set_phase(g.INTEGRATE)
            return self._integrate(fence, ctx, store.node(fence.goal, node_id))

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

        The spend is what ``execute`` recorded in the run meta after each model call, plus the tokens the
        exception itself carries (the call that raised was never recorded), so call and round limits do
        not undercount an attempt that did not return.
        """
        recorded = _recorded_calls(run.dir)
        usage = getattr(exc, "usage", None)
        measured = quota_tokens(usage) if usage else None
        tokens = recorded["tokens_used"] + (measured or 0)
        unmeasured = recorded["unmeasured_calls"] + int(bool(usage) and measured is None)
        self._alive(fence)
        with self.store.transaction(fence) as tx:
            tx.set_goal(usage=budget.add_usage(tx.goal()["usage"], recorded["executor_calls"],
                                               recorded["reviewer_calls"], tokens, unmeasured))
            tx.finish_attempt(node_id, n, status=attempt_status, head_sha=None,
                              outcome={"error": f"{type(exc).__name__}: {exc}"[:300]},
                              usage={"executor_calls": recorded["executor_calls"],
                                     "reviewer_calls": recorded["reviewer_calls"], "tokens_used": tokens,
                                     "unmeasured_calls": unmeasured})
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
        if not any(node["status"] == g.DONE for node in nodes):
            self._end(fence, g.GOAL_FAILED, "no node was merged")
            return
        outcome, _summary = integrate.final_verify(ctx)
        self._alive(fence)
        reasons = [f"{node['id']}:{node['status']}" for node in unresolved]
        if outcome != "passed":
            reasons.append(f"final_tests:{outcome}")
        if any(node["status"] == g.NEEDS_HUMAN for node in unresolved):
            self._end(fence, g.GOAL_NEEDS_HUMAN, "; ".join(reasons))
        elif reasons:
            self._end(fence, g.PARTIAL, "; ".join(reasons))
        else:
            self._end(fence, g.READY, "final tests passed")

    def _end(self, fence: g.Fence, phase: str, status: str) -> None:
        with self.store.transaction(fence) as tx:
            tx.set_phase(phase, status)

    # --- status ----------------------------------------------------------------------------------

    def status(self, goal: str) -> dict[str, Any]:
        """Names, states and counts only: no absolute paths, accounts or costs."""
        row = self.store.goal(goal)
        if row is None:
            raise StartRefused(f"no goal {goal!r}")
        edges = self.store.edges(goal)
        attempts: dict[str, dict[str, Any]] = {}
        for attempt in self.store.attempts(goal):
            attempts[attempt["node"]] = attempt  # ordered by n: the last one wins
        nodes = []
        for node in self.store.nodes(goal):
            attempt = attempts.get(node["id"])
            nodes.append({
                "id": node["id"], "kind": node["kind"], "status": node["status"], "attempt": node["attempt"],
                "deps": sorted(edge["src"] for edge in edges if edge["dst"] == node["id"] and edge["kind"] == "dep"),
                "replaces": node["replaces"],
                "branch": attempt["branch"] if attempt else None,
                "head": attempt["head_sha"] if attempt else None,
                "tests": (attempt["outcome"].get("tests") if attempt else None),
                "reason": node["result"].get("reason", ""),
            })
        limit = budget.goal_limits(self.settings, row)
        usage = {**budget.empty_usage(), **row["usage"]}
        notes = []
        if usage["unmeasured_calls"]:
            notes.append(f"token budget is a lower bound: {usage['unmeasured_calls']} call(s) reported no token usage")
        return {
            "goal": goal, "phase": row["phase"], "status": row["status"], "graph_hash": row["graph_hash"],
            "base_sha": row["base_sha"], "verified_head": row["verified_head"],
            "branch": integrate.integration_names(self.settings, goal)[1],
            "budget": {"limits": limit, "used": usage, "remaining": budget.remaining(limit, usage)},
            "unmeasured_calls": usage["unmeasured_calls"], "notes": notes, "nodes": nodes,
        }
