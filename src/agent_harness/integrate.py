"""Integration worktree: test-before-commit merges into ``<branch_prefix><goal>``.

Per-node tests are only a pre-check; the merged state is what gets verified.

For each finished coding node, under the integrator lock and the goal fence:

1. start the merge uncommitted (``merge --no-ff --no-commit <attempt head sha>``);
2. check what the child introduced (``fork..child``: the end-to-end diff and every single commit,
   so a path added in one round and deleted in the next is still found) and what the merge staged
   against the full protected set; any hit aborts the merge like a failing test;
3. snapshot the staged tree and HEAD, run the tests on the merged tree and judge them against the
   goal baseline; if the staged tree or HEAD changed while the tests ran, abort ("index changed
   during tests");
4. only on ``passed`` (or ``not_configured``/``skipped``, recorded as a limitation) commit exactly
   the snapshot tree with ``commit-tree``, advance the branch with a fenced
   ``update-ref <new> <expected-old>`` and write ``verified_head``, the ``verified`` receipt and node
   ``done`` in one transaction.

Whatever the tests leave behind in the integration worktree, untracked or ignored (``__pycache__``, build
output), is removed with ``git clean -fdx`` after every test run, abort, restore and recovery, so an artifact
cannot survive into a later merge. Kept: the ``[worktree] link`` entries and ``[supervisor] keep_ignored``
(default ``.venv``, ``node_modules``); ``clean`` never follows symlinks, so a link target is never touched.
Sandboxed tests remove local copies of ``.venv`` and ``node_modules`` from managed worktrees before running.
Other kept directories can retain changes from one test to the next.

Failure aborts the merge, never rewrites history, and creates at most one ``fix`` node per node.
Recovery resets the worktree to ``verified_head`` and lets the merge run again: it never adopts an
unrecorded ``update-ref``.
"""

from __future__ import annotations

import contextlib
import fcntl
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import budget, failed_tests, gitops
from .config import Settings
from .core import graph as g
from .core.cancel import Cancellation
from .pipeline import Run, TestOutcome, judge_outcome, run_tests_outcome


class NeedsHuman(RuntimeError):
    """The integration state cannot be repaired automatically."""


class GoalRun(Run):
    def meta(self, **values: Any) -> None:
        pass  # The graph store owns the goal's metadata.


@dataclass
class Context:
    settings: Settings
    store: g.GraphStore
    fence: g.Fence
    goal: str
    worktree: Path
    branch: str       # the integration branch, e.g. harness/<goal>
    run: Run
    cancel: Cancellation

    @property
    def log_dir(self) -> Path:
        return self.run.dir

    @property
    def ref(self) -> str:
        return f"refs/heads/{self.branch}"

    def test(self, log: Path, phase: str) -> TestOutcome:
        result = run_tests_outcome(self.settings, self.worktree, log, sandbox_tests=True, run=self.run,
                                   phase=phase, cancel=self.cancel)
        self.check_lease()
        return result

    def check_lease(self) -> None:
        if self.cancel.is_set():
            raise g.CallCancelled(f"goal {self.goal}: run stopped")
        self.store.check(self.fence)


@dataclass
class MergeResult:
    status: str            # merged | fix_created | blocked | halt
    detail: str = ""
    sha: str | None = None
    fix_node: str | None = None
    goal_status: str = ""  # for halt: the goal status (needs_human reason)


def integration_names(settings: Settings, goal: str) -> tuple[Path, str]:
    return gitops.worktree_names(settings, goal)


@contextlib.contextmanager
def integrator_lock(settings: Settings, goal: str) -> Iterator[None]:
    """``flock`` on a file outside the worktree (inside it would dirty the tree). Not a threading lock."""
    path = settings.state_dir / "locks" / f"{goal}.int.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# --- state of the integration worktree ----------------------------------------

def _git(ctx: Context, *args: str, check: bool = True) -> str:
    return gitops.git(*args, cwd=ctx.worktree, check=check)


def _merging(ctx: Context) -> bool:
    return gitops.git_process("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=ctx.worktree).returncode == 0


def _dirty(ctx: Context) -> list[str]:
    """Tracked changes (staged or not). Untracked files are test artifacts: ``_restore`` cleans them."""
    links = set(gitops.link_entries(ctx.settings))
    return [path for _status, path in gitops.changed_paths(ctx.worktree, untracked=False)
            if not (path.strip("/") in links and (ctx.worktree / path).is_symlink())]


def _clean(ctx: Context) -> None:
    """Remove untracked and ignored files (``git clean -fdx``), keeping the link and ``keep_ignored`` entries."""
    clean_artifacts(ctx.settings, ctx.worktree)


def clean_artifacts(settings: Settings, worktree: Path) -> None:
    gitops.clean_untracked(settings, worktree, keep=budget.keep_ignored(settings))


def _restore(ctx: Context, verified: str) -> None:
    """Abort any merge, put the branch back on ``verified`` and leave the worktree clean.

    The only reset in the design. A branch ref that is ahead of ``verified`` (an update-ref whose
    database commit never happened, or a commit made behind our back) is moved back with a fenced
    compare-and-swap ``update-ref``: only commits that were never verified are dropped, because
    children branch only from ``verified_head``. Anything else (the branch is not based on
    ``verified``, HEAD is detached) raises ``NeedsHuman``. Untracked and ignored files are removed
    with ``clean -fdx`` (``keep_ignored`` and link entries stay).
    """
    if _git(ctx, "symbolic-ref", "-q", "HEAD", check=False) != ctx.ref:
        raise NeedsHuman(f"integration worktree is not on {ctx.branch}")
    gitops.git_process("merge", "--abort", cwd=ctx.worktree)
    current = _git(ctx, "rev-parse", "--verify", "--end-of-options", ctx.ref)
    if current != verified:
        if not gitops.is_ancestor(ctx.worktree, verified, current):
            raise NeedsHuman(f"{ctx.branch} is not based on the verified head")
        with ctx.store.transaction(ctx.fence, after_cancel=True):
            gitops.update_ref(ctx.worktree, ctx.ref, verified, current)
    _git(ctx, "reset", "--hard", "-q", verified)
    _clean(ctx)
    if _merging(ctx) or _dirty(ctx) or _git(ctx, "rev-parse", "HEAD") != verified:
        raise NeedsHuman("integration worktree is still dirty after reset")


def recover(ctx: Context) -> bool:
    """Bring the worktree back to ``verified_head``; True when something had to be repaired.

    Also removes untracked test artifacts (not counted as a repair).
    """
    with integrator_lock(ctx.settings, ctx.goal):
        ctx.store.check(ctx.fence)
        verified = ctx.store.goal(ctx.goal)["verified_head"]
        if _git(ctx, "symbolic-ref", "-q", "HEAD", check=False) != ctx.ref:
            raise NeedsHuman(f"integration worktree is not on {ctx.branch}")
        broken = (_merging(ctx) or bool(_dirty(ctx)) or _git(ctx, "rev-parse", "HEAD") != verified
                  or _git(ctx, "rev-parse", "--verify", "--end-of-options", ctx.ref) != verified)
        if not broken:
            _clean(ctx)
            return False
        _restore(ctx, verified)
        with ctx.store.transaction(ctx.fence, after_cancel=True) as tx:
            tx.emit("recovered", data={"verified_head": verified})
        return True


# --- fix nodes ---------------------------------------------------------------------

def _fix_base_commit(settings: Settings, verified_head: str, child_head: str, node_id: str) -> str:
    return gitops.merge_tree_commit(gitops._root(settings), verified_head, child_head,
                                    f"harness: fix base for {node_id} (verified head + child)")


def prepare_fix_base(settings: Settings, store: g.GraphStore, fence: g.Fence, node: dict[str, Any]) -> str:
    """Recompute a fix node's base from the current ``verified_head`` and the failing child, and persist it.

    The single place that computes it: used when the fix node is created and again by the
    supervisor when another node has merged since. Raises ``GitError`` (fail closed) on a conflict
    or a git older than 2.38.
    """
    verified = store.goal(fence.goal)["verified_head"]
    child = node["params"]["child_head_sha"]
    base = _fix_base_commit(settings, verified, child, node["id"])
    with store.transaction(fence) as tx:
        tx.set_node(node["id"], params={**node["params"], "fix_base_sha": base})
        tx.emit("fix_base", node["id"], {"fix_base_sha": base, "verified_head": verified})
    return base


def _fix_node_id(node_id: str) -> str:
    return f"{node_id}-fix"


def _create_fix(ctx: Context, node: dict[str, Any], attempt: dict[str, Any], reason: str) -> MergeResult:
    """Original → ``failed``; one ``fix`` node that replaces it, based on verified head + child."""
    verified = ctx.store.goal(ctx.goal)["verified_head"]
    fix_id = _fix_node_id(node["id"])
    try:
        base = _fix_base_commit(ctx.settings, verified, attempt["head_sha"], fix_id)
    except gitops.GitError as exc:
        return _halt_node(ctx, node, g.NEEDS_HUMAN, f"fix_base_failed:{node['id']}", f"cannot build a fix base: {exc}")
    spec = {**node["spec"], "integration_failure": reason[:2000]}
    # The failure can be in a file of another node, so a fix may change what any node of the goal may change.
    scope = dict.fromkeys(entry for each in ctx.store.nodes(ctx.goal) for entry in each["params"].get("write_set", []))
    params = {"write_set": list(scope), "child_head_sha": attempt["head_sha"],
              "fix_base_sha": base}
    with ctx.store.transaction(ctx.fence) as tx:
        tx.set_node(node["id"], g.FAILED, expect=g.MERGING, result={"reason": reason[:500]}, ended=tx.now)
        tx.add_node(fix_id, kind="fix", backend=node["backend"], role=node["role"], spec=spec, params=params,
                    replaces=node["id"])
        for edge in tx.edges():
            if edge["dst"] == node["id"] and edge["kind"] in ("dep", "overlap"):
                tx.add_edge(edge["src"], fix_id, edge["kind"])
        tx.rewrite_deps(node["id"], fix_id)
        tx.add_edge(fix_id, node["id"], "replaces")
        tx.emit("fix_created", node["id"], {"fix": fix_id, "fix_base_sha": base, "reason": reason[:500]})
    return MergeResult("fix_created", detail=reason, fix_node=fix_id)


def _halt_node(ctx: Context, node: dict[str, Any], status: str, goal_status: str, detail: str) -> MergeResult:
    with ctx.store.transaction(ctx.fence) as tx:
        tx.set_node(node["id"], status, expect=g.MERGING, result={"reason": detail[:500]}, ended=tx.now)
    return MergeResult("halt", detail=detail, goal_status=goal_status)


def _integration_failed(ctx: Context, node: dict[str, Any], attempt: dict[str, Any], reason: str) -> MergeResult:
    """The merge has been aborted. Fix node (max 1 per node, a fix node never gets one), within budget."""
    if node["kind"] == "fix" or node.get("replaces"):
        return _halt_node(ctx, node, g.NEEDS_HUMAN, f"integration_failed:{node['id']}", reason)
    goal = ctx.store.goal(ctx.goal)
    limit = budget.goal_limits(ctx.settings, goal)
    exhausted = budget.exhausted(limit, goal["usage"], elapsed=budget.elapsed(goal, ctx.store.clock()),
                                 nodes_total=len(ctx.store.nodes(ctx.goal)), adding_node=True)
    if exhausted:
        return _halt_node(ctx, node, g.FAILED, f"budget:{exhausted}", reason)
    return _create_fix(ctx, node, attempt, reason)


# --- the merge ------------------------------------------------------------------------

def _names(raw: str) -> list[str]:
    return [name for name in raw.split("\0") if name]


def merge_node(ctx: Context, node: dict[str, Any], attempt: dict[str, Any]) -> MergeResult:
    with integrator_lock(ctx.settings, ctx.goal):
        try:
            return _merge_locked(ctx, node, attempt)
        except gitops.SandboxQuarantineError:
            raise
        except gitops.GitTamperError as exc:
            # The integration worktree's ``.git`` is not what git wrote. Nothing is restored or committed through
            # it (``_restore`` would run git there): the node is blocked and the goal halts for a person.
            reason = f"integration worktree git directory changed: {exc}"
            ctx.check_lease()
            with ctx.store.transaction(ctx.fence) as tx:
                tx.set_node(node["id"], g.ENV_BLOCKED, expect=g.MERGING, result={"reason": reason[:500]},
                            ended=tx.now)
            return MergeResult("halt", detail=reason, goal_status=f"blocked:worktree_tampered:{node['id']}")


def _merge_locked(ctx: Context, node: dict[str, Any], attempt: dict[str, Any]) -> MergeResult:
    settings, store, fence = ctx.settings, ctx.store, ctx.fence
    ctx.check_lease()
    if attempt.get("branch"):
        gitops.check_branch_worktree(gitops._root(settings), attempt["branch"])
    goal = store.goal(ctx.goal)
    verified = goal["verified_head"]
    child = attempt["head_sha"]
    node_id = node["id"]
    key = f"merge:{ctx.goal}.{node_id}"

    receipt = store.effect(key)
    if receipt and receipt["state"] in ("verified", "done"):
        if not gitops.is_ancestor(ctx.worktree, receipt["sha"], verified):
            raise NeedsHuman(f"{key} is verified but not part of the verified head")
        with store.transaction(fence) as tx:
            tx.set_node(node_id, g.DONE, expect=g.MERGING, ended=tx.now)
        return MergeResult("merged", sha=receipt["sha"])
    unverifiable = gitops.history_unverifiable(ctx.worktree)
    if unverifiable:
        return _halt_node(ctx, node, g.NEEDS_HUMAN, f"history_unverifiable:{node_id}", unverifiable)
    if _merging(ctx) or _dirty(ctx) or _git(ctx, "rev-parse", "HEAD") != verified:
        raise NeedsHuman("integration worktree is not at the verified head; run recovery first")
    gitops.block_populated_gitlinks(ctx.worktree)  # a planted ``.git`` under a gitlink: removed, the node is blocked

    with store.transaction(fence) as tx:
        tx.record_effect(key, "started", node=node_id, kind="merge")
    merge = gitops.git_process("merge", "--no-ff", "--no-commit", "--no-verify", child, cwd=ctx.worktree)
    if merge.returncode != 0:
        detail = (merge.stdout.strip() or merge.stderr.strip()).splitlines()
        # A conflicted merge may have put a gitlink in the index too: it goes first (as below), so ``merge --abort``
        # and ``reset --hard`` never meet it next to a populated directory.
        gitops.drop_staged_gitlinks(ctx.worktree)
        _restore(ctx, verified)
        return _halt_node(ctx, node, g.NEEDS_HUMAN, f"conflict:{node_id}",
                          "merge conflict: " + (detail[0] if detail else "merge failed"))
    if not _merging(ctx):  # the child is already part of the verified head: nothing to merge
        with store.transaction(fence) as tx:
            tx.record_effect(key, "verified", node=node_id, sha=verified)
            tx.set_node(node_id, g.DONE, expect=g.MERGING, ended=tx.now)
        return MergeResult("merged", sha=verified, detail="already contained")

    # What the child introduced (against the merge-base, so later merges are not reported as reversed
    # changes) and what the merge staged against HEAD (= verified_head, since nothing is committed yet).
    fork = gitops.merge_base(ctx.worktree, verified, child)
    # Both comparisons are tree against tree (fork..child) or index against a tree (--cached): ``SUBMODULES_SEE`` is
    # safe there and shows a gitlink. Nothing here compares with the work tree.
    changed = _names(gitops.git("diff", "--name-only", "-z", "--no-renames", gitops.SUBMODULES_SEE,
                                f"{fork}..{child}", cwd=ctx.worktree))
    staged = _names(gitops.git("diff", "--cached", "--name-only", "-z", "--no-renames", gitops.SUBMODULES_SEE,
                               "HEAD", cwd=ctx.worktree))
    problems = (gitops.history_problems(settings, ctx.worktree, fork, child)
                + gitops.unsafe_changes(settings, ctx.worktree, fork, child)
                + gitops.unsafe_staged(settings, ctx.worktree)
                + gitops.protected_violations(settings, changed + staged)
                + [f"{path}: exists locally (untracked/ignored); a later merge would overwrite it"
                   for path in gitops.local_paths_at_risk(settings, child, fork)])
    problems = list(dict.fromkeys(problems))
    if problems:
        # A gitlink the merge put in the index goes first, with ``update-index`` (never ``git rm --cached``), so
        # nothing that follows (the abort, the reset) meets it in the index next to a populated directory.
        gitops.drop_staged_gitlinks(ctx.worktree)
        _restore(ctx, verified)
        return _integration_failed(ctx, node, attempt, "unsafe merge: " + "; ".join(problems[:10]))

    # The tree that passes the safety checks is the tree that gets tested and the tree that gets
    # committed: tests run arbitrary code in this worktree and could stage or move things.
    tree = gitops.write_tree(ctx.worktree)
    head = _git(ctx, "rev-parse", "HEAD")
    log = ctx.log_dir / f"integrate.{node_id}.a{attempt['n']}.log"
    result = ctx.test(log, "integrate")
    gitops.block_populated_gitlinks(ctx.worktree)  # the tests ran code: no ``.git`` under a gitlink may be left
    drift = _drift(ctx, tree, head)
    if drift:
        _restore(ctx, verified)
        return _integration_failed(ctx, node, attempt, f"index changed during tests: {drift}")
    _clean(ctx)
    output = log.read_text(encoding="utf-8") if log.exists() else ""
    outcome, summary, new_failures = judge_outcome(result.outcome, result.summary, output, _known(goal, result))
    if outcome == "blocked":
        _restore(ctx, verified)
        return _halt_blocked(ctx, node, summary)
    if outcome == "failed":
        _restore(ctx, verified)
        reason = f"tests fail on the merged tree: {summary}"
        if new_failures:
            reason += "; new failures: " + ", ".join(sorted(new_failures)[:20])
        return _integration_failed(ctx, node, attempt, reason)

    new = gitops.commit_tree(ctx.worktree, tree, [verified, child],
                             f"Merge {attempt['branch']} into {ctx.branch}")
    with store.transaction(fence) as tx:
        gitops.update_ref(ctx.worktree, ctx.ref, new, verified)
        tx.set_goal(verified_head=new)
        tx.record_effect(key, "verified", node=node_id, sha=new)
        tx.set_node(node_id, g.DONE, expect=g.MERGING, ended=tx.now)
        if outcome in ("not_configured", "skipped"):
            tx.emit("limitation", node_id, {"tests": outcome})
    gitops.git_process("merge", "--quit", cwd=ctx.worktree)
    return MergeResult("merged", sha=new)


def _known(goal: dict[str, Any], result: TestOutcome) -> set[str]:
    """The failures that ``result`` may repeat: none when its log may miss a new one."""
    return set(goal["baseline"].get("failing") or []) if result.complete else set()


def _drift(ctx: Context, tree: str, head: str) -> str:
    """Why the merge in progress is no longer the one that was checked ('' when it is unchanged)."""
    if _git(ctx, "symbolic-ref", "-q", "HEAD", check=False) != ctx.ref or _git(ctx, "rev-parse", "HEAD") != head:
        return "HEAD moved"
    if not _merging(ctx):
        return "the merge was aborted or committed"
    written = gitops.git_process("write-tree", cwd=ctx.worktree)
    if written.returncode != 0 or written.stdout.strip() != tree:
        return "the staged tree differs from the checked tree"
    return ""


def _halt_blocked(ctx: Context, node: dict[str, Any], summary: str) -> MergeResult:
    with ctx.store.transaction(ctx.fence) as tx:
        tx.set_node(node["id"], g.ENV_BLOCKED, expect=g.MERGING, result={"reason": f"tests blocked: {summary}"[:500]},
                    ended=tx.now)
    return MergeResult("blocked", detail=summary)


def final_verify(ctx: Context) -> tuple[str, str]:
    """Full tests on the integration branch, judged against the goal baseline: (outcome, summary)."""
    goal = ctx.store.goal(ctx.goal)
    log = ctx.log_dir / "final.tests.log"
    result = ctx.test(log, "final")
    _clean(ctx)
    output = log.read_text(encoding="utf-8") if log.exists() else ""
    outcome, summary, _new = judge_outcome(result.outcome, result.summary, output, _known(goal, result))
    return outcome, summary


def goal_baseline(settings: Settings, worktree: Path, base_sha: str, log_dir: Path, *,
                  ctx: Context | None = None) -> dict[str, Any]:
    """Run the suite once on the goal's base: the failing-test set that integration judges against."""
    from .pipeline import tests_command

    if not tests_command(settings):
        return {"base_sha": base_sha, "outcome": "not_configured", "failing": []}
    if not settings.section("tests").get("baseline", True):
        return {"base_sha": base_sha, "outcome": "skipped", "failing": []}
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / "baseline.tests.log"
    result = (ctx.test(log, "goal_baseline") if ctx else
              run_tests_outcome(settings, worktree, log, sandbox_tests=True, phase="goal_baseline"))
    clean_artifacts(settings, worktree)
    judged = result.outcome == "failed" and result.complete
    failing = sorted(failed_tests.known(log.read_text(encoding="utf-8"))) if judged else []
    return {"base_sha": base_sha, "outcome": result.outcome, "failing": failing}
