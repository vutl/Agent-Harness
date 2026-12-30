"""Coding backend: one attempt = ``pipeline.execute`` in a worktree; integration = ``integrate.merge_node``."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import gitops, integrate, pipeline, testbox
from ..config import PACKAGE_DIR, Settings
from ..core.cancel import Cancellation
from ..core.graph import attempt_name
from ..core.wrap import wrap_untrusted

PARAMS_SCHEMA = PACKAGE_DIR / "backends" / "coding.params.json"


class CodingBackend:
    name = "coding"
    kinds = frozenset({"code", "fix", "resolve"})

    def __init__(self) -> None:
        self.params_schema: dict[str, Any] = json.loads(PARAMS_SCHEMA.read_text(encoding="utf-8"))

    def resources(self, node: dict[str, Any]) -> set[str]:
        return set(node.get("params", {}).get("write_set") or [])

    def plan(self, settings: Settings, node: dict[str, Any], contract: str) -> str:
        """The execute plan for a node: its task, scope and (for a fix node) the integration failure."""
        spec = node["spec"]
        extra = ""
        if spec.get("integration_failure"):
            extra = ("Your branch already contains the earlier attempt's changes, which failed to integrate:\n"
                     + wrap_untrusted(spec["integration_failure"], "integration_failure", 4000)
                     + "\nFix them so the merged tree passes.\n")
        return pipeline.prompt(
            "node_code", settings, contract=contract or "(none)", task=spec.get("task", ""),
            done_when=spec.get("done_when") or "the task is complete and the tests pass",
            write_set="\n".join(f"- {entry}" for entry in node["params"].get("write_set", [])), extra=extra)

    def run(self, settings: Settings, node: dict[str, Any], *, run: pipeline.Run, plan: str, max_rounds: int,
            base_ref: str, on_child: Callable[[int], None] | None = None, token_cap: int | None = None,
            baseline_ref: str | None = None, cancel: Cancellation | None = None, resume: bool = False,
            allow_fallback: bool = True) -> pipeline.ExecOutcome:
        # Called as a module attribute so tests can patch ``pipeline.run_role``.
        return pipeline.execute(
            settings, run=run, task=node["spec"].get("task", ""), plan=plan, executor=node["role"],
            max_rounds=max_rounds, base_ref=base_ref, write_git=False, on_child=on_child, token_cap=token_cap,
            baseline_ref=baseline_ref, stop_on_blocked=True, sandbox_tests=True, cancel=cancel,
            resume_worktree=self._worktree(settings, run.id) if resume else None, allow_fallback=allow_fallback)

    def checkpoint(self, settings: Settings, node: dict[str, Any], run: pipeline.Run) -> str:
        """Commit what an interrupted executor call left, under the rules of a round commit.

        What must not be committed stays in the worktree, and the resumed run meets the same refusal.
        """
        worktree = self._worktree(settings, run.id)
        if not worktree.exists():
            return ""  # stopped before there was any work
        if pipeline.resume_point(settings, run.id).get("next") == "executor":
            try:
                if command := pipeline.tests_command(settings):
                    gitops.block_populated_gitlinks(worktree)
                    testbox.preflight(settings, worktree, command, log=run.test_log)
                pipeline.stage_and_commit(settings, worktree, f"harness {run.id}: checkpoint", run)
            except testbox.PolicyRefused as refused:
                run.test_log(f"no checkpoint commit: {refused}")
        return gitops.git("rev-parse", "HEAD", cwd=worktree)

    def resume_refusal(self, settings: Settings, node: dict[str, Any], attempt: dict[str, Any]) -> str:
        """Why a parked attempt cannot go on ("" when it can). A changed ``.git`` or a quarantine is raised instead."""
        name = attempt_name(attempt["goal"], attempt["node"], attempt["n"])
        if not pipeline.resume_point(settings, name):
            return "the run recorded no point to go on from"
        return self._changed(settings, name, attempt["branch"], attempt["head_sha"])

    def reconcile(self, settings: Settings, node: dict[str, Any], attempt: dict[str, Any]
                  ) -> pipeline.ExecOutcome | None:
        """The outcome that the attempt's run stored, when its branch still is what the outcome says."""
        name = attempt_name(attempt["goal"], attempt["node"], attempt["n"])
        try:
            outcome = pipeline.ExecOutcome.stored(pipeline.load_run(settings, name))
        except (OSError, ValueError):
            return None
        if (outcome is None or (outcome.branch, outcome.base) != (attempt["branch"], attempt["base_sha"])
                or self._changed(settings, name, outcome.branch, outcome.head)):
            return None
        return outcome

    def _worktree(self, settings: Settings, name: str) -> Path:
        return gitops.worktree_names(settings, name)[0]

    def _changed(self, settings: Settings, name: str, branch: str, head: str) -> str:
        """Why the attempt's worktree is not the one that was recorded with ``head`` ("" when it is)."""
        try:
            worktree = pipeline.check_resume(settings, self._worktree(settings, name), branch,
                                             pipeline.load_run(settings, name))
            now = gitops.git("rev-parse", "HEAD", cwd=worktree)
        except gitops.GitTamperError:
            raise
        except gitops.GitError as exc:
            return str(exc)
        return "" if now == head else f"its branch is at {now[:12]}, not at {head[:12]}"

    def integrate(self, ctx: integrate.Context, node: dict[str, Any], attempt: dict[str, Any]) -> integrate.MergeResult:
        return integrate.merge_node(ctx, node, attempt)

    def cleanup(self, settings: Settings, node: dict[str, Any], attempt: dict[str, Any]) -> None:
        """Remove the attempt's worktree, keeping its branch."""
        worktree = self._worktree(settings, attempt_name(attempt["goal"], attempt["node"], attempt["n"]))
        if worktree.exists():
            gitops.remove_worktree(settings, worktree, None, delete_branch=False, force=True)
