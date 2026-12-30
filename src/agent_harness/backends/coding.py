"""Coding backend: one attempt = ``pipeline.execute`` in a worktree; integration = ``integrate.merge_node``."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .. import gitops, integrate, pipeline
from ..config import PACKAGE_DIR, Settings
from ..core.graph import attempt_name
from ..core.sandbox import Cancellation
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
            baseline_ref: str | None = None, cancel: Cancellation | None = None) -> pipeline.ExecOutcome:
        # Called as a module attribute so tests can patch ``pipeline.run_role``.
        return pipeline.execute(
            settings, run=run, task=node["spec"].get("task", ""), plan=plan, executor=node["role"],
            max_rounds=max_rounds, base_ref=base_ref, write_git=False, on_child=on_child, token_cap=token_cap,
            baseline_ref=baseline_ref, stop_on_blocked=True, sandbox_tests=True, cancel=cancel)

    def integrate(self, ctx: integrate.Context, node: dict[str, Any], attempt: dict[str, Any]) -> integrate.MergeResult:
        return integrate.merge_node(ctx, node, attempt)

    def cleanup(self, settings: Settings, node: dict[str, Any], attempt: dict[str, Any]) -> None:
        """Remove the attempt's worktree, keeping its branch."""
        name = attempt_name(attempt["goal"], attempt["node"], attempt["n"])
        worktree, _branch = gitops.worktree_names(settings, name)
        if worktree.exists():
            gitops.remove_worktree(settings, worktree, None, delete_branch=False, force=True)
