"""Research backend: a node that reads and reports. It changes nothing, so there is nothing to merge.

It answers from the repository at the goal's verified head and from the reports of the nodes it depends on; a
``synthesize`` node has such reports. The result is the claims that ``verifiers.check_claims`` accepted. Nodes that
depend on it get these and nothing else of the answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import gitops, integrate, pipeline, verifiers
from ..config import PACKAGE_DIR, Settings
from ..core import graph as g
from ..core.cancel import Cancellation
from ..core.wrap import wrap_whole
from ..engines import codex_roles_refusal

REPORT_SCHEMA = PACKAGE_DIR / "schemas" / "node_report.json"
PARAMS_SCHEMA = PACKAGE_DIR / "backends" / "research.params.json"
FILE_REF = "`file:<path>:<line>`, the path relative to the repository root."
NODE_REF = "`node:<task>.<claim>`, the name in brackets above a claim you were given."
URL_REF = "`url:<address>` for a web page: the harness cannot look there, so the claim stays marked as unverified."


class ResearchBackend:
    name = "research"
    kinds = frozenset({"read", "synthesize"})
    commits = False

    def __init__(self) -> None:
        self.params_schema: dict[str, Any] = json.loads(PARAMS_SCHEMA.read_text(encoding="utf-8"))

    def resources(self, node: dict[str, Any]) -> set[str]:
        return set()

    def plan(self, settings: Settings, node: dict[str, Any], contract: str, given: dict[str, Any]) -> str:
        spec, refs = node["spec"], [FILE_REF, *[NODE_REF] * bool(given), URL_REF]
        return pipeline.prompt(
            "node_read", settings, contract=contract or "(none)", task=spec.get("task", ""),
            done_when=spec.get("done_when") or "the question is answered", given=verifiers.given_text(given),
            refs="".join(f"\n    - {ref}" for ref in refs), max_claims=verifiers.MAX_CLAIMS,
            max_text=verifiers.MAX_TEXT, min_quote=verifiers.MIN_QUOTE, max_quote=verifiers.MAX_QUOTE)

    def run(self, settings: Settings, node: dict[str, Any], *, run: pipeline.Run, plan: str, max_rounds: int,
            base_ref: str, given: dict[str, Any], on_child: Callable[[int], None] | None = None,
            token_cap: int | None = None, baseline_ref: str | None = None, cancel: Cancellation | None = None,
            resume: bool = False, allow_fallback: bool = True) -> pipeline.ExecOutcome:
        """Ask, check the claims, and ask again while some fail. What still fails in the last round is dropped."""
        self._remove(settings, run.id)  # what a start that died left
        worktree, base, branch = gitops.create_worktree(settings, run.id, base_ref=base_ref)
        run.meta(worktree=str(worktree), base=base, task=node["spec"].get("task", "")[:2000], outcome=None)
        calls = pipeline.Calls(settings, run, worktree, token_cap)
        options: dict[str, Any] = {"allow_fallback": False} if not allow_fallback else {}
        options |= {key: value for key, value in (("on_child", on_child), ("cancel", cancel)) if value is not None}
        report: dict[str, Any] | None = None
        status, text, rounds = "changes", plan, 0

        def conclude() -> pipeline.ExecOutcome:
            outcome = pipeline.ExecOutcome(
                status=status, branch=branch, worktree=worktree, base=base, head=base, rounds=rounds,
                tests_status="not configured", tests_summary="nothing changed", open_issues=[], usage=calls.usage(),
                report=report, **calls.totals())
            run.log(f"status: {status}")
            run.finish()
            run.meta(status=status, outcome={**asdict(outcome), "worktree": str(worktree)})
            return outcome

        try:
            if refusal := codex_roles_refusal(settings, worktree, [node["role"]]):
                run.log(f"BLOCKED — {refusal}")
                status = "blocked"
                return conclude()
            for rounds in range(1, max_rounds + 2):
                left = calls.left()
                if left is not None and left <= 0:
                    status = "budget_stopped"
                    break
                result = calls.ask(node["role"], text, schema=REPORT_SCHEMA,
                                   **options, **({"max_tokens": left} if left is not None else {}))
                calls.count("executor", node["role"], result, rounds)
                pipeline._check_test_cancel(cancel)
                run.save(f"report.r{rounds}.txt", result.text)
                if result.capped:
                    status = "budget_stopped"
                    break
                found, problems = self._check(worktree, base, result, given)
                if found is not None and (report is None or len(found["claims"]) >= len(report["claims"])):
                    report = found
                run.log(f"round {rounds} ({result.model} via {result.account}): "
                        + (f"{len(found['claims'])} claims accepted, {len(found['unverified'])} unverified, "
                           f"{len(found['rejected'])} dropped" if found else "no report"))
                if report and report["claims"]:
                    status = "ready"
                if not problems:
                    break
                text = (f"{plan}\nYour previous answer did not pass. Answer again with the whole report.\n"
                        f"{wrap_whole(result.text, 'previous_answer')}\n\nWhat failed:\n{problems}")
            return conclude()
        finally:
            gitops.remove_worktree(settings, worktree, branch, force=True)

    def _check(self, worktree: Path, base: str, result: Any, given: dict[str, Any]
               ) -> tuple[dict[str, Any] | None, str]:
        """The report with its claims sorted out, and what the agent has to put right."""
        answer, error = pipeline.verdict_error(result.text, ok=result.ok, schema_file=REPORT_SCHEMA)
        if answer is None:
            return None, f"- the answer is not the JSON object that was asked for: {error}"
        checked = verifiers.check_claims(worktree, base, answer["claims"], given)
        problems = checked.problems()
        if not checked.accepted and not problems:
            problems = "- no claim that the harness can check"
        return {"summary": answer["summary"][:4000], "claims": checked.accepted, "unverified": checked.unverified,
                "rejected": checked.rejected, "open": [item[:500] for item in answer["open"][:20]]}, problems

    def checkpoint(self, settings: Settings, node: dict[str, Any], run: pipeline.Run) -> str:
        return ""  # an answer that did not come leaves nothing to go on from

    def resume_refusal(self, settings: Settings, node: dict[str, Any], attempt: dict[str, Any]) -> str:
        return ""  # the question is asked again

    def reconcile(self, settings: Settings, node: dict[str, Any], attempt: dict[str, Any]
                  ) -> pipeline.ExecOutcome | None:
        try:
            outcome = pipeline.ExecOutcome.stored(pipeline.load_run(settings, _name(attempt)))
        except (OSError, ValueError):
            return None
        return outcome if outcome is not None and outcome.base == attempt["base_sha"] else None

    def integrate(self, ctx: integrate.Context, node: dict[str, Any], attempt: dict[str, Any]) -> integrate.MergeResult:
        """Nothing to merge: the receipt says that the verified head has all of it."""
        ctx.check_lease()
        head = ctx.store.goal(ctx.goal)["verified_head"]
        with ctx.store.transaction(ctx.fence) as tx:
            tx.record_effect(f"merge:{ctx.goal}.{node['id']}", "verified", node=node["id"], sha=head)
            tx.set_node(node["id"], g.DONE, expect=g.MERGING, ended=tx.now)
        return integrate.MergeResult("merged", sha=head)

    def cleanup(self, settings: Settings, node: dict[str, Any], attempt: dict[str, Any]) -> None:
        self._remove(settings, _name(attempt))

    def _remove(self, settings: Settings, name: str) -> None:
        worktree, branch = gitops.worktree_names(settings, name)
        if gitops.path_occupied(worktree) or gitops.branch_exists(gitops._root(settings), branch):
            gitops.remove_worktree(settings, worktree, branch, force=True)


def _name(attempt: dict[str, Any]) -> str:
    return g.attempt_name(attempt["goal"], attempt["node"], attempt["n"])
