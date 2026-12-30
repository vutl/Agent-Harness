"""One sentence → a reviewed task graph (``docs/SUPERVISOR.md``, "S2, part B").

The planner proposes, ``validate_graph`` decides what is allowed, another model reviews. Nothing starts here: a
graph runs only after a person approved its hash.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from . import budget, pipeline
from .config import PACKAGE_DIR, Settings
from .core.hostexec import reason_text
from .core.wrap import wrap_untrusted
from .decompose import ValidatedGraph, parse_graph, validate_graph
from .engines import QuotaExhausted

ANSWER_SCHEMA = PACKAGE_DIR / "schemas" / "task_plan.json"


@dataclass
class Proposal:
    """``ready``: valid and approved by the reviewer. ``unreviewed``: valid, but no reviewer was available.
    ``no_plan``: nothing to run, although ``graph.json`` in the run directory may hold a graph that was not approved."""

    status: str
    validated: ValidatedGraph | None = None
    reason: str = ""


def _data(text: str, tag: str) -> str:
    """``text`` as data for another agent, never cut: a reviewer would approve what it was not shown.

    An escape makes at most 5 characters of one, and a mark adds 19 to a line."""
    return wrap_untrusted(text, tag, 24 * len(text) + 1)


def _parse(answer: str, settings: Settings) -> ValidatedGraph:
    """The planner's flat answer as a validated graph: every task is a ``code`` node with the default role."""
    plan = parse_graph(answer)
    pipeline._validate(plan, json.loads(ANSWER_SCHEMA.read_text(encoding="utf-8")), "answer")
    for node in plan["nodes"]:
        node.update(kind="code", params={"write_set": node.pop("write_set")})
    return validate_graph(plan, settings)


def _feedback(answer: str, problems: str) -> str:
    return ("Your previous answer was not accepted. Answer again with the whole graph.\n"
            + _data(answer, "previous_answer") + "\n\n" + problems)


def review(settings: Settings, goal: str, validated: ValidatedGraph, *, run: pipeline.Run, round_number: int
           ) -> dict[str, Any] | None:
    """The reviewer's verdict on a graph, whoever wrote it; ``None`` when no reviewer is available."""
    text = pipeline.prompt("graph_review", settings, goal=_data(goal, "goal"),
                           graph=_data(json.dumps(validated.graph, indent=1), "graph"))
    try:
        verdict = pipeline.review_draft(settings, "graph_review", text, run=run, round_number=round_number)
    except QuotaExhausted as exc:
        run.log(f"graph review unavailable ({exc})")
        return None
    run.log(f"graph round {round_number}: {verdict['verdict']}, {len(pipeline.blocking(verdict))} blocking")
    return verdict


def propose(settings: Settings, goal: str, *, run: pipeline.Run) -> Proposal:
    """Plan, validate and review until the reviewer approves, at most ``[pipeline] plan_rounds`` times.

    An invalid answer goes back to the planner once in the whole proposal. A spent role budget is raised; the graphs
    are written by then."""
    if not settings.section("models").get("allowed"):  # no answer could be valid: do not pay for one
        return Proposal("no_plan", reason="[models] allowed is empty: set the model allowlist in the user config")
    protect = ", ".join(settings.protect() + list(settings.section("worktree").get("link") or []))
    rounds = int(settings.section("pipeline").get("plan_rounds", 2))
    feedback, repaired, round_number = "", False, 1
    while round_number <= rounds:
        text = pipeline.prompt("decompose", settings, goal=_data(goal, "goal"), feedback=feedback, protect=protect,
                               **budget.limits(settings))
        answer = pipeline.ask_planner(settings, "planner", text, run=run, schema=ANSWER_SCHEMA)
        if answer is None:
            return Proposal("no_plan", reason="no answer from the planner")
        try:
            validated = _parse(answer.text, settings)
        except (OSError, ValueError) as exc:
            problems = [reason_text(problem) for problem in getattr(exc, "errors", None) or [exc]]
            run.log(f"graph round {round_number}: invalid: " + "; ".join(problems))
            if repaired:
                return Proposal("no_plan", reason="the planner's graph was invalid twice: " + "; ".join(problems))
            repaired = True
            feedback = _feedback(answer.text, "Fix these problems:\n" + "\n".join(f"- {item}" for item in problems))
            continue
        graph = json.dumps(validated.graph, indent=1)
        run.save(f"graph.r{round_number}.json", graph)
        run.save("graph.json", graph)
        verdict = review(settings, goal, validated, run=run, round_number=round_number)
        if verdict is None:
            return Proposal("unreviewed", validated, "no reviewer was available")
        if pipeline.approved(verdict):
            return Proposal("ready", validated)
        feedback = _feedback(answer.text, pipeline.feedback_text(pipeline.review_findings(verdict)))
        round_number += 1
    return Proposal("no_plan", reason=f"the reviewer approved no graph in {rounds} round(s)")
