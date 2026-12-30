"""Who decides that a task graph may run: ``[supervisor] approve_plan``, read from the user layer only.

``always`` asks a person for every graph. ``risk_based`` starts a graph without asking when it stays inside
``[supervisor.auto_approve]``. What bounds a goal that nobody watches is the same in both: the sandbox, its budget,
the protected paths, and that nothing leaves the goal's own branch.
"""

from __future__ import annotations

from .config import Settings
from .decompose import ValidatedGraph

ACTION = "goal_plan"
AUTO = {"write": [], "max_nodes": 3}


def reasons(settings: Settings, validated: ValidatedGraph) -> list[str]:
    """Why a person has to approve this graph; empty when the limits the user set cover it."""
    supervisor = settings.section("supervisor")
    if supervisor["approve_plan"] == "always":
        return ['approve_plan is "always"']
    limit = {**AUTO, **supervisor.get("auto_approve", {})}
    places = [entry.strip("/") for entry in limit["write"]]
    found = [f"{node['id']} writes {entry}, outside [supervisor.auto_approve] write"
             for node in validated.nodes for entry in node["params"].get("write_set", [])
             if not any(place == "." or entry == place or entry.startswith(f"{place}/") for place in places)]
    if len(validated.nodes) > limit["max_nodes"]:
        found.append(f"{len(validated.nodes)} tasks, more than [supervisor.auto_approve] max_nodes "
                     f"({limit['max_nodes']})")
    return found
