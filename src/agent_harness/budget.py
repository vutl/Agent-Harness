"""Goal execution budget: limits (user layer ``[supervisor.budget]``) and how usage is checked against them.

Serial execution limits concurrency, not total spend, so every goal has bounded limits. A limit that
is hit stops dispatch; the goal ends ``needs_human`` with status ``budget:<limit>``.
"""

from __future__ import annotations

from typing import Any

from .config import Settings

LIMITS: dict[str, Any] = {
    "max_subtasks": 6,          # nodes in an approved graph
    "max_depth": 3,
    "max_fanout": 4,
    "max_nodes_total": 12,      # including fix nodes
    "max_model_calls": {"executor": 8, "reviewer": 8},
    "max_executor_rounds": 6,   # across all nodes
    "max_review_rounds": 6,     # across all nodes
    "max_wall_time": 3 * 3600,
    "max_tokens": None,         # quota tokens; enforced only for measurable (Codex --json) usage
}
OPTIONS: dict[str, Any] = {
    "node_rounds": 1,           # fix rounds per attempt: at most 1 + node_rounds executor rounds
    "max_attempts": 3,
    "lease_seconds": 180,
    "heartbeat_seconds": 60,
}


def _supervisor(settings: Settings) -> dict[str, Any]:
    return settings.section("supervisor")


def limits(settings: Settings) -> dict[str, Any]:
    configured = dict(_supervisor(settings).get("budget") or {})
    result = {**LIMITS, **{key: value for key, value in configured.items() if key in LIMITS}}
    calls = configured.get("max_model_calls")
    result["max_model_calls"] = {**LIMITS["max_model_calls"], **(calls if isinstance(calls, dict) else {})}
    return result


def goal_limits(settings: Settings, goal: dict[str, Any]) -> dict[str, Any]:
    """The limits a goal was approved with (its stored budget), not the current settings.

    Keys missing from an older stored budget take the built-in defaults. A goal without a stored
    budget falls back to the current settings.
    """
    stored = goal.get("budget") or {}
    if not stored:
        return limits(settings)
    calls = stored.get("max_model_calls")
    return {**LIMITS, **stored, "max_model_calls": {**LIMITS["max_model_calls"],
                                                    **(calls if isinstance(calls, dict) else {})}}


def option(settings: Settings, key: str) -> Any:
    value = _supervisor(settings).get(key, OPTIONS[key])
    return value if value is not None else OPTIONS[key]


KEEP_IGNORED = (".venv", "node_modules")


def keep_ignored(settings: Settings) -> list[str]:
    """Ignored paths that survive the clean of the integration worktree (user layer ``[supervisor] keep_ignored``)."""
    value = _supervisor(settings).get("keep_ignored")
    if value is None:
        return list(KEEP_IGNORED)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("[supervisor] keep_ignored must be a list of paths")
    return list(value)  # normalised (and empty entries dropped) where it is used


def empty_usage() -> dict[str, int]:
    return {"executor_calls": 0, "reviewer_calls": 0, "tokens_used": 0, "unmeasured_calls": 0}


def add_usage(usage: dict[str, int], executor_calls: int, reviewer_calls: int, tokens: int, unmeasured: int
              ) -> dict[str, int]:
    return {
        "executor_calls": usage.get("executor_calls", 0) + executor_calls,
        "reviewer_calls": usage.get("reviewer_calls", 0) + reviewer_calls,
        "tokens_used": usage.get("tokens_used", 0) + tokens,
        "unmeasured_calls": usage.get("unmeasured_calls", 0) + unmeasured,
    }


def elapsed(goal: dict[str, Any], now: float) -> float:
    return now - goal["created"] - goal["idle"]


def remaining(limit: dict[str, Any], usage: dict[str, int]) -> dict[str, int | None]:
    """What is left of each limit (``None``: unlimited)."""
    calls = limit["max_model_calls"]
    tokens = limit.get("max_tokens")
    return {
        "max_executor_rounds": limit["max_executor_rounds"] - usage.get("executor_calls", 0),
        "max_review_rounds": limit["max_review_rounds"] - usage.get("reviewer_calls", 0),
        "max_model_calls.executor": calls["executor"] - usage.get("executor_calls", 0),
        "max_model_calls.reviewer": calls["reviewer"] - usage.get("reviewer_calls", 0),
        "max_tokens": None if tokens is None else int(tokens) - usage.get("tokens_used", 0),
    }


def exhausted(limit: dict[str, Any], usage: dict[str, int], *, elapsed: float = 0.0, nodes_total: int = 0,
              adding_node: bool = False) -> str | None:
    """Name of the first limit with nothing left, or ``None``.

    ``adding_node`` also checks ``max_nodes_total`` for one more node (a fix node).
    """
    if elapsed >= limit["max_wall_time"]:
        return "max_wall_time"
    for name, left in remaining(limit, usage).items():
        if left is not None and left <= 0:
            return name.split(".")[0]
    if adding_node and nodes_total + 1 > limit["max_nodes_total"]:
        return "max_nodes_total"
    return None


def round_cap(limit: dict[str, Any], usage: dict[str, int], node_rounds: int) -> int:
    """``execute(max_rounds=...)``: ``max_rounds + 1`` executor calls must fit in every remaining limit.

    Call only after ``exhausted`` returned ``None`` (every remaining limit is at least 1).
    """
    left = remaining(limit, usage)
    caps = [left[name] - 1 for name in ("max_executor_rounds", "max_review_rounds", "max_model_calls.executor",
                                        "max_model_calls.reviewer")]
    return max(0, min(int(node_rounds), *caps))


def token_cap(limit: dict[str, Any], usage: dict[str, int]) -> int | None:
    return remaining(limit, usage)["max_tokens"]
