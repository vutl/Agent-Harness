"""Backend registry: what the scheduler may dispatch a node to.

The scheduler only talks to this interface. It has what the serial runner needs; a later slice adds
``quota_pools`` (shared quota, S2/S5).
"""

from __future__ import annotations

from typing import Any, Protocol

from ..core.graph import GraphError

# Named in the design but not built yet: a graph that uses them fails validation.
UNIMPLEMENTED = {"research": "S3", "browser": "later", "verification": "later", "data": "later",
                 "scheduled": "later", "human_approval": "later"}


class Backend(Protocol):
    name: str
    kinds: frozenset[str]
    params_schema: dict[str, Any]

    def resources(self, node: dict[str, Any]) -> set[str]:
        """Write resources of a node, used for overlap edges."""

    def run(self, settings: Any, node: dict[str, Any], **kwargs: Any) -> Any:
        """Run one attempt of the node."""

    def checkpoint(self, settings: Any, node: dict[str, Any], run: Any) -> str:
        """Save the work of an attempt that stopped for quota; returns the head it can go on from."""

    def resume_refusal(self, settings: Any, node: dict[str, Any], attempt: dict[str, Any]) -> str:
        """Why a parked attempt cannot go on from its checkpoint ("" when it can)."""

    def reconcile(self, settings: Any, node: dict[str, Any], attempt: dict[str, Any]) -> Any:
        """The outcome of an attempt that ended just before its runner died, or ``None``."""

    def integrate(self, ctx: Any, node: dict[str, Any], attempt: dict[str, Any]) -> Any:
        """Merge the attempt's result into the goal's verified state."""

    def cleanup(self, settings: Any, node: dict[str, Any], attempt: dict[str, Any]) -> None:
        """Remove the attempt's workspace."""


def get_backend(name: str) -> Backend:
    if name == "coding":
        from .coding import CodingBackend

        return CodingBackend()
    if name in UNIMPLEMENTED:
        raise GraphError(f"backend {name!r} is not implemented yet ({UNIMPLEMENTED[name]})")
    raise GraphError(f"unknown backend {name!r}")
