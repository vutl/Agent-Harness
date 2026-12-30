"""Durable goal and node state for the supervisor: SQLite (WAL), fencing tokens and leases.

The tables live in the same ``serve.db`` as the event inbox and are created with
``CREATE TABLE IF NOT EXISTS``. Nothing here reads or writes the inbox.

- A goal is owned through a **lease**: ``claim`` bumps a monotonic ``lease_token`` only when there
  is no lease or it has expired, and returns a ``Fence``.
- **Runner state writes** run in one ``BEGIN IMMEDIATE`` transaction that first checks the fence
  (``WHERE lease_owner=? AND lease_token=?``) and that the lease has not expired. A stale or
  expired fence raises ``FenceLost`` / ``LeaseLost`` and writes nothing.
- Node status changes are compare-and-set against a legal-transition table and append a
  ``node_events`` row.
- ``effects`` are receipts keyed by an idempotency key; they only move forward
  (``started`` → ``verified``).

Not exported from ``core/__init__``: this is supervisor machinery, not library API.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS goals (
    id TEXT PRIMARY KEY, spec TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT '',
    phase TEXT NOT NULL, graph TEXT NOT NULL DEFAULT '{}', graph_hash TEXT NOT NULL DEFAULT '',
    graph_version INTEGER NOT NULL DEFAULT 1, approved_hash TEXT, approval_id TEXT, approval_mode TEXT,
    base_sha TEXT, verified_head TEXT, budget TEXT NOT NULL DEFAULT '{}', usage TEXT NOT NULL DEFAULT '{}',
    baseline TEXT NOT NULL DEFAULT '{}',
    created REAL NOT NULL, updated REAL NOT NULL,
    lease_owner TEXT, lease_token INTEGER NOT NULL DEFAULT 0, lease_until REAL,
    cancel_requested REAL, idle REAL NOT NULL DEFAULT 0, idle_since REAL, wake_at REAL,
    delivery TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS nodes (
    goal TEXT NOT NULL, id TEXT NOT NULL, idx INTEGER NOT NULL, version INTEGER NOT NULL DEFAULT 1,
    kind TEXT NOT NULL, backend TEXT NOT NULL, role TEXT NOT NULL, spec TEXT NOT NULL DEFAULT '{}',
    params TEXT NOT NULL DEFAULT '{}', replaces TEXT, status TEXT NOT NULL DEFAULT 'pending',
    attempt INTEGER NOT NULL DEFAULT 0, idem_key TEXT, result TEXT NOT NULL DEFAULT '{}',
    pid INTEGER, pgid INTEGER, started REAL, ended REAL, pid_start TEXT,
    PRIMARY KEY (goal, id)
);
CREATE TABLE IF NOT EXISTS edges (
    goal TEXT NOT NULL, src TEXT NOT NULL, dst TEXT NOT NULL, kind TEXT NOT NULL,
    PRIMARY KEY (goal, src, dst, kind)
);
CREATE TABLE IF NOT EXISTS attempts (
    goal TEXT NOT NULL, node TEXT NOT NULL, n INTEGER NOT NULL, branch TEXT NOT NULL,
    base_sha TEXT, head_sha TEXT, status TEXT NOT NULL DEFAULT 'running', token INTEGER NOT NULL,
    outcome TEXT NOT NULL DEFAULT '{}', usage TEXT NOT NULL DEFAULT '{}', started REAL, ended REAL,
    PRIMARY KEY (goal, node, n)
);
CREATE TABLE IF NOT EXISTS effects (
    goal TEXT NOT NULL, node TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL, sha TEXT, fence INTEGER NOT NULL, ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS node_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, goal TEXT NOT NULL, node TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL DEFAULT '{}'
);
"""

NEW_COLUMNS = {
    "goals": {"cancel_requested": "REAL", "idle": "REAL NOT NULL DEFAULT 0", "idle_since": "REAL",
              "wake_at": "REAL", "delivery": "TEXT NOT NULL DEFAULT '{}'"},
    "nodes": {"pid_start": "TEXT"},
}

PENDING, RUNNING, VERIFYING, MERGING, DONE = "pending", "running", "verifying", "merging", "done"
FAILED, BUDGET_STOPPED, ENV_BLOCKED, NEEDS_HUMAN = "failed", "budget_stopped", "env_blocked", "needs_human"
QUOTA_PARKED, CANCELLED, SKIPPED, SUPERSEDED = "quota_parked", "cancelled", "skipped", "superseded"

NODE_STATUSES = frozenset({PENDING, RUNNING, VERIFYING, MERGING, DONE, FAILED, BUDGET_STOPPED, ENV_BLOCKED,
                           NEEDS_HUMAN, QUOTA_PARKED, CANCELLED, SKIPPED, SUPERSEDED})
TERMINAL = frozenset({DONE, FAILED, BUDGET_STOPPED, CANCELLED, SKIPPED, SUPERSEDED})
# A dependency in one of these states will never become ``done`` without human action.
UNFINISHABLE = frozenset({FAILED, BUDGET_STOPPED, ENV_BLOCKED, NEEDS_HUMAN, CANCELLED, SKIPPED, SUPERSEDED})
_ABANDON = {FAILED, BUDGET_STOPPED, ENV_BLOCKED, NEEDS_HUMAN, CANCELLED}
LEGAL = {
    # pending → failed: a node reset by resume whose attempts are already used up
    PENDING: {RUNNING, SKIPPED, CANCELLED, BUDGET_STOPPED, NEEDS_HUMAN, FAILED},
    RUNNING: {VERIFYING, PENDING, QUOTA_PARKED} | _ABANDON,
    VERIFYING: {MERGING, PENDING} | _ABANDON,
    MERGING: {DONE, PENDING} | _ABANDON,
    ENV_BLOCKED: {PENDING, CANCELLED},
    NEEDS_HUMAN: {PENDING, CANCELLED},
    QUOTA_PARKED: {RUNNING, PENDING} | _ABANDON,
}

PLAN, REVIEW, APPROVE, RUN, INTEGRATE, FINAL_VERIFY = "plan", "review", "approve", "run", "integrate", "final_verify"
# ``halted``: the runner stopped on an unexpected error. Not terminal: ``ah goal resume`` reconciles and continues.
HALTED = "halted"
# ``parked``: waiting for quota until ``wake_at``, with the work so far committed on the attempt branch.
PARKED = "parked"
READY, PARTIAL, GOAL_FAILED, GOAL_CANCELLED, GOAL_NEEDS_HUMAN = "ready", "partial", "failed", "cancelled", "needs_human"
PHASES = (PLAN, REVIEW, APPROVE, RUN, INTEGRATE, FINAL_VERIFY, HALTED, PARKED)
GOAL_TERMINAL = frozenset({READY, PARTIAL, GOAL_FAILED, GOAL_CANCELLED, GOAL_NEEDS_HUMAN})
RESUMABLE = frozenset({APPROVE, RUN, INTEGRATE, FINAL_VERIFY, HALTED, PARKED})

EFFECT_ORDER = {"started": 0, "verified": 1, "done": 2}
GOAL_FIELDS = frozenset({"status", "phase", "verified_head", "usage", "baseline", "budget", "graph_version",
                         "approved_hash", "approval_id", "wake_at", "delivery"})
NODE_FIELDS = frozenset({"result", "params", "pid", "pgid", "pid_start", "idem_key", "started", "ended"})
JSON_GOAL = ("graph", "budget", "usage", "baseline", "delivery")


class GraphError(ValueError):
    """An invalid task graph; ``errors`` lists every problem found."""

    def __init__(self, message: str | list[str]) -> None:
        self.errors = [message] if isinstance(message, str) else list(message)
        super().__init__("; ".join(self.errors))


class FenceLost(RuntimeError):
    """The caller no longer owns the goal lease (another owner reclaimed it)."""


class LeaseLost(FenceLost):
    """The caller's lease has expired."""


class CallCancelled(LeaseLost):
    """The owner of a call asked it to stop."""

    def __init__(self, message: str = "call cancelled", *, stdout: str = "", stderr: str = "") -> None:
        super().__init__(message)
        self.stdout, self.stderr = stdout, stderr


@dataclass
class GoalCancellation:
    lease_lost: bool = False
    requested: bool = False

    def is_set(self) -> bool:
        return self.lease_lost or self.requested


class LeaseHeld(RuntimeError):
    """The goal lease belongs to a live owner."""


class IllegalTransition(RuntimeError):
    pass


@dataclass(frozen=True)
class Fence:
    goal: str
    owner: str
    token: int


# --- names and keys ----------------------------------------------------------

def new_goal_id(now: float | None = None) -> str:
    return f"g{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{secrets.token_hex(2)}"


def attempt_name(goal: str, node: str, n: int) -> str:
    return f"{goal}.{node}.a{n}"


def attempt_branch(prefix: str, goal: str, node: str, n: int) -> str:
    return f"{prefix}{attempt_name(goal, node, n)}"


def idem_key(*parts: Any) -> str:
    """sha256 over the canonical JSON of ``parts``."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _row(row: sqlite3.Row | None, json_fields: tuple[str, ...] = ()) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    for key in json_fields:
        if key in data:
            data[key] = json.loads(data[key]) if data[key] else {}
    return data


NODE_JSON = ("spec", "params", "result")
ATTEMPT_JSON = ("outcome", "usage")


# --- transaction handle ------------------------------------------------------

class Tx:
    """Operations inside one fenced transaction (see ``GraphStore.transaction``)."""

    def __init__(self, store: GraphStore, db: sqlite3.Connection, fence: Fence, now: float) -> None:
        self.store, self.db, self.fence, self.now = store, db, fence, now

    # events
    def emit(self, kind: str, node: str = "", data: dict[str, Any] | None = None) -> None:
        self.db.execute("INSERT INTO node_events (goal, node, ts, kind, data) VALUES (?,?,?,?,?)",
                        (self.fence.goal, node, self.now, kind, _dump(data or {})))

    # goal
    def goal(self) -> dict[str, Any]:
        return _row(self.db.execute("SELECT * FROM goals WHERE id=?", (self.fence.goal,)).fetchone(),  # type: ignore[return-value]
                    JSON_GOAL)

    def set_goal(self, **fields: Any) -> None:
        unknown = fields.keys() - GOAL_FIELDS
        if unknown:
            raise ValueError(f"unknown goal fields: {sorted(unknown)}")
        if fields:
            columns = ", ".join(f"{key}=?" for key in fields)
            values = [_dump(value) if key in JSON_GOAL else value for key, value in fields.items()]
            self.db.execute(f"UPDATE goals SET {columns}, updated=? WHERE id=?", (*values, self.now, self.fence.goal))
        if "phase" in fields or "status" in fields:
            self.emit("goal", data={key: fields[key] for key in ("phase", "status") if key in fields})

    def set_phase(self, phase: str, status: str = "") -> None:
        current = self.db.execute("SELECT phase FROM goals WHERE id=?", (self.fence.goal,)).fetchone()["phase"]
        if current in GOAL_TERMINAL and phase != current:
            raise IllegalTransition(f"goal is already {current}")
        self.set_goal(phase=phase, status=status)

    def discard_goal(self) -> None:
        """Remove the goal and everything under it (a start that failed before any node existed)."""
        for table in ("effects", "attempts", "edges", "nodes", "node_events"):
            self.db.execute(f"DELETE FROM {table} WHERE goal=?", (self.fence.goal,))  # noqa: S608 (fixed names)
        self.db.execute("DELETE FROM goals WHERE id=?", (self.fence.goal,))

    # nodes
    def add_node(self, node_id: str, *, idx: int | None = None, kind: str, backend: str, role: str,
                 spec: dict[str, Any], params: dict[str, Any], replaces: str | None = None,
                 idem: str | None = None) -> None:
        if idx is None:
            idx = self.db.execute("SELECT COALESCE(MAX(idx), -1) + 1 FROM nodes WHERE goal=?",
                                  (self.fence.goal,)).fetchone()[0]
        self.db.execute(
            "INSERT INTO nodes (goal, id, idx, kind, backend, role, spec, params, replaces, idem_key) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (self.fence.goal, node_id, idx, kind, backend, role, _dump(spec), _dump(params), replaces, idem))
        self.emit("node_added", node_id, {"kind": kind, "replaces": replaces})

    def add_edge(self, src: str, dst: str, kind: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO edges (goal, src, dst, kind) VALUES (?,?,?,?)",
                        (self.fence.goal, src, dst, kind))

    def edges(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.db.execute(
            "SELECT src, dst, kind FROM edges WHERE goal=?", (self.fence.goal,))]

    def rewrite_deps(self, old: str, new: str) -> None:
        """Every dependent of ``old`` waits for ``new`` instead (the ``replaces`` rule)."""
        self.db.execute("UPDATE OR IGNORE edges SET src=? WHERE goal=? AND src=? AND kind IN ('dep','overlap')",
                        (new, self.fence.goal, old))
        self.db.execute("DELETE FROM edges WHERE goal=? AND src=? AND kind IN ('dep','overlap')",
                        (self.fence.goal, old))
        self.emit("deps_rewritten", new, {"from": old, "to": new})

    def set_node(self, node_id: str, status: str | None = None, *, expect: str | None = None,
                 **fields: Any) -> None:
        unknown = fields.keys() - NODE_FIELDS
        if unknown:
            raise ValueError(f"unknown node fields: {sorted(unknown)}")
        row = self.db.execute("SELECT status FROM nodes WHERE goal=? AND id=?", (self.fence.goal, node_id)).fetchone()
        if row is None:
            raise KeyError(f"no node {node_id!r}")
        current = row["status"]
        if expect is not None and current != expect:
            raise IllegalTransition(f"node {node_id}: expected {expect}, found {current}")
        assignments, values = [], []
        if status is not None and status != current:
            if status not in NODE_STATUSES or status not in LEGAL.get(current, set()):
                raise IllegalTransition(f"node {node_id}: {current} → {status}")
            assignments.append("status=?")
            values.append(status)
        for key, value in fields.items():
            assignments.append(f"{key}=?")
            values.append(_dump(value) if key in ("result", "params") else value)
        if not assignments:
            return
        cursor = self.db.execute(
            f"UPDATE nodes SET {', '.join(assignments)} WHERE goal=? AND id=? AND status=?",
            (*values, self.fence.goal, node_id, current))
        if cursor.rowcount != 1:
            raise IllegalTransition(f"node {node_id}: status changed concurrently")
        if status is not None and status != current:
            self.emit("node", node_id, {"from": current, "to": status})

    # effects
    def record_effect(self, key: str, state: str, *, node: str = "", kind: str = "", sha: str | None = None
                      ) -> dict[str, Any]:
        """Insert a receipt, or move it forward. The same key and state, or an older state, is a no-op."""
        if state not in EFFECT_ORDER:
            raise ValueError(f"unknown effect state {state!r}")
        existing = self.db.execute("SELECT * FROM effects WHERE key=?", (key,)).fetchone()
        if existing is None:
            self.db.execute("INSERT INTO effects (goal, node, kind, key, state, sha, fence, ts) "
                            "VALUES (?,?,?,?,?,?,?,?)",
                            (self.fence.goal, node, kind or key.split(":", 1)[0], key, state, sha,
                             self.fence.token, self.now))
            self.emit("effect", node, {"key": key, "state": state})
        elif EFFECT_ORDER[state] > EFFECT_ORDER[existing["state"]]:
            self.db.execute("UPDATE effects SET state=?, sha=COALESCE(?, sha), fence=?, ts=? WHERE key=?",
                            (state, sha, self.fence.token, self.now, key))
            self.emit("effect", node, {"key": key, "state": state})
        return dict(self.db.execute("SELECT * FROM effects WHERE key=?", (key,)).fetchone())

    # attempts
    def begin_attempt(self, node_id: str, n: int, *, base_sha: str, branch: str) -> dict[str, Any]:
        """Start attempt ``n`` (key ``dispatch:<goal>.<node>.a<n>``). Replaying it changes nothing."""
        row = self.db.execute("SELECT attempt FROM nodes WHERE goal=? AND id=?", (self.fence.goal, node_id)).fetchone()
        if row is None:
            raise KeyError(f"no node {node_id!r}")
        if n > row["attempt"] + 1:
            raise IllegalTransition(f"node {node_id}: attempt {n} skips {row['attempt'] + 1}")
        key = f"dispatch:{attempt_name(self.fence.goal, node_id, n)}"
        self.record_effect(key, "started", node=node_id, kind="dispatch")
        if n > row["attempt"]:
            self.db.execute(
                "INSERT OR IGNORE INTO attempts (goal, node, n, branch, base_sha, token, started) "
                "VALUES (?,?,?,?,?,?,?)",
                (self.fence.goal, node_id, n, branch, base_sha, self.fence.token, self.now))
            self.db.execute("UPDATE nodes SET attempt=?, started=COALESCE(started, ?) WHERE goal=? AND id=?",
                            (n, self.now, self.fence.goal, node_id))
            self.emit("attempt", node_id, {"n": n, "base_sha": base_sha})
        return dict(self.db.execute("SELECT * FROM attempts WHERE goal=? AND node=? AND n=?",
                                    (self.fence.goal, node_id, n)).fetchone())

    def attempt(self, node_id: str, n: int) -> dict[str, Any]:
        return _row(self.db.execute("SELECT * FROM attempts WHERE goal=? AND node=? AND n=?",  # type: ignore[return-value]
                                    (self.fence.goal, node_id, n)).fetchone(), ATTEMPT_JSON)

    def resume_attempt(self, node_id: str, n: int) -> None:
        """A parked attempt goes on under this fence; what it spent and why it stopped stay recorded."""
        self.db.execute("UPDATE attempts SET status=?, token=?, ended=NULL WHERE goal=? AND node=? AND n=?",
                        (RUNNING, self.fence.token, self.fence.goal, node_id, n))
        self.emit("attempt_resumed", node_id, {"n": n})

    def finish_attempt(self, node_id: str, n: int, *, status: str, head_sha: str | None,
                       outcome: dict[str, Any], usage: dict[str, Any]) -> None:
        self.db.execute(
            "UPDATE attempts SET status=?, head_sha=?, outcome=?, usage=?, ended=? WHERE goal=? AND node=? AND n=?",
            (status, head_sha, _dump(outcome), _dump(usage), self.now, self.fence.goal, node_id, n))
        self.emit("attempt_done", node_id, {"n": n, "status": status})


# --- store -------------------------------------------------------------------

class GraphStore:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        with self._db() as db:
            db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
            for table, columns in NEW_COLUMNS.items():
                present = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                for column, definition in columns.items():
                    if column not in present:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
            db.execute("COMMIT")

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    db.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)  # Two openers can contend while first switching to WAL.
            yield db
        finally:
            db.close()

    # --- goals and leases ------------------------------------------------------

    def create_goal(self, goal: str, *, spec: str, graph: dict[str, Any], graph_hash: str, approved_hash: str | None,
                    approval_mode: str, base_sha: str, budget: dict[str, Any], approval_id: str | None = None) -> None:
        now = self.clock()
        with self._db() as db:
            db.execute(
                "INSERT INTO goals (id, spec, phase, graph, graph_hash, approved_hash, approval_mode, approval_id, "
                "base_sha, verified_head, budget, created, updated, idle_since) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (goal, spec, APPROVE, _dump(graph), graph_hash, approved_hash, approval_mode, approval_id, base_sha,
                 base_sha, _dump(budget), now, now, now))  # idle until somebody claims it
            db.execute("INSERT INTO node_events (goal, node, ts, kind, data) VALUES (?,?,?,?,?)",
                       (goal, "", now, "goal_created", _dump({"graph_hash": graph_hash})))

    def claim(self, goal: str, owner: str, ttl: float) -> Fence:
        """Take the goal lease when there is none or it has expired; the token only ever grows."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                now = self.clock()
                row = db.execute("SELECT lease_owner, lease_token, lease_until, idle_since FROM goals WHERE id=?",
                                 (goal,)).fetchone()
                if row is None:
                    raise KeyError(f"no goal {goal!r}")
                if row["lease_owner"] is not None and row["lease_until"] is not None and row["lease_until"] > now:
                    until = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row["lease_until"]))
                    raise LeaseHeld(f"goal {goal} is leased until {until}")
                token = row["lease_token"] + 1
                idle_since = row["lease_until"] if row["lease_owner"] is not None else row["idle_since"]
                idle = max(0.0, now - idle_since) if idle_since is not None else 0.0
                db.execute("UPDATE goals SET lease_owner=?, lease_token=?, lease_until=?, updated=?, "
                           "idle=idle+?, idle_since=NULL WHERE id=?", (owner, token, now + ttl, now, idle, goal))
                db.execute("INSERT INTO node_events (goal, node, ts, kind, data) VALUES (?,?,?,?,?)",
                           (goal, "", now, "claim", _dump({"token": token})))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return Fence(goal, owner, token)

    def release(self, fence: Fence) -> None:
        """Give up a current lease and start the idle clock."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            db.execute("UPDATE goals SET lease_owner=NULL, lease_until=NULL, idle_since=? "
                       "WHERE id=? AND lease_owner=? AND lease_token=? AND lease_until>?",
                       (now, fence.goal, fence.owner, fence.token, now))
            db.execute("COMMIT")

    def request_cancel(self, goal: str) -> bool:
        """Record the first request and report whether the goal can still be cancelled."""
        with self._db() as db:
            terminal = tuple(sorted(GOAL_TERMINAL))
            placeholders = ",".join("?" for _ in terminal)
            cursor = db.execute(
                f"UPDATE goals SET cancel_requested=COALESCE(cancel_requested, ?) "
                f"WHERE id=? AND phase NOT IN ({placeholders})", (self.clock(), goal, *terminal))  # noqa: S608
            return cursor.rowcount == 1

    def _check(self, db: sqlite3.Connection, fence: Fence, now: float) -> None:
        cursor = db.execute("UPDATE goals SET updated=? WHERE id=? AND lease_owner=? AND lease_token=?",
                            (now, fence.goal, fence.owner, fence.token))
        if cursor.rowcount != 1:
            raise FenceLost(f"goal {fence.goal}: fence {fence.token} is no longer current")
        until = db.execute("SELECT lease_until FROM goals WHERE id=?", (fence.goal,)).fetchone()["lease_until"]
        if until is None or until <= now:
            raise LeaseLost(f"goal {fence.goal}: lease expired")

    @contextmanager
    def transaction(self, fence: Fence, *, after_cancel: bool = False) -> Iterator[Tx]:
        """One ``BEGIN IMMEDIATE`` critical section after a fence check. Keep it short: never around a model call.

        Refused with ``CallCancelled`` once a cancel request is recorded, so the runner decides nothing after it.
        ``after_cancel`` is for what a cancelled goal still needs: the lease check, repair, parking, the cancel itself.
        """
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                now = self.clock()
                self._check(db, fence, now)
                requested = db.execute("SELECT cancel_requested FROM goals WHERE id=?", (fence.goal,)).fetchone()[0]
                if requested is not None and not after_cancel:
                    raise CallCancelled(f"goal {fence.goal}: cancelled by request")
                yield Tx(self, db, fence, now)
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    def check(self, fence: Fence) -> None:
        with self.transaction(fence, after_cancel=True):
            pass

    def renew(self, fence: Fence, ttl: float) -> None:
        """Extend the lease; fails once it has expired (only ``claim`` reclaims)."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                now = self.clock()
                self._check(db, fence, now)
                db.execute("UPDATE goals SET lease_until=? WHERE id=?", (now + ttl, fence.goal))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    # --- reads -------------------------------------------------------------------

    def goal(self, goal: str) -> dict[str, Any] | None:
        with self._db() as db:
            return _row(db.execute("SELECT * FROM goals WHERE id=?", (goal,)).fetchone(), JSON_GOAL)

    def unfinished(self) -> list[dict[str, Any]]:
        """The goals that have not ended, oldest first."""
        with self._db() as db:
            rows = db.execute("SELECT * FROM goals ORDER BY created").fetchall()
        return [_row(row, JSON_GOAL) for row in rows if row["phase"] not in GOAL_TERMINAL]  # type: ignore[misc]

    def nodes(self, goal: str) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM nodes WHERE goal=? ORDER BY idx", (goal,)).fetchall()
        return [_row(row, NODE_JSON) for row in rows]  # type: ignore[misc]

    def node(self, goal: str, node: str) -> dict[str, Any] | None:
        with self._db() as db:
            return _row(db.execute("SELECT * FROM nodes WHERE goal=? AND id=?", (goal, node)).fetchone(), NODE_JSON)

    def edges(self, goal: str) -> list[dict[str, Any]]:
        with self._db() as db:
            return [dict(row) for row in db.execute(
                "SELECT src, dst, kind FROM edges WHERE goal=? ORDER BY src, dst, kind", (goal,))]

    def attempts(self, goal: str, node: str | None = None) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM attempts WHERE goal=?" + (" AND node=?" if node else "")
                              + " ORDER BY node, n", (goal, node) if node else (goal,)).fetchall()
        return [_row(row, ATTEMPT_JSON) for row in rows]  # type: ignore[misc]

    def attempt(self, goal: str, node: str, n: int) -> dict[str, Any] | None:
        with self._db() as db:
            return _row(db.execute("SELECT * FROM attempts WHERE goal=? AND node=? AND n=?",
                                   (goal, node, n)).fetchone(), ATTEMPT_JSON)

    def effect(self, key: str) -> dict[str, Any] | None:
        with self._db() as db:
            return _row(db.execute("SELECT * FROM effects WHERE key=?", (key,)).fetchone())

    def effects(self, goal: str) -> list[dict[str, Any]]:
        with self._db() as db:
            return [dict(row) for row in db.execute("SELECT * FROM effects WHERE goal=? ORDER BY ts, key", (goal,))]

    def events(self, goal: str, node: str | None = None) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM node_events WHERE goal=?" + (" AND node=?" if node else "")
                              + " ORDER BY seq", (goal, node) if node else (goal,)).fetchall()
        return [_row(row, ("data",)) for row in rows]  # type: ignore[misc]

    def claimed(self, goal: str) -> float:
        """When somebody last took the goal's lease (0: nobody yet)."""
        return max((event["ts"] for event in self.events(goal) if event["kind"] == "claim"), default=0.0)

    def progressed(self, goal: str) -> float:
        """When the goal last got somewhere: a task that ended, or a stop to wait for quota (0: not yet)."""
        for event in reversed(self.events(goal)):
            data = event["data"]
            if event["kind"] == "node" and data["to"] in TERMINAL or (
                    event["kind"] == "goal" and data.get("phase") == PARKED):
                return event["ts"]
        return 0.0

    # --- single-operation conveniences --------------------------------------------

    def record_effect(self, fence: Fence, key: str, state: str, **kwargs: Any) -> dict[str, Any]:
        with self.transaction(fence) as tx:
            return tx.record_effect(key, state, **kwargs)

    def begin_attempt(self, fence: Fence, node: str, n: int, *, base_sha: str, branch: str) -> dict[str, Any]:
        with self.transaction(fence) as tx:
            return tx.begin_attempt(node, n, base_sha=base_sha, branch=branch)
