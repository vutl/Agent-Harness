"""Inbox, timers, outbox and approvals: the always-on service's durable state (one SQLite file).

Following the *always-on agents* pattern, nothing calls the agent directly. Sources write
**events** to the inbox (a chat message, a failed CI run, a due timer, an approval answer), and
one worker claims them under a lease and runs the agent. Between events nothing runs and no
model is called.

- Each event may carry a **dedupe key**: the same CI failure seen by every poll is one event.
- Pending events of the same **session** are claimed together, so a burst of messages is one run.
- A claim is a **lease**. If the worker dies, the lease expires and another worker retries.
- **Timers** are one-off (``at``) or repeating (``every`` seconds). When due, they become inbox
  events.
- The **outbox** holds what the user should see: outcomes and approval requests, not progress.
- An **approval** is a question with a durable id. Its answer becomes an inbox event that resumes
  the waiting session; other work goes on meanwhile.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    session TEXT,
    dedupe TEXT UNIQUE,
    payload TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',      -- pending, running, done, failed
    available_at REAL NOT NULL,
    created REAL NOT NULL,
    lease_owner TEXT,
    lease_until REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    result TEXT
);
CREATE INDEX IF NOT EXISTS inbox_ready ON inbox(status, available_at);
CREATE TABLE IF NOT EXISTS timers (
    name TEXT PRIMARY KEY,
    kind TEXT NOT NULL,                          -- at, every
    every REAL,
    next_due REAL NOT NULL,
    event_kind TEXT NOT NULL,
    session TEXT,
    payload TEXT NOT NULL DEFAULT '{}',
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,                          -- outcome, approval, error, reply
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    session TEXT,
    ref TEXT,
    created REAL NOT NULL,
    seen INTEGER NOT NULL DEFAULT 0,
    delivered INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    session TEXT NOT NULL,
    action TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',      -- pending, approved, denied, expired
    created REAL NOT NULL,
    decided REAL
);
"""

LEASE_SECONDS = 1800
MAX_ATTEMPTS = 3


def human_only(row: dict[str, Any] | None) -> bool:
    """True for an approval only a person at a terminal may approve (``ah approve``: a tty and the typed
    ``approve <id>``): running the repository's test command on the host (``host_tests``), any shell command an
    ``ah serve`` chat session asks about (a ``tool`` approval for ``bash`` or ``exec``; an older row with no
    tool name counts)
    and an ``edit``/``write`` the service marked ``human_only`` because the path is protected (git hooks and config,
    agent and shell config, CI workflows, ``.mcp.json``, a secret-looking file; see ``tools.needs_terminal``).
    Nothing that can reach the store or the web page approves them: the web page shows them and says where to
    answer."""
    if not row:
        return False
    if row["action"] == "host_tests":
        return True
    if row["action"] != "tool":
        return False
    detail = row.get("detail")
    if not isinstance(detail, dict):
        return True
    return detail.get("tool", "bash") in ("bash", "exec") or detail.get("human_only") is True


class ClaimLost(RuntimeError):
    """The event batch is no longer owned by this claim."""


@dataclass
class Event:
    id: int
    kind: str
    session: str | None
    payload: dict[str, Any]
    attempts: int
    created: float
    _owner: str | None = field(default=None, repr=False)


class EventStore:
    def __init__(self, path: Path, clock=time.time) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            yield db
        finally:
            db.close()

    # --- inbox ---------------------------------------------------------------------

    def put(self, kind: str, payload: dict[str, Any] | None = None, *, session: str | None = None,
            dedupe: str | None = None, at: float | None = None) -> int | None:
        """Add an event; None when an event with the same dedupe key exists already."""
        now = self.clock()
        with self._db() as db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO inbox (kind, session, dedupe, payload, available_at, created) "
                "VALUES (?,?,?,?,?,?)",
                (kind, session, dedupe, json.dumps(payload or {}), at if at is not None else now, now))
            return cursor.lastrowid if cursor.rowcount else None

    def claim(self, owner: str, lease: float = LEASE_SECONDS) -> list[Event]:
        """The oldest ready event and the other ready events of its session, leased to ``owner``."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            # Expired leases (a crashed worker) become claimable again.
            db.execute("UPDATE inbox SET status='pending', lease_owner=NULL, lease_until=NULL "
                       "WHERE status='running' AND lease_until <= ?", (now,))
            first = db.execute("SELECT * FROM inbox WHERE status='pending' AND available_at <= ? "
                               "ORDER BY available_at, id LIMIT 1", (now,)).fetchone()
            if first is None:
                db.execute("COMMIT")
                return []
            if first["session"]:
                rows = db.execute("SELECT * FROM inbox WHERE status='pending' AND available_at <= ? AND session=? "
                                  "ORDER BY id", (now, first["session"])).fetchall()
            else:
                rows = [first]
            ids = [row["id"] for row in rows]
            db.executemany("UPDATE inbox SET status='running', lease_owner=?, lease_until=?, attempts=attempts+1 "
                           "WHERE id=?", [(owner, now + lease, i) for i in ids])
            db.execute("COMMIT")
        return [Event(row["id"], row["kind"], row["session"], json.loads(row["payload"]), row["attempts"] + 1,
                      row["created"], owner) for row in rows]

    def _verify_claim(self, db: sqlite3.Connection, events: list[Event], now: float) -> None:
        for event in events:
            row = db.execute("SELECT 1 FROM inbox WHERE id=? AND status='running' AND lease_owner=? "
                             "AND attempts=? AND lease_until > ?",
                             (event.id, event._owner, event.attempts, now)).fetchone()
            if row is None:
                raise ClaimLost(f"stale or expired claim for event {event.id}")

    def renew(self, events: list[Event], lease: float = LEASE_SECONDS) -> None:
        """Renew an entire owned batch, or reject it without changing any event."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            self._verify_claim(db, events, now)
            db.executemany("UPDATE inbox SET lease_until=? WHERE id=?", [(now + lease, e.id) for e in events])
            db.execute("COMMIT")

    def finish(self, events: list[Event], result: str = "") -> None:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            self._verify_claim(db, events, self.clock())
            db.executemany("UPDATE inbox SET status='done', result=?, lease_owner=NULL, lease_until=NULL "
                           "WHERE id=?", [(result[:4000], e.id) for e in events])
            db.execute("COMMIT")

    def fail(self, events: list[Event], error: str, retry_in: float = 300) -> None:
        """Retry later, or give up after MAX_ATTEMPTS."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            self._verify_claim(db, events, now)
            for event in events:
                final = event.attempts >= MAX_ATTEMPTS
                db.execute("UPDATE inbox SET status=?, result=?, available_at=?, lease_owner=NULL, lease_until=NULL "
                           "WHERE id=?", ("failed" if final else "pending", error[:4000], now + retry_in, event.id))
            db.execute("COMMIT")

    def events(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM inbox" + (" WHERE status=?" if status else "") +
                              " ORDER BY id DESC LIMIT ?", ((status, limit) if status else (limit,))).fetchall()
        return [dict(row) | {"payload": json.loads(row["payload"])} for row in rows]

    def pending_count(self) -> int:
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM inbox WHERE status IN ('pending','running')").fetchone()[0]

    # --- timers --------------------------------------------------------------------

    def schedule(self, name: str, event_kind: str, payload: dict[str, Any] | None = None, *,
                 at: float | None = None, every: float | None = None, start: float | None = None,
                 session: str | None = None) -> None:
        """Add or replace the timer ``name``: once ``at`` a time, or ``every`` N seconds.

        A repeating timer first fires at ``start`` (default: one period from now), then every period.
        """
        if (at is None) == (every is None):
            raise ValueError("a timer needs exactly one of at= or every=")
        if every is not None and every < 60:
            raise ValueError("repeating timers run at most once a minute")
        if start is not None and every is None:
            raise ValueError("start= is for repeating timers; use at= for a one-off")
        now = self.clock()
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO timers "
                       "(name, kind, every, next_due, event_kind, session, payload, created) VALUES (?,?,?,?,?,?,?,?)",
                       (name, "at" if at is not None else "every", every,
                        at if at is not None else (start if start is not None else now + every),
                        event_kind, session, json.dumps(payload or {}), now))

    def cancel_timer(self, name: str) -> bool:
        with self._db() as db:
            return db.execute("DELETE FROM timers WHERE name=?", (name,)).rowcount > 0

    def timer(self, name: str) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM timers WHERE name=?", (name,)).fetchone()
        return dict(row) | {"payload": json.loads(row["payload"])} if row else None

    def timers(self) -> list[dict[str, Any]]:
        with self._db() as db:
            return [dict(row) | {"payload": json.loads(row["payload"])}
                    for row in db.execute("SELECT * FROM timers ORDER BY next_due")]

    def fire_due(self) -> int:
        """Turn due timers into inbox events; returns how many fired. Missed repeats fire once."""
        now = self.clock()
        fired = 0
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            for row in db.execute("SELECT * FROM timers WHERE next_due <= ?", (now,)).fetchall():
                db.execute("INSERT OR IGNORE INTO inbox (kind, session, dedupe, payload, available_at, created) "
                           "VALUES (?,?,?,?,?,?)",
                           (row["event_kind"], row["session"], f"timer:{row['name']}:{row['next_due']:.0f}",
                            row["payload"], now, now))
                fired += 1
                if row["kind"] == "at":
                    db.execute("DELETE FROM timers WHERE name=?", (row["name"],))
                else:
                    due = row["next_due"]
                    while due <= now:
                        due += row["every"]
                    db.execute("UPDATE timers SET next_due=? WHERE name=?", (due, row["name"]))
            db.execute("COMMIT")
        return fired

    def next_wake(self) -> float | None:
        """When the next timer or delayed event is due (None: nothing scheduled)."""
        with self._db() as db:
            timer = db.execute("SELECT MIN(next_due) FROM timers").fetchone()[0]
            event = db.execute("SELECT MIN(available_at) FROM inbox WHERE status='pending'").fetchone()[0]
        times = [t for t in (timer, event) if t is not None]
        return min(times) if times else None

    # --- outbox --------------------------------------------------------------------

    def notify(self, kind: str, title: str, body: str = "", *, session: str | None = None,
               ref: str | None = None, once: bool = False) -> int | None:
        """``once``: nothing when there is an entry with this ``ref`` already."""
        with self._db() as db:
            if once and db.execute("SELECT 1 FROM outbox WHERE ref=?", (ref,)).fetchone():
                return None
            return db.execute("INSERT INTO outbox (kind, title, body, session, ref, created) VALUES (?,?,?,?,?,?)",
                              (kind, title, body, session, ref, self.clock())).lastrowid

    def notifications(self, *, unseen: bool = False, limit: int = 30, mark_seen: bool = False) -> list[dict[str, Any]]:
        with self._db() as db:
            rows = [dict(row) for row in db.execute(
                "SELECT * FROM outbox" + (" WHERE seen=0" if unseen else "") + " ORDER BY id DESC LIMIT ?", (limit,))]
            if mark_seen and rows:
                db.executemany("UPDATE outbox SET seen=1 WHERE id=?", [(row["id"],) for row in rows])
        return rows

    def undelivered(self) -> list[dict[str, Any]]:
        with self._db() as db:
            return [dict(row) for row in db.execute("SELECT * FROM outbox WHERE delivered=0 ORDER BY id")]

    def mark_delivered(self, ids: list[int]) -> None:
        with self._db() as db:
            db.executemany("UPDATE outbox SET delivered=1 WHERE id=?", [(i,) for i in ids])

    def take_undelivered(self) -> list[dict[str, Any]]:
        """The entries that no desktop has shown, without questions answered meanwhile. Each is given out once, also
        to two processes that ask at the same time."""
        new = "FROM outbox WHERE delivered=0"
        with self._db() as db:
            if not db.execute(f"SELECT 1 {new} LIMIT 1").fetchone():
                return []
            db.execute("BEGIN IMMEDIATE")
            rows = [dict(row) for row in db.execute(
                f"SELECT * {new} AND (kind != 'approval' OR ref IN (SELECT id FROM approvals WHERE status='pending')) "
                "ORDER BY id")]
            db.execute("UPDATE outbox SET delivered=1 WHERE delivered=0")
            db.execute("COMMIT")
        return rows

    # --- approvals -----------------------------------------------------------------

    def request_approval(self, session: str, action: str, title: str, detail: dict[str, Any] | None = None) -> str:
        """Record a question and put it in the outbox; the session waits for ``decide``."""
        approval = uuid.uuid4().hex[:8]
        with self._db() as db:
            db.execute("INSERT INTO approvals (id, session, action, title, detail, created) VALUES (?,?,?,?,?,?)",
                       (approval, session, action, title, json.dumps(detail or {}), self.clock()))
        body = (detail or {}).get("summary", "")
        self.notify("approval", f"Approval needed [{approval}]: {title}",
                    f"{body}\n\nApprove: ah approve {approval}    Deny: ah deny {approval}".strip(),
                    session=session, ref=approval)
        return approval

    def approval(self, approval: str) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM approvals WHERE id=?", (approval,)).fetchone()
        return dict(row) | {"detail": json.loads(row["detail"])} if row else None

    def approvals(self, status: str | None = "pending") -> list[dict[str, Any]]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM approvals" + (" WHERE status=?" if status else "") +
                              " ORDER BY created DESC LIMIT 50", ((status,) if status else ())).fetchall()
        return [dict(row) | {"detail": json.loads(row["detail"])} for row in rows]

    def decide(self, approval: str, approved: bool, note: str = "", *, human: bool = False) -> bool:
        """Answer once; the answer becomes an inbox event for the waiting session.

        A ``human_only`` approval (running a repository's test command on the host, or a shell command an
        ``ah serve`` chat asks about) can only be approved with ``human=True``, which only the interactive
        ``ah approve`` passes (a tty and the typed confirmation); the web page cannot."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM approvals WHERE id=? AND status='pending'", (approval,)).fetchone()
            if row is not None and approved and not human and human_only(
                    {"action": row["action"], "detail": json.loads(row["detail"] or "{}")}):
                row = None
            if row is None:
                db.execute("COMMIT")
                return False
            db.execute("UPDATE approvals SET status=?, decided=? WHERE id=?",
                       ("approved" if approved else "denied", self.clock(), approval))
            now = self.clock()
            payload = {"approval": approval, "approved": approved, "action": row["action"], "note": note,
                       "detail": json.loads(row["detail"])}
            db.execute("INSERT OR IGNORE INTO inbox (kind, session, dedupe, payload, available_at, created) "
                       "VALUES (?,?,?,?,?,?)",
                       ("approval", row["session"], f"approval:{approval}", json.dumps(payload), now, now))
            db.execute("COMMIT")
        return True

    def cancel(self, approval: str) -> bool:
        """Withdraw a pending approval (the asker gave up). It becomes ``expired``, never ``approved``."""
        with self._db() as db:
            cursor = db.execute("UPDATE approvals SET status='expired', decided=? WHERE id=? AND status='pending'",
                                (self.clock(), approval))
        return cursor.rowcount > 0

    def expire(self, session: str, action: str) -> int:
        """Withdraw every pending approval of ``action`` asked in ``session`` (its run ended). Returns how many."""
        with self._db() as db:
            cursor = db.execute("UPDATE approvals SET status='expired', decided=? "
                                "WHERE session=? AND action=? AND status='pending'", (self.clock(), session, action))
        return cursor.rowcount
