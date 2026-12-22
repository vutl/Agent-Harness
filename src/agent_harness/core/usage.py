"""Usage ledger: one row per model call, from any engine, surface or project.

Token fields are normalised across providers. ``input_tokens`` counts uncached input only;
cache reads and writes are separate. So, for every provider:

    cache hit rate = cache_read / (input + cache_read + cache_write)

Cost kinds:

- ``subscription`` / ``local``: subscription, OAuth route or local model; cost 0, tokens still counted.
- ``reported``: cost given by the engine.
- ``estimated``: cost from the price table.
- ``unknown``: no price; cost is NULL, never 0.

``list_cost_usd`` is what the call would cost at API prices, when known.

Applications use it directly:

    from agent_harness.core.usage import Ledger
    Ledger().record(surface="my-app", role="answer", engine="openai", model="gpt-x",
                    route="router", billing="subscription", input_tokens=1200, output_tokens=300)
"""

from __future__ import annotations

import datetime as dt
import fnmatch
import json
import sqlite3
import time
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from ..config import user_dir

TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
                "reasoning_tokens", "total_tokens")
TEXT_FIELDS = ("surface", "project", "session", "role", "engine", "model", "route", "billing")
FILTERS = ("surface", "project", "session", "role", "engine", "model", "route", "billing", "day")
COLUMNS = ("ts", "day", *TEXT_FIELDS, *TOKEN_FIELDS, "cost_usd", "list_cost_usd", "cost_kind", "seconds",
           "outcome")
SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL,
    surface TEXT, project TEXT, session TEXT, role TEXT, engine TEXT, model TEXT, route TEXT, billing TEXT,
    input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER, cache_write_tokens INTEGER,
    reasoning_tokens INTEGER, total_tokens INTEGER,
    cost_usd REAL, list_cost_usd REAL, cost_kind TEXT, seconds REAL, outcome TEXT);
CREATE INDEX IF NOT EXISTS calls_day ON calls(day);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""
PERIODS = ("day", "week", "month")
# Billing kinds with no per-call cost: subscription/OAuth routes and local models.
FREE_BILLING = ("subscription", "local")


def default_path() -> Path:
    return user_dir() / "state" / "usage.db"


def price_for(model: str | None, prices: dict[str, Any] | None) -> dict[str, float] | None:
    """USD per million tokens for ``model``: an exact key first, then the longest matching glob."""
    if not model or not prices:
        return None
    if model in prices:
        return prices[model]
    matches = [pattern for pattern in prices if fnmatch.fnmatchcase(model, pattern)]
    return prices[max(matches, key=len)] if matches else None


def estimate(row: dict[str, Any], price: dict[str, float] | None) -> float | None:
    """API-price cost of a call; None without a price or a token breakdown."""
    if not price or row.get("input_tokens") is None or row.get("output_tokens") is None:
        return None
    per = {"input_tokens": "input", "output_tokens": "output", "cache_read_tokens": "cache_read",
           "cache_write_tokens": "cache_write"}
    total = 0.0
    for field, key in per.items():
        tokens = row.get(field) or 0
        rate = price.get(key, price.get("input") if key == "cache_write" else None)
        if tokens and rate is None:
            return None
        total += tokens * (rate or 0) / 1_000_000
    return round(total, 6)


def period_start(period: str, now: float | None = None) -> float:
    """Local start of the current day, ISO week (Monday) or month."""
    if period not in PERIODS:
        raise ValueError(f"budget period must be one of {PERIODS}, not {period!r}")
    today = dt.datetime.fromtimestamp(now if now is not None else time.time()).date()
    if period == "week":
        today -= dt.timedelta(days=today.weekday())
    elif period == "month":
        today = today.replace(day=1)
    return dt.datetime.combine(today, dt.time()).timestamp()


def period_end(period: str, now: float | None = None) -> float:
    start = dt.datetime.fromtimestamp(period_start(period, now))
    if period == "day":
        end = start + dt.timedelta(days=1)
    elif period == "week":
        end = start + dt.timedelta(days=7)
    else:
        end = (start.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return end.timestamp()


def since_timestamp(value: str | None, now: float | None = None) -> float | None:
    """``today``, ``week``, ``month``, ``all`` / None, ``7d`` or an ISO date."""
    if value in (None, "", "all"):
        return None
    if value in ("today", "day"):
        return period_start("day", now)
    if value in ("week", "month"):
        return period_start(value, now)
    if value.endswith("d") and value[:-1].isdigit():
        return period_start("day", now) - (int(value[:-1]) - 1) * 86400
    return dt.datetime.fromisoformat(value).timestamp()


class Ledger:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path).expanduser() if path else default_path()

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(SCHEMA)
        return connection

    # --- writing -------------------------------------------------------------

    def record(self, *, prices: dict[str, Any] | None = None, reported_cost_usd: float | None = None,
               ts: float | None = None, **fields: Any) -> dict[str, Any]:
        """Record one call. Unknown keyword fields are rejected, so typos don't lose data."""
        unknown = set(fields) - set(TEXT_FIELDS) - set(TOKEN_FIELDS) - {"seconds", "outcome"}
        if unknown:
            raise TypeError(f"unknown usage fields: {', '.join(sorted(unknown))}")
        row: dict[str, Any] = {key: fields.get(key) for key in (*TEXT_FIELDS, *TOKEN_FIELDS, "seconds", "outcome")}
        row["ts"] = ts if ts is not None else time.time()
        row["day"] = dt.datetime.fromtimestamp(row["ts"]).date().isoformat()
        if row["total_tokens"] is None:
            parts = [row[k] for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")]
            if any(part is not None for part in parts):
                row["total_tokens"] = sum(part or 0 for part in parts)
        listed = estimate(row, price_for(row["model"], prices))
        if row["billing"] in FREE_BILLING:
            row.update(cost_usd=0.0, cost_kind=row["billing"], list_cost_usd=reported_cost_usd or listed)
        elif reported_cost_usd is not None:
            row.update(cost_usd=reported_cost_usd, cost_kind="reported", list_cost_usd=reported_cost_usd)
        elif listed is not None:
            row.update(cost_usd=listed, cost_kind="estimated", list_cost_usd=listed)
        else:
            row.update(cost_usd=None, cost_kind="unknown", list_cost_usd=None)
        with closing(self.connect()) as connection, connection:
            connection.execute(f"INSERT INTO calls ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                               [row[column] for column in COLUMNS])
        return row

    def import_jsonl(self, path: Path, *, billing_for: Any = None) -> int:
        """Import new lines of a v0.1 ``calls.jsonl`` log (older harness versions still append to it).

        Returns the rows added; the byte offset read so far is kept in ``meta``.
        """
        if not path.is_file():
            return 0
        with closing(self.connect()) as connection, connection:
            key = f"imported:{path.resolve()}"
            seen = connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            offset = int(seen[0]) if seen else 0
            size = path.stat().st_size
            if size == offset:
                return 0
            with open(path, "rb") as handle:
                handle.seek(offset if size > offset else 0)   # a truncated log is read again
                data = handle.read()
            complete = data[:data.rfind(b"\n") + 1]           # leave a half-written last line for later
            offset = (offset if size > offset else 0) + len(complete)
            rows = []
            for line in complete.decode("utf-8", errors="replace").splitlines():
                try:
                    old = json.loads(line)
                    ts = time.mktime(time.strptime(old["ts"], "%Y-%m-%dT%H:%M:%S"))
                except (ValueError, KeyError, TypeError):
                    continue
                billing = billing_for(old) if billing_for else None
                outcome = ("rate_limited" if old.get("rate_limited") else "auth_failed" if old.get("auth_failed")
                           else "ok" if old.get("ok") else "error")
                reported = old.get("cost_usd")
                row = {"ts": ts, "day": dt.datetime.fromtimestamp(ts).date().isoformat(), "surface": "cli",
                       "project": old.get("project"), "session": None, "role": old.get("role"),
                       "engine": old.get("engine"), "model": old.get("model"), "route": old.get("account"),
                       "billing": billing, "input_tokens": old.get("input_tokens"),
                       "output_tokens": old.get("output_tokens"),
                       "cache_read_tokens": old.get("cache_read_input_tokens"),
                       "cache_write_tokens": old.get("cache_creation_input_tokens"), "reasoning_tokens": None,
                       "total_tokens": old.get("tokens"), "seconds": old.get("seconds"), "outcome": outcome}
                if row["total_tokens"] is None and row["input_tokens"] is not None:
                    row["total_tokens"] = sum(row[k] or 0 for k in ("input_tokens", "output_tokens",
                                                                   "cache_read_tokens", "cache_write_tokens"))
                if billing in FREE_BILLING:
                    row.update(cost_usd=0.0, cost_kind=billing, list_cost_usd=reported)
                elif reported is not None:
                    row.update(cost_usd=reported, cost_kind="reported", list_cost_usd=reported)
                else:
                    row.update(cost_usd=None, cost_kind="unknown", list_cost_usd=None)
                rows.append([row[column] for column in COLUMNS])
            connection.executemany(
                f"INSERT INTO calls ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})", rows)
            connection.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(offset)))
        return len(rows)

    # --- reading -------------------------------------------------------------

    @staticmethod
    def _where(since: float | None, until: float | None, filters: dict[str, Any]) -> tuple[str, list[Any]]:
        clauses, values = [], []
        if since is not None:
            clauses.append("ts >= ?")
            values.append(since)
        if until is not None:
            clauses.append("ts < ?")
            values.append(until)
        for key, value in filters.items():
            if key not in FILTERS:
                raise ValueError(f"cannot filter usage by {key!r}")
            if value is not None:
                clauses.append(f"{key} GLOB ?")   # glob patterns, e.g. model="claude-*"
                values.append(str(value))
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", values

    def rows(self, *, since: float | None = None, until: float | None = None, limit: int | None = None,
             **filters: Any) -> list[dict[str, Any]]:
        where, values = self._where(since, until, filters)
        tail = f" ORDER BY ts DESC LIMIT {int(limit)}" if limit else " ORDER BY ts"
        with closing(self.connect()) as connection:
            return [dict(row) for row in connection.execute(f"SELECT * FROM calls{where}{tail}", values)]

    def summary(self, *, by: Iterable[str] = ("role",), since: float | None = None, until: float | None = None,
                **filters: Any) -> list[dict[str, Any]]:
        groups = list(by)
        if any(group not in FILTERS for group in groups):
            raise ValueError(f"cannot group usage by {groups}; choose from {', '.join(FILTERS)}")
        where, values = self._where(since, until, filters)
        select = ", ".join(groups + [
            "COUNT(*) AS calls",
            "SUM(input_tokens) AS input_tokens", "SUM(output_tokens) AS output_tokens",
            "SUM(cache_read_tokens) AS cache_read_tokens", "SUM(cache_write_tokens) AS cache_write_tokens",
            "SUM(total_tokens) AS total_tokens",
            "SUM(cost_usd) AS cost_usd", "SUM(cost_kind = 'unknown') AS unknown_cost_calls",
            "SUM(list_cost_usd) AS list_cost_usd",
            "SUM(outcome != 'ok') AS failed_calls",
            # hit rate only over calls that report a breakdown
            "SUM(CASE WHEN input_tokens IS NOT NULL THEN COALESCE(cache_read_tokens, 0) END) AS hit_read",
            "SUM(CASE WHEN input_tokens IS NOT NULL THEN input_tokens + COALESCE(cache_read_tokens, 0)"
            " + COALESCE(cache_write_tokens, 0) END) AS hit_base",
        ])
        group = f" GROUP BY {', '.join(groups)}" if groups else ""
        with closing(self.connect()) as connection:
            result = [dict(row) for row in connection.execute(
                f"SELECT {select} FROM calls{where}{group} ORDER BY SUM(total_tokens) DESC", values)]
        for row in result:
            read, base = row.pop("hit_read"), row.pop("hit_base")
            row["cache_hit_rate"] = round(read / base, 4) if base else None
        return result

    def spent(self, *, since: float, **filters: Any) -> tuple[int, float]:
        totals = self.summary(by=(), since=since, **filters)
        row = totals[0] if totals else {}
        return int(row.get("total_tokens") or 0), float(row.get("cost_usd") or 0.0)


# --- budgets -----------------------------------------------------------------

BUDGET_KEYS = ("surface", "project", "role", "engine", "model", "route")


def budget_applies(budget: dict[str, Any], call: dict[str, Any]) -> bool:
    return all(fnmatch.fnmatchcase(str(call.get(key) or ""), str(budget[key]))
               for key in BUDGET_KEYS if key in budget)


def budget_scope(budget: dict[str, Any]) -> str:
    return ", ".join(f"{key}={budget[key]}" for key in BUDGET_KEYS if key in budget) or "everything"


def budget_label(budget: dict[str, Any]) -> str:
    limits = " / ".join(x for x in (f"{budget['tokens']:,} tokens" if budget.get("tokens") else "",
                                    f"${budget['usd']:.2f}" if budget.get("usd") else "") if x)
    return f"{budget_scope(budget)} per {budget.get('period', 'day')}: {limits}"


def budget_usage(ledger: Ledger, budgets: Iterable[dict[str, Any]], call: dict[str, Any],
                 now: float | None = None) -> list[tuple[dict[str, Any], float]]:
    """(budget, fraction used) for every budget covering ``call``; fraction is the max over limits."""
    result = []
    for budget in budgets:
        if not budget_applies(budget, call):
            continue
        filters = {key: budget[key] for key in BUDGET_KEYS if key in budget}
        tokens, usd = ledger.spent(since=period_start(budget.get("period", "day"), now), **filters)
        fractions = [tokens / budget["tokens"] if budget.get("tokens") else 0.0,
                     usd / budget["usd"] if budget.get("usd") else 0.0]
        result.append((budget, max(fractions)))
    return result
