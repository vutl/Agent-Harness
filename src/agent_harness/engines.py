"""Model calls through the vendor CLIs: ``codex exec`` and ``claude -p``.

Codex accounts rotate least-recently-used and cool down on usage limits; when
an engine is out of quota the role's ``fallback`` (usually the other engine)
takes over. Claude roles may run through an Anthropic-compatible gateway.
"""

from __future__ import annotations

import codecs
import contextlib
import fcntl
import glob
import json
import math
import os
import re
import secrets
import selectors
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import gitops
from .config import KNOWN_EFFORTS, ConfigError, Settings
from .core import providers, usage
from .core.agent import CODING_SYSTEM, Agent, Budget
from .core.cancel import Cancellation
from .core.graph import CallCancelled
from .core.tools import DEFAULT_POLICY, Context, kill_and_reap, tool_set, worker_process

DEFAULT_COOLDOWN_SECONDS = 20 * 60
NO_CREDITS_COOLDOWN_SECONDS = 6 * 3600
AUTH_COOLDOWN_SECONDS = 6 * 3600

_RATE_LIMIT_RE = re.compile(
    r"usage limit|rate[\s_-]?limit|too many requests|\b429\b|session limit|quota"
    r"|out of credits|requires usage credits|purchase more credits",
    re.IGNORECASE,
)
_NO_CREDITS_RE = re.compile(r"out of credits|requires usage credits", re.IGNORECASE)
_RESET_RE = re.compile(
    r"(?:resets?|try again)\s+(?:after|in)\s+"
    r"(?:(\d+)\s*h(?:ours?)?(?:\s*(\d+)\s*m(?:in(?:utes?)?)?)?|(\d+)\s*m(?:in(?:utes?)?)?)\b",
    re.ASCII | re.IGNORECASE,
)
_RESET_AT_RE = re.compile(
    r"try again at\s+([A-Z][a-z]{2})[a-z]*\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4}),?\s+(\d{1,2}):(\d{2})\s*([AP]M)",
    re.IGNORECASE,
)
# A revoked or expired login: park the account for hours instead of retrying.
_AUTH_ERROR_RE = re.compile(r"token_revoked|invalidated oauth token|401 Unauthorized|refresh token", re.IGNORECASE)
_lock = threading.Lock()

_BUNDLED = {
    "codex": [
        "~/.vscode/extensions/openai.chatgpt-*/bin/*/codex",
        "~/.cursor/extensions/openai.chatgpt-*/bin/*/codex",
    ],
    "claude": [
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude",
        "~/.cursor/extensions/anthropic.claude-code-*/resources/native-binary/claude",
        "~/.claude/local/claude",
    ],
}


class QuotaExhausted(RuntimeError):
    """Every account for an engine is cooling down, or a gateway failed."""

    def __init__(self, message: str, *, cause: str = "rate_limit", reset_at: float | None = None,
                 retry_at: float | None = None, usage: dict[str, int | None] | None = None):
        super().__init__(message)
        self.cause, self.reset_at, self.usage = cause, reset_at, usage
        self.retry_at = retry_at or reset_at  # when a call can be made again: a cooldown ends later than the reset


class BudgetExhausted(RuntimeError):
    def __init__(self, scope: str, period_end: float, *, fallback: bool = False, detail: str | None = None,
                 usage: dict[str, int | None] | None = None):
        super().__init__(f"budget reached: {detail or scope}")
        self.scope, self.period_end, self.fallback, self.usage = scope, period_end, fallback, usage
        self.retry_at: float | None = period_end


class WorkerBlocked(RuntimeError):
    """A worker was not started because the policy refuses its environment (nothing was spent, nothing ran)."""


def _budget_stop(budgets: list[dict[str, Any]], now: float) -> BudgetExhausted:
    return BudgetExhausted(
        "; ".join(dict.fromkeys(usage.budget_scope(budget) for budget in budgets)),
        max(usage.period_end(budget.get("period", "day"), now) for budget in budgets),
        fallback=all(budget.get("fallback") is True for budget in budgets),
        detail="; ".join(dict.fromkeys(usage.budget_label(budget) for budget in budgets)),
    )


def _reserve_logs(log_dir: Path, role: str, route: str, *, last_message: bool = False) -> tuple[Path, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    while True:
        milliseconds = int(time.time() * 1000)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(milliseconds // 1000))
        stem = f"{role}-{stamp}-{milliseconds % 1000:03d}-{route}-{secrets.token_hex(4)}"
        log_path, out_file = log_dir / f"{stem}.log", log_dir / f"{stem}.last.md"
        try:
            with log_path.open("x", encoding="utf-8"):
                pass
        except FileExistsError:
            continue
        if last_message:
            try:
                with out_file.open("x", encoding="utf-8"):
                    pass
            except OSError as exc:
                log_path.unlink()
                if isinstance(exc, FileExistsError):
                    continue
                raise
        return log_path, out_file


USAGE_KEYS = ("input", "output", "cached", "total")


def empty_usage() -> dict[str, int | None]:
    return {key: None for key in USAGE_KEYS}


def combine_usage(*items: dict[str, int | None] | Iterable[dict[str, int | None]],
                  ignore_empty: bool = True, keep_last: bool = True) -> dict[str, int | None]:
    if len(items) == 1 and not isinstance(items[0], dict):
        entries = [entry for entry in items[0] if isinstance(entry, dict)]
    else:
        entries = [item for item in items if isinstance(item, dict)]
    if not entries:
        return empty_usage()
    if ignore_empty:
        contributing = [
            entry for index, entry in enumerate(entries)
            if (keep_last and index == len(entries) - 1) or any(entry.get(key) is not None for key in USAGE_KEYS)
        ]
    else:
        contributing = entries
    if not contributing:
        return empty_usage()
    result: dict[str, int | None] = {}
    for key in USAGE_KEYS:
        values = [entry.get(key) for entry in contributing]
        result[key] = None if any(v is None for v in values) else sum(int(v) for v in values)
    return result


@dataclass
class CallResult:
    ok: bool
    text: str
    role: str
    model: str
    account: str | None
    seconds: float
    log_path: Path | None
    rate_limited: bool = False
    usage: dict[str, int | None] = field(default_factory=empty_usage)
    capped: bool = False  # the call was stopped because it reached its ``max_tokens`` cap


def quota_tokens(usage: dict[str, int | None]) -> int | None:
    """Quota-weighted tokens of one call: uncached input + output + 0.1 x cached input.

    ``None`` means the call is unmeasured: the usage carries neither input/output nor a total.
    Never a guess.
    """
    if usage.get("input") is not None and usage.get("output") is not None:
        return int(usage["input"]) + int(usage["output"]) + round(0.1 * int(usage.get("cached") or 0))
    total = usage.get("total")
    return int(total) if total is not None else None


def binary(settings: Settings, name: str) -> str:
    configured = str(settings.section("binaries").get(name, "auto"))
    if configured != "auto":
        return os.path.expanduser(configured)
    found = shutil.which(name)
    if found:
        return found
    matches = [path for pattern in _BUNDLED.get(name, []) for path in glob.glob(os.path.expanduser(pattern))]
    if not matches:
        raise FileNotFoundError(f"{name} CLI not found on PATH or in editor extensions; install it or set "
                                f"[binaries] {name} = \"/path/to/{name}\"")
    return max(matches, key=os.path.getmtime)


def accounts(settings: Settings) -> list[dict[str, str]]:
    """Configured Codex accounts that are logged in (default: $CODEX_HOME or ~/.codex)."""
    configured = settings.data.get("accounts") or [
        {"name": "default", "codex_home": os.environ.get("CODEX_HOME") or "~/.codex"}]
    result = []
    for account in configured:
        home = os.path.expanduser(account["codex_home"])
        if Path(home, "auth.json").exists():
            result.append({"name": account["name"], "codex_home": home})
    return result


def _check_cancel(cancel: Cancellation | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CallCancelled()


def run_cli(command: list[str], prompt: str, *, timeout: int, cwd: Path | None = None,
            env: dict[str, str] | None = None, on_child: Callable[[int], None] | None = None,
            max_output_chars: int | None = None,
            stop_when: Callable[[str], bool] | None = None, cancel: Cancellation | None = None) -> tuple[str, str, int]:
    """Run a vendor CLI with a hard wall-clock limit: (stdout, stderr, exit code).

    The CLI runs in its own process group and the whole group is killed on
    timeout, cancellation, output cap, or ``stop_when`` trigger/error. ``subprocess.run(timeout=...)``
    only kills the direct child, and a grandchild that keeps the pipes open makes
    it wait indefinitely.
    """
    _check_cancel(cancel)
    with worker_process(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        cwd=cwd, env=env) as process:
        if on_child is not None:
            on_child(process.pid)
        return _communicate_cli(process, prompt, timeout, max_output_chars, stop_when, cancel)


def _communicate_cli(process: subprocess.Popen[bytes], prompt: str, timeout: int, max_output_chars: int | None,
                     stop_when: Callable[[str], bool] | None, cancel: Cancellation | None) -> tuple[str, str, int]:
    prompt_bytes = prompt.encode("utf-8")
    stdin_offset = 0
    selector = selectors.DefaultSelector()
    out_decoder = codecs.getincrementaldecoder("utf-8")("replace")
    err_decoder = codecs.getincrementaldecoder("utf-8")("replace")
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    total_chars = 0
    line_buf = ""
    cap_reason: str | None = None
    timed_out = False

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            kill_and_reap(process)
            raise CallCancelled(stdout="".join(out_chunks), stderr="".join(err_chunks))

    def append_text(target: list[str], text: str) -> bool:
        nonlocal total_chars, cap_reason
        if not text:
            return True
        if max_output_chars is not None and total_chars + len(text) > max_output_chars:
            remaining = max(0, max_output_chars - total_chars)
            if remaining:
                target.append(text[:remaining])
                total_chars += remaining
            cap_reason = f"output exceeded {max_output_chars} chars"
            return False
        target.append(text)
        total_chars += len(text)
        return True

    def check_stop(line: str) -> bool:
        nonlocal cap_reason
        if stop_when is None:
            return False
        try:
            if stop_when(line):
                cap_reason = "stop condition reached"
                return True
        except Exception as exc:
            cap_reason = f"stop_when error: {exc}"
            return True
        return False

    def close_pipe(pipe: Any) -> None:
        if pipe is None:
            return
        with contextlib.suppress(KeyError, ValueError):
            selector.unregister(pipe)
        with contextlib.suppress(OSError):
            pipe.close()

    deadline = time.monotonic() + timeout
    try:
        if process.stdin is not None:
            if prompt_bytes:
                os.set_blocking(process.stdin.fileno(), False)
                selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
            else:
                with contextlib.suppress(OSError):
                    process.stdin.close()
        if process.stdout is not None:
            os.set_blocking(process.stdout.fileno(), False)
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        if process.stderr is not None:
            os.set_blocking(process.stderr.fileno(), False)
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")

        while selector.get_map():
            check_cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            events = selector.select(timeout=remaining if cancel is None else min(remaining, 0.5))
            if not events and cancel is None:
                timed_out = True
                break
            for key, _mask in events:
                tag = key.data
                if tag == "stdin":
                    try:
                        written = os.write(key.fd, memoryview(prompt_bytes)[stdin_offset:])
                        stdin_offset += written
                    except BlockingIOError:
                        continue
                    except OSError:
                        close_pipe(process.stdin)
                        continue
                    if stdin_offset >= len(prompt_bytes):
                        close_pipe(process.stdin)
                elif tag in ("stdout", "stderr"):
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    is_out = tag == "stdout"
                    decoder = out_decoder if is_out else err_decoder
                    target = out_chunks if is_out else err_chunks
                    if not chunk:
                        close_pipe(key.fileobj)
                        flushed = decoder.decode(b"", final=True)
                        if not append_text(target, flushed):
                            break
                        if is_out:
                            line_buf += flushed
                            if line_buf and check_stop(line_buf):
                                line_buf = ""
                                break
                            line_buf = ""
                        continue
                    decoded = decoder.decode(chunk, final=False)
                    if not append_text(target, decoded):
                        break
                    if is_out and stop_when is not None and decoded:
                        line_buf += decoded
                        while "\n" in line_buf:
                            line, line_buf = line_buf.split("\n", 1)
                            if check_stop(line):
                                break
                        if cap_reason is not None:
                            break
            if timed_out or cap_reason is not None:
                break
    finally:
        selector.close()

    check_cancel()
    if timed_out or cap_reason is not None:
        kill_and_reap(process)
        out = "".join(out_chunks)
        err = "".join(err_chunks)
        if timed_out:
            return out, f"TIMEOUT after {timeout}s\n{err}", -1
        return out, f"CAPPED: {cap_reason}\n{err}", -2

    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe is not None:
            with contextlib.suppress(OSError):
                pipe.close()
    while True:
        check_cancel()
        remaining = max(0.0, deadline - time.monotonic())
        try:
            code = process.wait(timeout=remaining if cancel is None else min(remaining, 0.5))
        except subprocess.TimeoutExpired:
            if cancel is not None and time.monotonic() < deadline:
                continue
            check_cancel()
            kill_and_reap(process)
            return "".join(out_chunks), f"TIMEOUT after {timeout}s\n{''.join(err_chunks)}", -1
        # The process is reaped: its group id may belong to another program now, so a late cancel kills nothing.
        return "".join(out_chunks), "".join(err_chunks), code


# --- shared state (cooldowns, call log) -------------------------------------

def _state_file(settings: Settings) -> Path:
    return settings.user_state_dir / "accounts.json"


def read_state(settings: Settings) -> dict[str, Any]:
    try:
        return json.loads(_state_file(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _update_state(settings: Settings, mutator: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    directory = settings.user_state_dir
    directory.mkdir(parents=True, exist_ok=True)
    with _lock, open(directory / "accounts.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_state(settings)
        if mutator(state):
            _state_file(settings).write_text(json.dumps(state, indent=1), encoding="utf-8")
        return state


def call_log_path(settings: Settings) -> Path:
    """The v0.1 JSONL call log; read once into the usage ledger."""
    return settings.user_state_dir / "calls.jsonl"


def billing(settings: Settings, engine: str, route: str | None) -> str:
    """"subscription" for CLI logins and gateways declared so; otherwise the configured kind or "api"."""
    if engine == "codex":
        account = next((a for a in settings.data.get("accounts") or [] if a.get("name") == route), {})
        return str(account.get("billing", "subscription"))
    if route and route.startswith("gateway:"):
        gateway = (settings.data.get("gateways") or {}).get(route.split(":", 1)[1]) or {}
        return str(gateway.get("billing", "api"))
    return "subscription"


def ledger(settings: Settings) -> usage.Ledger:
    book = usage.Ledger(settings.user_state_dir / "usage.db")
    book.import_jsonl(call_log_path(settings),
                      billing_for=lambda old: billing(settings, old.get("engine", ""), old.get("account")))
    return book


def _call_identity(settings: Settings, role: str, engine: str, model: str, route: str) -> dict[str, Any]:
    return {"surface": os.environ.get("AGENT_HARNESS_SURFACE", "cli"),
            "project": settings.root.name if settings.root else None,
            "role": role, "engine": engine, "model": model, "route": route}


def record_call(settings: Settings, identity: dict[str, Any], *, session: str | None, seconds: float,
                outcome: str, reported_cost_usd: float | None = None, **tokens: Any) -> None:
    ledger(settings).record(prices=settings.section("prices"), reported_cost_usd=reported_cost_usd,
                            billing=billing(settings, identity["engine"], identity["route"]),
                            session=session, seconds=seconds, outcome=outcome, **identity, **tokens)


_warned: set[str] = set()


def _exhausted_budgets(settings: Settings, identity: dict[str, Any], budgets: list[dict[str, Any]],
                       now: float | None = None) -> list[dict[str, Any]]:
    if not budgets:
        return []
    exhausted = []
    for budget, used in usage.budget_usage(ledger(settings), budgets, identity, now):
        label = usage.budget_label(budget)
        if used >= 1:
            exhausted.append(budget)
        elif used >= 0.8 and label not in _warned:
            _warned.add(label)
            print(f"budget warning: {used:.0%} of {label}", file=sys.stderr, flush=True)
    return exhausted


def over_budget(settings: Settings, identity: dict[str, Any]) -> dict[str, Any] | None:
    return next(iter(_exhausted_budgets(settings, identity, settings.data.get("budgets") or [])), None)


def _check_budget(settings: Settings, identity: dict[str, Any]) -> None:
    now = time.time()
    exhausted = _exhausted_budgets(settings, identity, settings.data.get("budgets") or [], now)
    if exhausted:
        raise _budget_stop(exhausted, now)


def pick_account(settings: Settings, identity: dict[str, Any] | None = None) -> dict[str, str]:
    """Least recently used account that is not cooling down; reserves it."""
    chosen: dict[str, str] = {}

    def reserve(state: dict[str, Any]) -> bool:
        now = time.time()
        budgets = (settings.data.get("budgets") or []) if identity is not None else []
        independent = _exhausted_budgets(settings, identity or {}, [b for b in budgets if "route" not in b], now)
        routes = [budget for budget in budgets if "route" in budget]
        eligible, blocked = [], []
        blocked_available = False
        # Inspect all routes even with a shared denial, so an overlapping budget
        # can veto fallback. No account is reserved until every limit is known.
        candidates = accounts(settings) if not independent or routes else []
        for account in candidates:
            slot = state.get(account["name"], {})
            exhausted = _exhausted_budgets(settings, {**(identity or {}), "route": account["name"]}, routes, now)
            if exhausted:
                blocked.extend(exhausted)
                blocked_available |= slot.get("cooldown_until", 0) <= now
            elif not independent:
                eligible.append((account, slot))
        usable = [account for account, slot in eligible if slot.get("cooldown_until", 0) <= now]
        if independent or (blocked and (not eligible or (blocked_available and not usable))):
            raise _budget_stop(independent + blocked, now)
        if not eligible:
            raise QuotaExhausted("no logged-in Codex account (run `codex login`, or set CODEX_HOME per [[accounts]])")

        if not usable:
            slots = [slot for _, slot in eligible]
            wake = min(slot["cooldown_until"] for slot in slots)
            resets = [reset for slot in slots if type(reset := slot.get("reset_at")) in (int, float)
                      and math.isfinite(reset)]
            raise QuotaExhausted(f"all Codex accounts cooling down until {time.ctime(wake)}",
                                 reset_at=min(resets, default=None), retry_at=wake)
        chosen.update(min(usable, key=lambda a: state.get(a["name"], {}).get("last_used", 0)))
        slot = state.setdefault(chosen["name"], {})
        changed = slot.get("last_used") != now
        slot["last_used"] = now
        return changed

    _update_state(settings, reserve)
    return chosen


def _quota_timing(text: str, now: float) -> tuple[float | None, int]:
    """Return the reported provider reset and the padded local cooldown in seconds."""
    match = _RESET_RE.search(text or "")
    if match:
        hours, minutes, minutes_only = match.groups()
        delay = int(hours or 0) * 3600 + int(minutes or minutes_only or 0) * 60
        return now + delay, delay + 30
    reset = None
    at = _RESET_AT_RE.search(text or "")
    if at:
        month, day, year, hour, minute, half = at.groups()
        try:
            stamp = time.strptime(f"{month} {day} {year} {hour}:{minute} {half}", "%b %d %Y %I:%M %p")
            reset = time.mktime(stamp)
        except (ValueError, OverflowError, OSError):
            pass
    if _NO_CREDITS_RE.search(text or ""):
        return reset, NO_CREDITS_COOLDOWN_SECONDS
    if reset is not None:
        return reset, max(60, int(reset - now) + 30)
    return None, DEFAULT_COOLDOWN_SECONDS


def cooldown_seconds(text: str) -> int:
    return _quota_timing(text, time.time())[1]


def mark_cooldown(settings: Settings, account_name: str, text: str, seconds: int | None = None,
                  *, failed_at: float | None = None) -> None:
    now = time.time() if failed_at is None else failed_at
    reset, cooldown = _quota_timing(text, now) if seconds is None else (None, seconds)
    until = now + cooldown

    def apply(state: dict[str, Any]) -> bool:
        slot = state.setdefault(account_name, {})
        before = slot.copy()
        slot["cooldown_until"] = until
        if reset is None:
            slot.pop("reset_at", None)
        else:
            slot["reset_at"] = reset
        return slot != before

    _update_state(settings, apply)


_TOKENS_USED_RE = re.compile(r"tokens used\s*\n\s*([\d,]+)", re.IGNORECASE)


def codex_tokens(output: str) -> int | None:
    """Total tokens Codex reports at the end of a session ("tokens used\\n96,489")."""
    matches = _TOKENS_USED_RE.findall(output or "")
    return int(matches[-1].replace(",", "")) if matches else None


def _opt_int(mapping: dict[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    if value is None or isinstance(value, bool):
        return None
    return int(value)


def _codex_turn_counts(output: str) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for line in (output or "").splitlines():
        if not line.startswith("{") or '"turn.completed"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and isinstance(event.get("usage"), dict):
            turns.append(event["usage"])
    return turns


def codex_usage(output: str) -> dict[str, int]:
    """Ledger token fields from ``codex exec --json`` events, summed over turns.

    Codex reports input including cached tokens (OpenAI convention); the ledger counts
    uncached input separately. Falls back to the plain "tokens used" total.
    """
    totals: dict[str, int] = {}
    for counts in _codex_turn_counts(output):
        cached = int(counts.get("cached_input_tokens") or 0)
        written = int(counts.get("cache_write_input_tokens") or 0)
        for field_name, value in (("input_tokens", int(counts.get("input_tokens") or 0) - cached - written),
                                  ("cache_read_tokens", cached), ("cache_write_tokens", written),
                                  ("output_tokens", int(counts.get("output_tokens") or 0)),
                                  ("reasoning_tokens", int(counts.get("reasoning_output_tokens") or 0))):
            totals[field_name] = totals.get(field_name, 0) + max(value, 0)
    if not totals:
        total = codex_tokens(output)
        return {"total_tokens": total} if total is not None else {}
    return totals


def codex_call_usage(output: str) -> dict[str, int | None]:
    """4-key CallResult usage from Codex JSONL events and/or session footer."""
    turns = _codex_turn_counts(output)
    total = codex_tokens(output)
    if not turns:
        return {"input": None, "output": None, "cached": None, "total": total}
    turn_dicts: list[dict[str, int | None]] = []
    for counts in turns:
        raw_in = _opt_int(counts, "input_tokens")
        cached = _opt_int(counts, "cached_input_tokens")
        written = _opt_int(counts, "cache_write_input_tokens")
        uncached = None if raw_in is None else max(0, raw_in - (cached or 0) - (written or 0))
        turn_dicts.append({
            "input": uncached,
            "output": _opt_int(counts, "output_tokens"),
            "cached": cached,
            "total": None,
        })
    combined = combine_usage(turn_dicts, keep_last=True)
    combined["total"] = total
    return combined


def _claude_call_usage(reported: dict[str, Any]) -> dict[str, int | None]:
    return {
        "input": _opt_int(reported, "input_tokens"),
        "output": _opt_int(reported, "output_tokens"),
        "cached": _opt_int(reported, "cache_read_tokens"),
        "total": None,
    }


def parse_claude_json(raw: str) -> tuple[str, dict[str, Any], bool]:
    """(result text, usage, is_error) from ``claude -p --output-format json``.
    Falls back to the raw text when the output is not that JSON."""
    try:
        data = json.loads(raw[raw.index("{"):]) if "{" in raw else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or "result" not in data:
        return raw, {}, False
    counts = data.get("usage") or {}
    names = {"input_tokens": "input_tokens", "cache_read_input_tokens": "cache_read_tokens",
             "cache_creation_input_tokens": "cache_write_tokens", "output_tokens": "output_tokens"}
    summary = {name: counts[key] for key, name in names.items() if counts.get(key) is not None}
    if data.get("total_cost_usd") is not None:
        summary["cost_usd"] = data["total_cost_usd"]
    return str(data.get("result") or ""), summary, bool(data.get("is_error"))


def _record_cancelled_cli(settings: Settings, identity: dict[str, Any], log_path: Path, started: float,
                          stopped: CallCancelled) -> None:
    with contextlib.suppress(OSError):
        log_path.write_text(f"{stopped.stdout}\n{stopped.stderr}", encoding="utf-8")
    reported = {}
    with contextlib.suppress(AttributeError, ValueError, TypeError):
        if identity["engine"] == "codex":
            reported = codex_usage(stopped.stdout)
        else:
            _, reported, _ = parse_claude_json(stopped.stdout)
    with contextlib.suppress(sqlite3.Error, OSError, TypeError):
        record_call(settings, identity, session=log_path.parent.name, seconds=round(time.time() - started, 1),
                    outcome="cancelled", reported_cost_usd=reported.pop("cost_usd", None), **reported)


# --- codex -------------------------------------------------------------------

def _project_mcp_servers(settings: Settings, cwd: Path | None = None) -> list[str]:
    """Names of the MCP servers a project ``.codex/config.toml`` declares: the main checkout's and the one in the
    worker's own working directory (a worktree's copy is the agent's to write, and Codex reads it too)."""
    import tomllib

    roots = [path for path in (settings.root, cwd) if path is not None]
    names: set[str] = set()
    for root in roots:
        try:
            with open(Path(root) / ".codex" / "config.toml", "rb") as handle:
                servers = tomllib.load(handle).get("mcp_servers")
        except (OSError, tomllib.TOMLDecodeError):
            continue
        if isinstance(servers, dict):
            names.update(str(name) for name in servers)
    return sorted(names)


def _has_codex_dir(directory: Path | None) -> bool:
    """A ``.codex`` entry (any kind, any letter case) directly in ``directory``."""
    if directory is None:
        return False
    try:
        with os.scandir(directory) as entries:
            return any(entry.name.casefold() == ".codex" for entry in entries)
    except OSError:
        return False


def codex_config_refusal(settings: Settings, cwd: Path | None) -> str:
    """Why a Codex worker must not start in ``cwd``, or ``""``.

    ``--ignore-user-config`` (the default) keeps Codex from loading ``$CODEX_HOME/config.toml`` and, probed on
    codex-cli 0.179.0, from loading any project-local configuration either: Codex prints "Untrusted project-local
    configuration is disabled" and starts no project MCP server, hook or notify program, even in a worktree of a
    trusted repository. Without the flag a project ``.codex/`` (config, hooks, MCP servers) is loaded: a project MCP
    server was started. With ``[codex] ignore_user_config = false`` the user has chosen to run Codex with its own
    configuration, and a ``.codex/`` in the main checkout or in the worktree (a file the repository, or an agent,
    wrote) would be run with it: the worker is not started. (The ``-c`` overrides ``codex_command`` adds for
    project MCP servers and ``notify`` stay as a second layer, in case a Codex version loads more.)"""
    if settings.section("codex").get("ignore_user_config", True):
        return ""
    found = [str(root) for root in (settings.root, cwd) if _has_codex_dir(None if root is None else Path(root))]
    if not found:
        return ""
    return ("refusing to start a Codex worker: [codex] ignore_user_config is false and a .codex/ directory exists in "
            + " and ".join(dict.fromkeys(found))
            + "; a project .codex/ can name hooks and MCP servers that would run on this machine. Remove it, or "
              "set ignore_user_config = true (the default)")


PLAIN_MCP_NAME = re.compile(r"[A-Za-z0-9_-]+")


def codex_mcp_refusal(settings: Settings, cwd: Path | None, allowed: Iterable[str] = ()) -> str:
    """Why a Codex worker must not start because of a project MCP server's name, or ``""``.

    A server is switched off with ``-c mcp_servers.NAME={...enabled = false}``. Probed on codex-cli 0.179.0 this works
    only with a **bare** key: ``mcp_servers."NAME"={...}`` (a quoted key) did not stop the server from starting. A bare
    key can carry only ``[A-Za-z0-9_-]``, so a project server (not named by the role in ``mcp``) whose name has any
    other character cannot be switched off, and the worker is not started."""
    kept = set(allowed)
    odd = [name for name in _project_mcp_servers(settings, cwd)
           if name not in kept and not PLAIN_MCP_NAME.fullmatch(name)]
    if not odd:
        return ""
    return ("refusing to start a Codex worker: a project .codex/config.toml declares an MCP server whose name has "
            "characters other than letters, digits, '_' and '-' (" + ", ".join(json.dumps(name) for name in odd)
            + "), and Codex can only be told to disable such a server with a quoted key, which it does not honour; "
              "rename the server or remove it")


def codex_roles_refusal(settings: Settings, cwd: Path | None, roles: Iterable[str]) -> str:
    """The config or MCP-name refusal when any of ``roles`` runs on the Codex engine, else ``""``."""
    for name in roles:
        try:
            role = settings.role(name)
        except ConfigError:
            continue
        if role.get("engine", "codex") == "codex":
            return codex_config_refusal(settings, cwd) or codex_mcp_refusal(settings, cwd, role.get("mcp") or [])
    return ""


def _rev_parse_path(cwd: Path, flag: str) -> Path | None:
    # Through ``gitops.git_process``: in a worktree the call is pinned to the git directory git registered for it,
    # never to whatever the worktree's own ``.git`` pointer says (B2). A tampered worktree raises ``GitTamperError``.
    try:
        done = gitops.git_process("rev-parse", "--path-format=absolute", flag, cwd=cwd)
    except (OSError, ValueError):
        return None
    out = done.stdout.strip()
    return Path(out).resolve() if done.returncode == 0 and out else None


def _case_insensitive() -> bool:
    """macOS volumes are case-insensitive by default: ``.GIT`` is the git directory there."""
    return sys.platform == "darwin"


def _path_parts(path: Path) -> tuple[str, ...]:
    return tuple(part.casefold() for part in path.parts) if _case_insensitive() else path.parts


def _safe_add_dirs(settings: Settings, cwd: Path, add_dirs: list[Path]) -> list[Path]:
    """Drop ``--add-dir`` paths that would give a worker write access to the repository's git directory.

    A worker that can write ``<common>/worktrees/<name>/commondir`` can point the harness's own git calls at
    a crafted git directory, and ``git add`` then runs that directory's ``filter.*`` config: host code
    execution. So nothing equal to, containing or inside the common git dir passes, and that includes a linked
    worktree's own git dir ``<common>/worktrees/<name>``: it is inside the common one and is treated the same.
    Outside a git repository the main checkout's ``.git`` is still refused. Paths compare case-insensitively
    on macOS. With nothing to check no git process is started."""
    if not add_dirs:
        return []
    guards: list[Path] = []
    common = _rev_parse_path(cwd, "--git-common-dir")
    if common is not None:
        guards.append(common)
    if settings.root is not None and (settings.root / ".git").exists():
        guards.append((settings.root / ".git").resolve())
    guard_parts = [_path_parts(guard) for guard in guards]
    kept = []
    for directory in add_dirs:
        parts = _path_parts(Path(directory).resolve())
        if not any(parts[:len(guard)] == guard or guard[:len(parts)] == parts for guard in guard_parts):
            kept.append(directory)
    return kept


def codex_command(settings: Settings, config: dict[str, Any], *, cwd: Path, out_file: Path,
                  schema: Path | None, add_dirs: list[Path]) -> list[str]:
    command = [binary(settings, "codex")]
    if config.get("web"):
        command.append("--search")  # a global flag: it must precede `exec`
    sandbox = config.get("sandbox", "read-only")
    effort = config.get("effort", "medium")
    if effort not in KNOWN_EFFORTS:  # interpolated into a `-c` TOML value: only known words get through
        raise ConfigError(f"invalid effort {effort!r}; expected one of {', '.join(KNOWN_EFFORTS)}")
    command += [
        "exec", "-m", config["model"], "-s", sandbox,
        "-c", f'model_reasoning_effort="{effort}"',
        "-C", str(cwd), "-o", str(out_file), "--skip-git-repo-check",
        "--json",   # events carry per-turn token usage, including cached input
        "-c", "notify=[]",   # no notify program: a config (user or project) cannot make a worker run one on the host
    ]
    if sandbox == "read-only":
        command.append("--ephemeral")
    if settings.section("codex").get("ignore_user_config", True):
        command.append("--ignore-user-config")
    allowed = set(config.get("mcp") or [])
    if refusal := codex_mcp_refusal(settings, cwd, allowed):
        raise WorkerBlocked(refusal)
    for server in _project_mcp_servers(settings, cwd):
        if server not in allowed:
            # A bare key: Codex ignores `mcp_servers."NAME"=...` (probed, codex-cli 0.179.0). Only names of
            # [A-Za-z0-9_-] reach here (``codex_mcp_refusal``), so the key can neither be split nor end early.
            command += ["-c", f'mcp_servers.{server}={{ command = "true", enabled = false }}']
    if schema:
        command += ["--output-schema", str(schema)]
    for directory in _safe_add_dirs(settings, cwd, add_dirs):
        command += ["--add-dir", str(directory)]
    command.append("-")
    return command


def _make_codex_token_stopper(limit: int, totals: list[int]) -> Callable[[str], bool]:
    def stop_when(line: str) -> bool:
        if not line.startswith("{") or '"turn.completed"' not in line:
            return False
        try:
            event = json.loads(line)
        except ValueError:
            return False
        if not isinstance(event, dict) or event.get("type") != "turn.completed":
            return False
        counts = event.get("usage")
        if not isinstance(counts, dict):
            return False
        turn_tokens = int(counts.get("input_tokens") or 0) + int(counts.get("output_tokens") or 0)
        totals[0] += max(0, turn_tokens)
        return totals[0] >= limit

    return stop_when


def run_codex(settings: Settings, role: str, prompt: str, *, cwd: Path, log_dir: Path,
              schema: Path | None = None, timeout: int = 3600, wait_for_quota: bool = True,
              add_dirs: list[Path] | None = None, on_child: Callable[[int], None] | None = None,
              max_tokens: int | None = None, cancel: Cancellation | None = None) -> CallResult:
    _check_cancel(cancel)
    config = settings.role(role)
    if refusal := codex_config_refusal(settings, cwd) or codex_mcp_refusal(settings, cwd, config.get("mcp") or []):
        raise WorkerBlocked(refusal)
    identity = _call_identity(settings, role, "codex", config["model"], None)
    attempt_usages: list[dict[str, int | None]] = []
    seen_tokens = [0]
    stopper = _make_codex_token_stopper(max_tokens, seen_tokens) if max_tokens is not None else None
    while True:
        _check_cancel(cancel)
        try:
            account = pick_account(settings, identity)
        except QuotaExhausted as exc:
            if not wait_for_quota:
                if attempt_usages:
                    exc.usage = combine_usage(attempt_usages, keep_last=False)
                raise
            if cancel is None:
                time.sleep(120)
            else:
                deadline = time.monotonic() + 120
                while (remaining := deadline - time.monotonic()) > 0:
                    _check_cancel(cancel)
                    time.sleep(min(remaining, 0.5))
            continue
        except BudgetExhausted as exc:
            if attempt_usages:
                exc.usage = combine_usage(attempt_usages, keep_last=False)
            raise
        log_path, out_file = _reserve_logs(log_dir, role, account["name"], last_message=True)
        command = codex_command(settings, config, cwd=cwd, out_file=out_file, schema=schema, add_dirs=add_dirs or [])
        started = time.time()
        env = {**os.environ, "CODEX_HOME": account["codex_home"]}
        cli_kwargs: dict[str, Any] = {"cancel": cancel} if cancel is not None else {}
        if on_child is not None:
            cli_kwargs["on_child"] = on_child
        if stopper is not None:
            cli_kwargs["stop_when"] = stopper
        _check_cancel(cancel)
        try:
            out, err, code = run_cli(command, prompt, timeout=timeout, env=env, **cli_kwargs)
        except CallCancelled as exc:
            _record_cancelled_cli(settings, {**identity, "route": account["name"]}, log_path, started, exc)
            raise
        finished = time.time()
        output = out + "\n" + err
        log_path.write_text(output, encoding="utf-8")
        text = out_file.read_text(encoding="utf-8") if out_file.exists() else ""
        seconds = round(finished - started, 1)
        capped = code == -2
        limited = not capped and code != 0 and bool(_RATE_LIMIT_RE.search(output))
        auth_failed = not capped and not text.strip() and bool(_AUTH_ERROR_RE.search(output))
        attempt_usage = codex_call_usage(out)
        attempt_usages.append(attempt_usage)
        record_call(settings, {**identity, "route": account["name"]}, session=log_dir.name, seconds=seconds,
                    outcome=("rate_limited" if limited else "auth_failed" if auth_failed
                             else "ok" if code == 0 and text.strip() else "error"),
                    **codex_usage(out))
        if auth_failed:
            mark_cooldown(settings, account["name"], output, AUTH_COOLDOWN_SECONDS, failed_at=finished)
            continue
        if limited:
            mark_cooldown(settings, account["name"], output, failed_at=finished)
            continue
        return CallResult(ok=code == 0 and bool(text.strip()), text=text, role=role, model=config["model"],
                          account=account["name"], seconds=seconds, log_path=log_path,
                          usage=combine_usage(attempt_usages, keep_last=True), capped=capped)


# --- claude ------------------------------------------------------------------

_gateway_failures: dict[tuple[str, str], int] = {}


def _gateway_reset(route: tuple[str, str], failed_at: float | None = None) -> float | None:
    with _lock:
        if failed_at is None:
            _gateway_failures.pop(route, None)
            return None
        streak = min(_gateway_failures.get(route, 0) + 1, 6)
        _gateway_failures[route] = streak
        return failed_at + min(30 * 2 ** (streak - 1), 600)


def _read_key_file(path: Path, key: str) -> str:
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == key:
            return value.strip().strip('"').strip("'")
    return ""


def gateway_env(settings: Settings, name: str) -> dict[str, str]:
    """Environment for ``claude -p`` through an Anthropic-compatible gateway."""
    gateway = (settings.data.get("gateways") or {}).get(name)
    if not gateway:
        raise QuotaExhausted(f"unknown gateway {name!r}", cause="gateway",
                             reset_at=_gateway_reset(("claude", name), time.time()))
    token = os.environ.get(gateway.get("token_env", ""), "")
    if not token and gateway.get("token_file"):
        path = Path(os.path.expanduser(gateway["token_file"]))
        if not path.is_absolute() and settings.root is not None:
            path = settings.root / path
        token = _read_key_file(path, gateway.get("token_key", ""))
    env = {key: value for key, value in os.environ.items() if not key.startswith("ANTHROPIC_")}
    # --bare reads only ANTHROPIC_API_KEY; other modes read ANTHROPIC_AUTH_TOKEN.
    env.update({"ANTHROPIC_BASE_URL": gateway["base_url"], "ANTHROPIC_AUTH_TOKEN": token, "ANTHROPIC_API_KEY": token,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"})
    return env


_READ_TOOLS = ["Read", "Glob", "Grep"]
_EDIT_TOOLS = ["Read", "Edit", "Write", "Glob", "Grep"]
_EDITING_MODES = ("acceptEdits", "bypassPermissions")


# Built-in tools a Claude worker may use. The web tools require web = true.
# Exec grants the harness's sandboxed MCP tool separately.
CLAUDE_FILE_TOOLS = ("Read", "Glob", "Grep", "Edit", "MultiEdit", "Write")
CLAUDE_WEB_TOOLS = ("WebSearch", "WebFetch")


def _tool_name(entry: str) -> str:
    return entry.split("(", 1)[0].strip()


def claude_tool_allowed(entry: str, config: dict[str, Any]) -> bool:
    """Is ``entry`` (``Read``, ``Edit(src/**)``...) on the worker allowlist for this role? Exact names only."""
    name = _tool_name(entry)
    return name in CLAUDE_FILE_TOOLS or (name in CLAUDE_WEB_TOOLS and bool(config.get("web")))


def _drop_warning(entry: str) -> str:
    return (f"claude tool {entry!r} is not allowed for a worker (only {', '.join(CLAUDE_FILE_TOOLS)}, and "
            f"{', '.join(CLAUDE_WEB_TOOLS)} for a web role); dropped")


def claude_base_tools(config: dict[str, Any], allowed: list[str], dropped: list[str] | None = None) -> list[str]:
    """Built-in tool names for ``--tools``: the base name of each allowed pattern (``WebSearch`` stays), in order
    and without duplicates, **only from the worker allowlist** (``CLAUDE_FILE_TOOLS``; ``CLAUDE_WEB_TOOLS`` for a
    web role). A role with no tool set gets the read-only built-ins ``Read,Glob,Grep`` (plus the web tools when it
    has web access); only when its permission mode lets it edit (``acceptEdits``, ``bypassPermissions``) does it also
    get ``Edit,Write``, otherwise ``--restricted`` would silently take a coding role's tools away. The names that
    were refused are appended to ``dropped`` when given.

    Never allow ``Bash``. Claude's ``--restricted`` confines only the file tools."""
    names = [_tool_name(entry) for entry in allowed]
    if not config.get("tool_set"):
        names = (_EDIT_TOOLS if config.get("permission_mode") in _EDITING_MODES else _READ_TOOLS) + names
    kept = []
    for name in dict.fromkeys(name for name in names if name):
        if claude_tool_allowed(name, config):
            kept.append(name)
        elif dropped is not None:
            dropped.append(name)
    return kept


def _claude_requested_tools(settings: Settings, config: dict[str, Any]) -> list[str]:
    tool_sets = settings.section("claude_tool_sets")
    requested = list(tool_sets.get(config["tool_set"], [])) if config.get("tool_set") else []
    if config.get("web"):
        requested += tool_sets.get("web", ["WebSearch", "WebFetch"])
    return requested


def _claude_exec(settings: Settings, config: dict[str, Any]) -> bool:
    if not config.get("tool_set"):
        return False
    entries = settings.section("claude_tool_sets").get(config["tool_set"], [])
    return "Exec" in entries and any(_tool_name(entry) in ("Edit", "Write") for entry in entries)


def claude_command(settings: Settings, config: dict[str, Any], *, read_dirs: list[Path] | None = None,
                   mcp_config: Path | None = None,
                   warn: Callable[[str], None] | None = None) -> list[str]:
    """The ``claude -p`` command line of a role: always the same isolation, whatever the role or login.

    ``read_dirs`` (a plan-mode, read-only role only) are directories the role may read besides its working
    directory (``--add-dir``): the harness puts an oversized review diff there. The command never names ``Bash``
    (see ``claude_base_tools``), neither in ``--tools`` nor in ``--allowedTools``.

    A worker is not the coordinator: it inherits none of the user's plugins, MCP servers or personal tools.

    - ``--restricted`` (supersedes ``--setting-sources user``): no user plugins, no project or local hooks (a
      worktree's ``.claude/settings.json`` hook would otherwise run on the host as soon as the worker starts,
      even in a directory that was never trusted), and writes outside the working directory or into ``.git``
      are refused. Managed (organisation) plugins still load; they are outside the harness's control.
    - ``--strict-mcp-config`` excludes user and project MCP servers. An executor with Exec can get the
      harness's sandboxed command tool through ``--mcp-config``.
    - ``--tools`` names the built-in tools the role may use, because ``--restricted`` would otherwise drop
      tools the role is allowed (``--allowedTools`` only pre-approves patterns among them)."""
    requested = _claude_requested_tools(settings, config)
    exec_granted = _claude_exec(settings, config)
    allowed = [entry for entry in requested if claude_tool_allowed(entry, config)]
    if warn is not None:
        for entry in dict.fromkeys(requested):
            if not claude_tool_allowed(entry, config) and not (entry == "Exec" and exec_granted):
                warn(_drop_warning(entry))
    command = [binary(settings, "claude"), "-p", "--model", config["model"],
               "--permission-mode", config.get("permission_mode", "plan"), "--output-format", "json",
               "--restricted", "--strict-mcp-config", "--tools", ",".join(claude_base_tools(config, allowed))]
    if settings.section("claude").get("lean", True):
        # Per-machine prompt sections move out of the cacheable system prompt, and the MCP tool schemas that
        # would ride along on every turn are already gone (--strict-mcp-config above).
        command.append("--exclude-dynamic-system-prompt-sections")
        if config.get("gateway"):
            # Gateway roles authenticate with a key, so they can skip hooks,
            # plugins, auto-memory and CLAUDE.md discovery (the prompt names the
            # rule files to read). OAuth roles cannot: --bare never reads OAuth.
            command.append("--bare")
    if exec_granted and mcp_config is not None:
        command += ["--mcp-config", str(mcp_config)]
        allowed.append("mcp__ah__exec")
    if allowed:
        command += ["--allowedTools", ",".join(dict.fromkeys(allowed))]
    if read_dirs and config.get("permission_mode", "plan") == "plan":
        for directory in read_dirs:  # last: the option takes a list, and the prompt arrives on stdin
            command += ["--add-dir", str(directory)]
    return command


def run_claude(settings: Settings, role: str, prompt: str, *, cwd: Path, log_dir: Path,
               timeout: int = 3600, on_child: Callable[[int], None] | None = None,
               read_dirs: list[Path] | None = None, shell: Any = None,
               cancel: Cancellation | None = None) -> CallResult:
    """Claude has one login: no account failover. A gateway role raises
    QuotaExhausted on any failure so its fallback runs."""
    from contextlib import ExitStack

    _check_cancel(cancel)
    config = settings.role(role)
    gateway = config.get("gateway")
    account = f"gateway:{gateway}" if gateway else "claude"
    identity = _call_identity(settings, role, "claude", config["model"], account)
    _check_budget(settings, identity)
    tool_warnings: list[str] = []
    with ExitStack() as stack:
        mcp_config = None
        if _claude_exec(settings, config):
            reason = "no worker shell was supplied" if shell is None else shell.unavailable()
            if not reason:
                try:
                    mcp_config = stack.enter_context(shell.open())
                except (OSError, ValueError) as exc:  # ValueError: the private directory was refused
                    reason = str(exc) or type(exc).__name__
            if reason:
                tool_warnings.append(f"claude tool 'Exec' unavailable: {reason}")
        command = claude_command(settings, config, read_dirs=read_dirs, warn=tool_warnings.append,
                                 mcp_config=mcp_config)
        for line in tool_warnings:
            if line not in _warned:
                _warned.add(line)
                print(f"warning: {line}", file=sys.stderr, flush=True)
        env = gateway_env(settings, gateway) if gateway else None
        log_path, _ = _reserve_logs(log_dir, role, "claude")
        started = time.time()
        cli_kwargs: dict[str, Any] = {"cancel": cancel} if cancel is not None else {}
        if on_child is not None:
            cli_kwargs["on_child"] = on_child
        _check_cancel(cancel)
        try:
            raw, err, code = run_cli(command, prompt, timeout=timeout, cwd=cwd, env=env, **cli_kwargs)
        except CallCancelled as exc:
            _record_cancelled_cli(settings, identity, log_path, started, exc)
            raise
    finished = time.time()
    log_path.write_text("".join(f"warning: {line}\n" for line in tool_warnings) + f"{err}\n---\n{raw}",
                        encoding="utf-8")
    text, reported, is_error = parse_claude_json(raw)
    call_usage = _claude_call_usage(reported)
    seconds = round(finished - started, 1)
    # Some limits arrive as a normal short reply with exit code 0.
    limited = code != -2 and bool(_RATE_LIMIT_RE.search(err + text)) and (code != 0 or is_error or len(text) < 400)
    ok = code == 0 and not is_error and bool(text.strip())
    record_call(settings, identity, session=log_dir.name, seconds=seconds,
                outcome="rate_limited" if limited else "ok" if ok else "error",
                reported_cost_usd=reported.pop("cost_usd", None), **reported)
    if limited:
        reset, _ = _quota_timing(f"{err}\n{text}", finished)
        raise QuotaExhausted(f"{account} {config['model']}: {(err or text)[:200]}",
                             reset_at=reset, usage=call_usage)
    if gateway:
        route = ("claude", gateway)
        if not ok:
            raise QuotaExhausted(f"{account} {config['model']}: {(err or text)[:200]}", cause="gateway",
                                 reset_at=_gateway_reset(route, finished), usage=call_usage)
        _gateway_reset(route)
    return CallResult(ok=ok, text=text, role=role, model=config["model"], account=account,
                      seconds=seconds, log_path=log_path, rate_limited=limited, usage=call_usage)


# --- api (the harness's own agent loop) -------------------------------------------

def surface() -> str:
    return os.environ.get("AGENT_HARNESS_SURFACE", "cli")


def api_provider(settings: Settings, name: str) -> providers.Provider:
    config = (settings.data.get("providers") or {}).get(name)
    if not config:
        raise ConfigError(f"unknown provider {name!r}; add [providers.{name}] to your config")
    return providers.make_provider(name, config, root=settings.root, ledger=ledger(settings),
                                   prices=settings.section("prices"), surface=surface(),
                                   project=settings.root.name if settings.root else None)


def policy(settings: Settings, config: dict[str, Any] | None = None) -> dict[str, str]:
    return {**DEFAULT_POLICY, **settings.section("permissions"), **((config or {}).get("permissions") or {})}


def run_api(settings: Settings, role: str, prompt: str, *, cwd: Path, log_dir: Path, shell: Any = None,
            cancel: Cancellation | None = None) -> CallResult:
    """A role on ``engine = "api"``: provider + model + tools ("read", "edit", "code", or a list), unattended
    (policy "ask" decisions are refused). Provider failures raise QuotaExhausted so the fallback runs."""
    _check_cancel(cancel)
    config = settings.role(role)
    provider = api_provider(settings, config["provider"])
    identity = _call_identity(settings, role, provider.kind, config["model"], provider.name)
    _check_budget(settings, identity)
    log_path, _ = _reserve_logs(log_dir, role, "api")
    route = (provider.kind, provider.name)
    transcript: list[str] = []
    turn_usages: list[dict[str, int | None]] = []

    def on_event(kind: str, *args: Any) -> None:
        _check_cancel(cancel)
        if kind == "tool_call":
            transcript.append(f"> {args[0].name} {json.dumps(args[0].arguments)[:500]}")
        elif kind == "tool_result":
            transcript.append(("! " if args[2] else "< ") + args[1][:2000])
        elif kind == "reply":
            reply = args[0]
            turn_usages.append(dict(reply.reported_usage))
            if reply.text:
                transcript.append(reply.text)

    def execute(command: str, seconds: int) -> tuple[str, bool]:
        result = shell.execute(command, seconds)
        shell.check_handover()  # nobody works on after a quarantine or a change of agent configuration
        return result

    ctx = Context(root=cwd, policy=policy(settings, config),
                  shell=execute if shell is not None and not shell.unavailable() else None)
    agent = Agent(provider, config["model"], CODING_SYSTEM.format(root=cwd, rules=settings.rules_text()),
                  tool_set(config.get("tools", "read")), ctx,
                  role=role, session=log_dir.name, budget=Budget(max_turns=int(config.get("max_turns", 60))),
                  on_event=on_event)
    started = time.time()
    _check_cancel(cancel)
    try:
        result = agent.run([providers.Message("user", prompt)])
    except providers.ProviderError as error:
        _check_cancel(cancel)
        failed_at = time.time()
        log_path.write_text("\n".join(transcript + [f"ERROR {error}"]), encoding="utf-8")
        partial_usage = combine_usage(turn_usages, keep_last=False) if turn_usages else None
        if error.rate_limited:
            raise QuotaExhausted(str(error), reset_at=error.reset_at, usage=partial_usage) from error
        raise QuotaExhausted(str(error), cause="gateway", reset_at=_gateway_reset(route, failed_at),
                             usage=partial_usage) from error
    except Exception as stopped:  # a cancel, or the worktree may not be worked on: the turns so far still count
        if turn_usages:
            stopped.usage = combine_usage(turn_usages, keep_last=False)
        raise
    finally:
        seconds = round(time.time() - started, 1)
    log_path.write_text("\n".join(transcript + [f"[{result.stop} after {result.turns} turns]"]), encoding="utf-8")
    _gateway_reset(route)
    return CallResult(ok=result.stop == "done" and bool(result.text.strip()), text=result.text, role=role,
                      model=config["model"], account=provider.name, seconds=seconds, log_path=log_path,
                      usage=combine_usage(turn_usages, keep_last=True))


# --- roles -------------------------------------------------------------------

def extract_json(text: str) -> str:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def run_role(settings: Settings, role: str, prompt: str, *, cwd: Path | None = None, log_dir: Path | None = None,
             schema: Path | None = None, timeout: int = 3600, wait_for_quota: bool = True,
             add_dirs: list[Path] | None = None, on_child: Callable[[int], None] | None = None,
             max_tokens: int | None = None, read_dirs: list[Path] | None = None, shell: Any = None,
             cancel: Cancellation | None = None, allow_fallback: bool = True,
             _seen: tuple[str, ...] = ()) -> CallResult:
    """Run ``role``; when its engine is out of quota, its ``fallback`` takes over (unless ``allow_fallback`` is off).

    ``max_tokens`` caps a Codex call (also on a fallback hop): the CLI is killed when the raw
    ``input + output`` of the completed turns reaches it, and ``CallResult.capped`` is set. That
    rule is stricter than ``quota_tokens`` (it counts cached input in full), so the stopper never
    fires later than the budget would. Claude and api engines ignore it.

    ``read_dirs`` are directories a read-only role may read besides ``cwd``: a plan-mode Claude role gets them with
    ``--add-dir``; a Codex role reads the whole disk in its read-only sandbox and needs nothing; the api engine's
    tools stay inside ``cwd``.
    """
    _check_cancel(cancel)
    config = settings.role(role)
    allowed = settings.section("models").get("allowed")
    if allowed is not None and config.get("model") not in allowed:
        raise ConfigError(f"role {role!r}: model {config.get('model')!r} is outside models.allowed")
    fallback = config.get("fallback")
    if fallback in _seen or not allow_fallback:
        fallback = None
    cwd = Path(cwd or settings.root or Path.cwd())
    gitops.guard_worktree(cwd)
    log_dir = Path(log_dir or settings.state_dir / "logs")
    cancel_kwargs = {"cancel": cancel} if cancel is not None else {}
    try:
        engine = config.get("engine", "codex")
        if engine == "api":
            call_prompt = prompt
            if schema:
                call_prompt += ("\n\nReturn only a JSON object matching this JSON Schema, no prose:\n"
                                + Path(schema).read_text(encoding="utf-8"))
            result = run_api(settings, role, call_prompt, cwd=cwd, log_dir=log_dir, shell=shell, **cancel_kwargs)
            if schema:
                result.text = extract_json(result.text)
            return result
        if engine == "claude":
            call_prompt = prompt
            if schema:
                call_prompt += ("\n\nReturn only a JSON object matching this JSON Schema, no prose:\n"
                                + Path(schema).read_text(encoding="utf-8"))
            claude_kwargs: dict[str, Any] = {}
            if on_child is not None:
                claude_kwargs["on_child"] = on_child
            if read_dirs:
                claude_kwargs["read_dirs"] = read_dirs
            if shell is not None:
                claude_kwargs["shell"] = shell
            result = run_claude(settings, role, call_prompt, cwd=cwd, log_dir=log_dir, timeout=timeout,
                                **claude_kwargs, **cancel_kwargs)
            if schema:
                result.text = extract_json(result.text)
            return result
        codex_kwargs: dict[str, Any] = {}
        if on_child is not None:
            codex_kwargs["on_child"] = on_child
        if max_tokens is not None:
            codex_kwargs["max_tokens"] = max_tokens
        return run_codex(settings, role, prompt, cwd=cwd, log_dir=log_dir, schema=schema, timeout=timeout,
                         wait_for_quota=wait_for_quota and not fallback, add_dirs=add_dirs,
                         **codex_kwargs, **cancel_kwargs)
    except (BudgetExhausted, QuotaExhausted, FileNotFoundError) as exc:
        hop_usage = getattr(exc, "usage", None)
        hop_kwargs: dict[str, Any] = {"read_dirs": read_dirs} if read_dirs else {}
        try:
            _check_cancel(cancel)
            if not fallback or (isinstance(exc, BudgetExhausted) and not exc.fallback):
                raise exc
            if shell is not None:
                shell.check_handover()
                hop_kwargs["shell"] = shell
            if max_tokens is not None:
                # What the failed hop already spent counts against the cap: the fallback gets the rest.
                left = max_tokens - ((quota_tokens(hop_usage) or 0) if hop_usage else 0)
                if left <= 0:
                    return CallResult(ok=False, text=str(exc), role=role, model=str(config.get("model", "")),
                                      account=None, seconds=0.0, log_path=None,
                                      usage=hop_usage if hop_usage is not None else empty_usage(), capped=True)
                hop_kwargs["max_tokens"] = left
            next_result = run_role(settings, fallback, prompt, cwd=cwd, log_dir=log_dir, schema=schema,
                                   timeout=timeout, wait_for_quota=wait_for_quota, add_dirs=add_dirs,
                                   on_child=on_child, _seen=(*_seen, role), **hop_kwargs, **cancel_kwargs)
        except Exception as last:  # the caller sees only this one: with what both spent, and when the first is back
            if last is exc:
                raise
            if hop_usage is not None:
                last.usage = combine_usage([hop_usage, getattr(last, "usage", None)], keep_last=False)
            times = [getattr(error, "retry_at", None) for error in (exc, last)]
            last.retry_at = min((at for at in times if at), default=None)
            raise
        if hop_usage is not None:
            next_result.usage = combine_usage([hop_usage, next_result.usage], keep_last=True)
        return next_result
