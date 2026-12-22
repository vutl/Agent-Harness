"""Model calls through the vendor CLIs: ``codex exec`` and ``claude -p``.

Codex accounts rotate least-recently-used and cool down on usage limits; when
an engine is out of quota the role's ``fallback`` (usually the other engine)
takes over. Claude roles may run through an Anthropic-compatible gateway.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ConfigError, Settings
from .core import providers, usage
from .core.agent import CODING_SYSTEM, Agent, Budget
from .core.tools import DEFAULT_POLICY, Context, tool_set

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

    def __init__(self, message: str, *, cause: str = "rate_limit", reset_at: float | None = None):
        super().__init__(message)
        self.cause, self.reset_at = cause, reset_at


class BudgetExhausted(RuntimeError):
    def __init__(self, scope: str, period_end: float, *, fallback: bool = False, detail: str | None = None):
        super().__init__(f"budget reached: {detail or scope}")
        self.scope, self.period_end, self.fallback = scope, period_end, fallback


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


def run_cli(command: list[str], prompt: str, *, timeout: int, cwd: Path | None = None,
            env: dict[str, str] | None = None) -> tuple[str, str, int]:
    """Run a vendor CLI with a hard wall-clock limit: (stdout, stderr, exit code).

    The CLI runs in its own process group and the whole group is killed on
    timeout. ``subprocess.run(timeout=...)`` only kills the direct child, and a
    grandchild that keeps the pipes open makes it wait indefinitely.
    """
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, cwd=cwd, env=env, start_new_session=True)
    try:
        out, err = process.communicate(prompt, timeout=timeout)
        return out or "", err or "", process.returncode
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        try:
            out, err = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        return out or "", f"TIMEOUT after {timeout}s\n{err or ''}", -1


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
                                 reset_at=min(resets, default=None))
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


def codex_usage(output: str) -> dict[str, int]:
    """Ledger token fields from ``codex exec --json`` events, summed over turns.

    Codex reports input including cached tokens (OpenAI convention); the ledger counts
    uncached input separately. Falls back to the plain "tokens used" total.
    """
    totals: dict[str, int] = {}
    for line in (output or "").splitlines():
        if not line.startswith("{") or '"turn.completed"' not in line:
            continue
        try:
            counts = json.loads(line).get("usage") or {}
        except ValueError:
            continue
        cached = int(counts.get("cached_input_tokens") or 0)
        written = int(counts.get("cache_write_input_tokens") or 0)
        for field, value in (("input_tokens", int(counts.get("input_tokens") or 0) - cached - written),
                             ("cache_read_tokens", cached), ("cache_write_tokens", written),
                             ("output_tokens", int(counts.get("output_tokens") or 0)),
                             ("reasoning_tokens", int(counts.get("reasoning_output_tokens") or 0))):
            totals[field] = totals.get(field, 0) + max(value, 0)
    if not totals:
        total = codex_tokens(output)
        return {"total_tokens": total} if total is not None else {}
    return totals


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

# --- codex -------------------------------------------------------------------

def _project_mcp_servers(settings: Settings) -> list[str]:
    import tomllib

    if settings.root is None:
        return []
    try:
        with open(settings.root / ".codex" / "config.toml", "rb") as handle:
            return sorted((tomllib.load(handle).get("mcp_servers") or {}).keys())
    except (OSError, tomllib.TOMLDecodeError):
        return []


def codex_command(settings: Settings, config: dict[str, Any], *, cwd: Path, out_file: Path,
                  schema: Path | None, add_dirs: list[Path]) -> list[str]:
    command = [binary(settings, "codex")]
    if config.get("web"):
        command.append("--search")  # a global flag: it must precede `exec`
    sandbox = config.get("sandbox", "read-only")
    command += [
        "exec", "-m", config["model"], "-s", sandbox,
        "-c", f'model_reasoning_effort="{config.get("effort", "medium")}"',
        "-C", str(cwd), "-o", str(out_file), "--skip-git-repo-check",
        "--json",   # events carry per-turn token usage, including cached input
    ]
    if sandbox == "read-only":
        command.append("--ephemeral")
    if settings.section("codex").get("ignore_user_config", True):
        command.append("--ignore-user-config")
    allowed = set(config.get("mcp") or [])
    for server in _project_mcp_servers(settings):
        if server not in allowed:
            command += ["-c", f'mcp_servers.{server}={{ command = "true", enabled = false }}']
    if schema:
        command += ["--output-schema", str(schema)]
    for directory in add_dirs:
        command += ["--add-dir", str(directory)]
    command.append("-")
    return command


def run_codex(settings: Settings, role: str, prompt: str, *, cwd: Path, log_dir: Path,
              schema: Path | None = None, timeout: int = 3600, wait_for_quota: bool = True,
              add_dirs: list[Path] | None = None) -> CallResult:
    config = settings.role(role)
    identity = _call_identity(settings, role, "codex", config["model"], None)
    while True:
        try:
            account = pick_account(settings, identity)
        except QuotaExhausted:
            if not wait_for_quota:
                raise
            time.sleep(120)
            continue
        log_path, out_file = _reserve_logs(log_dir, role, account["name"], last_message=True)
        command = codex_command(settings, config, cwd=cwd, out_file=out_file, schema=schema, add_dirs=add_dirs or [])
        started = time.time()
        env = {**os.environ, "CODEX_HOME": account["codex_home"]}
        out, err, code = run_cli(command, prompt, timeout=timeout, env=env)
        finished = time.time()
        output = out + "\n" + err
        log_path.write_text(output, encoding="utf-8")
        text = out_file.read_text(encoding="utf-8") if out_file.exists() else ""
        seconds = round(finished - started, 1)
        limited = code != 0 and bool(_RATE_LIMIT_RE.search(output))
        auth_failed = not text.strip() and bool(_AUTH_ERROR_RE.search(output))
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
                          account=account["name"], seconds=seconds, log_path=log_path)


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


def claude_command(settings: Settings, config: dict[str, Any]) -> list[str]:
    command = [binary(settings, "claude"), "-p", "--model", config["model"],
               "--permission-mode", config.get("permission_mode", "plan"), "--output-format", "json"]
    if settings.section("claude").get("lean", True):
        # No MCP servers (their tool schemas ride along on every turn), and
        # per-machine prompt sections move out of the cacheable system prompt.
        command += ["--strict-mcp-config", "--exclude-dynamic-system-prompt-sections"]
        if config.get("gateway"):
            # Gateway roles authenticate with a key, so they can skip hooks,
            # plugins, auto-memory and CLAUDE.md discovery (the prompt names the
            # rule files to read). OAuth roles cannot: --bare never reads OAuth.
            command.append("--bare")
    tool_sets = settings.section("claude_tool_sets")
    allowed = list(tool_sets.get(config["tool_set"], [])) if config.get("tool_set") else []
    if config.get("web"):
        allowed += tool_sets.get("web", ["WebSearch", "WebFetch"])
    if allowed:
        command += ["--allowedTools", ",".join(dict.fromkeys(allowed))]
    return command


def run_claude(settings: Settings, role: str, prompt: str, *, cwd: Path, log_dir: Path,
               timeout: int = 3600) -> CallResult:
    """Claude has one login: no account failover. A gateway role raises
    QuotaExhausted on any failure so its fallback runs."""
    config = settings.role(role)
    gateway = config.get("gateway")
    account = f"gateway:{gateway}" if gateway else "claude"
    identity = _call_identity(settings, role, "claude", config["model"], account)
    _check_budget(settings, identity)
    command = claude_command(settings, config)
    env = gateway_env(settings, gateway) if gateway else None
    log_path, _ = _reserve_logs(log_dir, role, "claude")
    started = time.time()
    raw, err, code = run_cli(command, prompt, timeout=timeout, cwd=cwd, env=env)
    finished = time.time()
    log_path.write_text(f"{err}\n---\n{raw}", encoding="utf-8")
    text, reported, is_error = parse_claude_json(raw)
    seconds = round(finished - started, 1)
    # Some limits arrive as a normal short reply with exit code 0.
    limited = bool(_RATE_LIMIT_RE.search(err + text)) and (code != 0 or is_error or len(text) < 400)
    ok = code == 0 and not is_error and bool(text.strip())
    record_call(settings, identity, session=log_dir.name, seconds=seconds,
                outcome="rate_limited" if limited else "ok" if ok else "error",
                reported_cost_usd=reported.pop("cost_usd", None), **reported)
    if limited:
        reset, _ = _quota_timing(f"{err}\n{text}", finished)
        raise QuotaExhausted(f"{account} {config['model']}: {(err or text)[:200]}",
                             reset_at=reset)
    if gateway:
        route = ("claude", gateway)
        if not ok:
            raise QuotaExhausted(f"{account} {config['model']}: {(err or text)[:200]}", cause="gateway",
                                 reset_at=_gateway_reset(route, finished))
        _gateway_reset(route)
    return CallResult(ok=ok, text=text, role=role, model=config["model"], account=account,
                      seconds=seconds, log_path=log_path, rate_limited=limited)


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


def run_api(settings: Settings, role: str, prompt: str, *, cwd: Path, log_dir: Path) -> CallResult:
    """A role on ``engine = "api"``: provider + model + tools ("read" or "edit"), unattended
    (policy "ask" decisions are refused). Provider failures raise QuotaExhausted so the fallback runs."""
    config = settings.role(role)
    provider = api_provider(settings, config["provider"])
    identity = _call_identity(settings, role, provider.kind, config["model"], provider.name)
    _check_budget(settings, identity)
    log_path, _ = _reserve_logs(log_dir, role, "api")
    route = (provider.kind, provider.name)
    transcript: list[str] = []

    def on_event(kind: str, *args: Any) -> None:
        if kind == "tool_call":
            transcript.append(f"> {args[0].name} {json.dumps(args[0].arguments)[:500]}")
        elif kind == "tool_result":
            transcript.append(("! " if args[2] else "< ") + args[1][:2000])
        elif kind == "reply" and args[0].text:
            transcript.append(args[0].text)

    agent = Agent(provider, config["model"], CODING_SYSTEM.format(root=cwd, rules=settings.rules_text()),
                  tool_set(config.get("tools", "read")), Context(root=cwd, policy=policy(settings, config)),
                  role=role, session=log_dir.name, budget=Budget(max_turns=int(config.get("max_turns", 60))),
                  on_event=on_event)
    started = time.time()
    try:
        result = agent.run([providers.Message("user", prompt)])
    except providers.ProviderError as error:
        failed_at = time.time()
        log_path.write_text("\n".join(transcript + [f"ERROR {error}"]), encoding="utf-8")
        if error.rate_limited:
            raise QuotaExhausted(str(error), reset_at=error.reset_at) from error
        raise QuotaExhausted(str(error), cause="gateway", reset_at=_gateway_reset(route, failed_at)) from error
    finally:
        seconds = round(time.time() - started, 1)
    log_path.write_text("\n".join(transcript + [f"[{result.stop} after {result.turns} turns]"]), encoding="utf-8")
    _gateway_reset(route)
    return CallResult(ok=result.stop == "done" and bool(result.text.strip()), text=result.text, role=role,
                      model=config["model"], account=provider.name, seconds=seconds, log_path=log_path)


# --- roles -------------------------------------------------------------------

def extract_json(text: str) -> str:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def run_role(settings: Settings, role: str, prompt: str, *, cwd: Path | None = None, log_dir: Path | None = None,
             schema: Path | None = None, timeout: int = 3600, wait_for_quota: bool = True,
             add_dirs: list[Path] | None = None, _seen: tuple[str, ...] = ()) -> CallResult:
    """Run ``role``; when its engine is out of quota, its ``fallback`` takes over."""
    config = settings.role(role)
    allowed = settings.section("models").get("allowed")
    if allowed is not None and config.get("model") not in allowed:
        raise ConfigError(f"role {role!r}: model {config.get('model')!r} is outside models.allowed")
    fallback = config.get("fallback")
    if fallback in _seen:
        fallback = None
    cwd = Path(cwd or settings.root or Path.cwd())
    log_dir = Path(log_dir or settings.state_dir / "logs")
    try:
        if config.get("engine", "codex") == "api":
            if schema:
                prompt += ("\n\nReturn only a JSON object matching this JSON Schema, no prose:\n"
                           + Path(schema).read_text(encoding="utf-8"))
            result = run_api(settings, role, prompt, cwd=cwd, log_dir=log_dir)
            if schema:
                result.text = extract_json(result.text)
            return result
        if config.get("engine", "codex") == "claude":
            if schema:
                prompt += ("\n\nReturn only a JSON object matching this JSON Schema, no prose:\n"
                           + Path(schema).read_text(encoding="utf-8"))
            result = run_claude(settings, role, prompt, cwd=cwd, log_dir=log_dir, timeout=timeout)
            if schema:
                result.text = extract_json(result.text)
            return result
        return run_codex(settings, role, prompt, cwd=cwd, log_dir=log_dir, schema=schema, timeout=timeout,
                         wait_for_quota=wait_for_quota and not fallback, add_dirs=add_dirs)
    except (BudgetExhausted, QuotaExhausted, FileNotFoundError) as exc:
        if not fallback or (isinstance(exc, BudgetExhausted) and not exc.fallback):
            raise
        return run_role(settings, fallback, prompt, cwd=cwd, log_dir=log_dir, schema=schema, timeout=timeout,
                        wait_for_quota=wait_for_quota, add_dirs=add_dirs, _seen=(*_seen, role))
