"""ah — agent harness command line.

  ah init [--ci]                 set up this repository (.agent-harness/config.toml)
  ah doctor                      check CLIs, logins, gh, project config
  ah status                      accounts, cooldowns, roles, recent calls
  ah run <role> [prompt]         one role call (prompt from argument, --prompt-file or stdin)
  ah research "<question>"       web research brief with sources
  ah do --task task.md           plan → review → execute → test → review (worktree branch)
  ah orchestrate "<goal>"        plan a reviewed task graph for a goal, ask for approval, run it (--dry-run, --detach)
  ah orchestrate --graph g.json  run your own task graph (--dry-run, --approve <hash>)
  ah goal status|resume|cancel <id>  show, resume or cancel an orchestrated goal
  ah ship <run>                  push, open PR, wait for CI (fix failures), review, merge per policy
  ah review [--pr N] [--post]    review a PR (or the current branch against base)
  ah merge <run>                 guarded local merge of a run's branch
  ah runs | ah clean [<run>|--all] [--force]
  ah skills install [--project]  install the head-agent skill for Claude Code and Codex
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__, gitops, testbox
from .config import PACKAGE_DIR, PROJECT_DIR, Settings, load, user_dir
from .core import hostexec, quarantine, sandbox, usage
from .core.agent import CODING_SYSTEM, Agent, Budget
from .core.events import human_only
from .core.providers import Message, ProviderError, ToolCall, resolve_key
from .core.tools import Context, call_hash, needs_terminal, tool_set
from .engines import accounts, api_provider, binary, ledger, policy, read_state, run_role
from .pipeline import Run, load_run, pipeline, pipeline_sigterm, research, shown_command, stop_goal
from .ship import ShipError, clip_diff, gh_ready, review_pr, ship

TEMPLATES = PACKAGE_DIR / "templates"


def _need_root(settings: Settings) -> Path:
    if settings.root is None:
        sys.exit("ah: not inside a git repository")
    return settings.root


# --- init --------------------------------------------------------------------

def detect_tests(root: Path) -> tuple[str, str]:
    """(test command, CI template name) for common project layouts."""
    if (root / "package.json").is_file():
        try:
            scripts = json.loads((root / "package.json").read_text(encoding="utf-8")).get("scripts") or {}
        except ValueError:
            scripts = {}
        if "test" in scripts:
            return "npm test --silent", "node"
    if any((root / name).is_file() for name in ("pyproject.toml", "setup.py", "setup.cfg", "pytest.ini")):
        return ("uv run pytest -q" if (root / "uv.lock").is_file() else "python -m pytest -q"), "python"
    if (root / "go.mod").is_file():
        return "go test ./...", "go"
    if (root / "Cargo.toml").is_file():
        return "cargo test", "rust"
    return "", "generic"


def _init_machine(args: argparse.Namespace) -> None:
    from . import setup

    interactive = sys.stdin.isatty() and not args.yes

    def ask(question: str, default: str) -> str:
        if not interactive:
            return default
        answer = input(f"{question}" + (f" [{default}]" if default else "") + ": ").strip()
        return answer or default

    def confirm(body: str) -> bool:
        print("\nProposed machine settings:\n\n" + body)
        return True if not interactive else ask(f"Write these to {target}?", "y").lower() in ("y", "yes")

    target = user_dir() / "config.toml"
    print("Detecting model access on this machine…")
    detected = setup.detect(which=lambda name: _has_cli(name))
    print(f"  codex logins: {', '.join(n for n, _ in detected.codex_homes) or 'none'}; "
          f"codex CLI: {'yes' if detected.codex_cli else 'no'}; claude CLI: {'yes' if detected.claude_cli else 'no'}")
    for provider in detected.providers:
        print(f"  {provider.name}: {provider.base_url or 'API key'} ({len(provider.models)} models)")
    written = setup.write_user_config(target, setup.propose(detected, ask), confirm)
    print(f"wrote {', '.join(written)} to {target}" if written else f"machine settings: nothing to add ({target})")


def _has_cli(name: str) -> bool:
    try:
        binary(load(), name)
        return True
    except FileNotFoundError:
        return False


def cmd_init(args: argparse.Namespace, settings: Settings) -> int:
    if not args.project:
        _init_machine(args)
        if args.machine:
            print("next: `ah doctor`; `ah chat \"hello\"` to try the agent")
            return 0
        settings = load()
    root = _need_root(settings)
    config = root / PROJECT_DIR / "config.toml"
    command, flavour = detect_tests(root)
    if config.exists() and not args.force:
        print(f"exists: {config.relative_to(root)} (use --force to rewrite)")
    else:
        config.parent.mkdir(exist_ok=True)
        text = (TEMPLATES / "project_config.toml").read_text(encoding="utf-8")
        config.write_text(text.replace("{name}", root.name).replace("{tests}", command.replace('"', '\\"')),
                          encoding="utf-8")
        print(f"wrote {config.relative_to(root)} (tests: {command or 'not detected; set [tests] command'})")
    if gitops.ensure_state_ignored(root):
        print("added /.agent-harness/state/ to .gitignore")
    if args.ci:
        workflows = root / ".github" / "workflows"
        target = workflows / "ci.yml"
        if target.exists():
            print(f"exists: {target.relative_to(root)}")
        else:
            workflows.mkdir(parents=True, exist_ok=True)
            shutil.copy(TEMPLATES / f"ci-{flavour}.yml", target)
            print(f"wrote {target.relative_to(root)} ({flavour}); review it before pushing")
    if not any((root / name).is_file() for name in ("AGENTS.md", "CLAUDE.md")):
        (root / "AGENTS.md").write_text((TEMPLATES / "AGENTS.md").read_text(encoding="utf-8")
                                        .replace("{name}", root.name), encoding="utf-8")
        print("wrote AGENTS.md (project rules every agent reads; fill it in)")
    print("next: `ah doctor`. In Claude Code: /plugin marketplace add vutl/Agent-Harness, then /plugin install "
          "ah@agent-harness. For Codex: `ah skills install` and `codex mcp add agent-harness -- ah mcp`.")
    return 0


# --- doctor / status -----------------------------------------------------------

def _version(path: str) -> str:
    try:
        completed = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20)
        return (completed.stdout or completed.stderr).strip().splitlines()[0]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return "?"


def _used_providers(settings: Settings) -> set[str]:
    """Providers the config actually uses ([chat] and engine = "api" roles), plus any with a key."""
    used = {str(settings.section("chat").get("provider"))} if settings.section("chat").get("provider") else set()
    for config in (settings.data.get("roles") or {}).values():
        if config.get("engine") == "api" and config.get("provider"):
            used.add(str(config["provider"]))
    for name, config in (settings.data.get("providers") or {}).items():
        if resolve_key(config, settings.root):
            used.add(name)
    return used


def cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    problems = 0

    def line(ok: bool | None, text: str) -> None:
        nonlocal problems
        mark = {True: "✓", False: "✗", None: "–"}[ok]
        problems += ok is False
        print(f"  {mark} {text}")

    print(f"agent-harness {__version__}; config layers: " + ", ".join(str(p) for p in settings.sources))
    for warning in settings.warnings:
        line(None, f"warning: {warning}")
    line(sys.version_info >= (3, 11), f"python {sys.version.split()[0]}")
    line(bool(shutil.which("git")), "git")
    reason = sandbox.unavailable_reason()
    line(None, f"test sandbox: unavailable ({reason})" if reason else "test sandbox: available (seatbelt)")
    used = _used_providers(settings)
    for name in ("codex", "claude"):
        try:
            path = binary(settings, name)
            line(True, f"{name}: {_version(path)} ({path})")
        except FileNotFoundError as exc:
            line(None if used else False, str(exc) if not used else f"{name} CLI not installed (optional: API "
                                                                     "providers are configured)")
    logged = accounts(settings)
    line(bool(logged) or (None if used else False),
         f"codex accounts logged in: {', '.join(a['name'] for a in logged) or 'none (codex login)'}")
    for name in sorted(used):
        config = (settings.data.get("providers") or {}).get(name)
        if not config:
            line(False, f"provider {name}: used by [chat] or a role but not defined in [providers.{name}]")
            continue
        key = resolve_key(config, settings.root)
        where = config.get("base_url") or config.get("kind")
        reachable = None
        if str(config.get("base_url") or "").startswith(("http://127.0.0.1", "http://localhost")):
            from urllib.parse import urlsplit

            from .setup import gateway_reachable
            parts = urlsplit(config["base_url"])
            reachable = gateway_reachable(parts.port or 80, parts.path.rstrip("/"))
        needs_key = config.get("billing") != "local"
        ok = (bool(key) or not needs_key) and reachable is not False
        detail = ("key found" if key else "no key needed" if not needs_key else "NO KEY (api_key_env or token_file)")
        if reachable is False:
            detail += "; NOT REACHABLE (is the gateway running?)"
        line(ok, f"provider {name} ({where}): {detail}")
    ok, detail = gh_ready(settings.root or Path.cwd())
    line(ok, f"gh: {detail}")
    if settings.root is None:
        line(None, "not inside a git repository")
    else:
        config = settings.root / PROJECT_DIR / "config.toml"
        line(config.exists(), f"project config: {config if config.exists() else 'missing (ah init)'}")
        tests = settings.section("tests").get("command")
        line(bool(tests), f"tests: {shown_command(tests) if tests else 'not set'}")
        mode = ("user opt-in, bound to the test command (a foreground `ah do --host-tests` at a terminal runs "
                "that command unsandboxed without asking; a pinned [projects.\"<id>\".tests] command in your user "
                "config, or the "
                f"command first used, recorded in {hostexec.opt_in_record_path(settings)}; a changed command asks "
                "for the per-run approval; orchestrate, serve and MCP jobs never run host tests)"
                if hostexec.opt_in(settings)
                else "blocked by default; a foreground `ah do --host-tests` asks for approval per run "
                     "(ah approve <id> from a terminal); orchestrate, serve and MCP jobs never run host tests")
        line(None, f"host tests [{hostexec.project_id(settings)}]: {mode}")
        line(None, "warning: tests and exec use the macOS sandbox by default. bash and host tests run outside it.")
        rules = [n for n in settings.section("project").get("rules") or [] if (settings.root / n).is_file()]
        line(bool(rules), f"rule files: {', '.join(rules) or 'none (write AGENTS.md)'}")
        line(None, f"remote: {'yes' if gitops.has_remote(settings) else 'none (local merges only)'}; "
                   f"merge policy: {settings.section('git').get('merge')}")
    for name, gateway in (settings.data.get("gateways") or {}).items():
        line(None, f"gateway {name}: {gateway.get('base_url')}")
    skill = Path.home() / ".claude" / "skills" / "agent-harness" / "SKILL.md"
    line(skill.exists(), "head-agent skill installed" if skill.exists() else "skill not installed (ah skills install)")
    return 1 if problems else 0


def cmd_status(args: argparse.Namespace, settings: Settings) -> int:
    from .pipeline import tests_command

    command = tests_command(settings)
    print(f"tests: configured ({shown_command(command)})" if command else "tests: not configured")
    state = read_state(settings)
    now = time.time()
    logged = {a["name"] for a in accounts(settings)}
    print("codex accounts:")
    configured = settings.data.get("accounts") or [{"name": "default", "codex_home": "~/.codex"}]
    for account in configured:
        cooling = state.get(account["name"], {}).get("cooldown_until", 0) - now
        print(f"  {account['name']:12s} {account['codex_home']:24s} "
              f"{'logged in' if account['name'] in logged else 'NOT LOGGED IN'}"
              + (f", cooling {int(cooling // 60)} min" if cooling > 0 else ""))
    print("roles:")
    for role, config in (settings.data.get("roles") or {}).items():
        extra = " ".join(x for x in (f"gateway={config['gateway']}" if config.get("gateway") else "",
                                     "web" if config.get("web") else "",
                                     f"→ {config['fallback']}" if config.get("fallback") else "") if x)
        print(f"  {role:18s} {config.get('engine', 'codex'):6s} {config.get('model', ''):28s} {extra}")
    book = ledger(settings)
    today = book.summary(by=("engine", "role"), since=usage.since_timestamp("today"))
    if today:
        print("today:")
        print(_usage_table(today, ["engine", "role"]))
    budgets = settings.data.get("budgets") or []
    if budgets:
        print("budgets:")
        for budget in budgets:
            scope = {key: budget[key] for key in usage.BUDGET_KEYS if key in budget}
            tokens, cost = book.spent(since=usage.period_start(budget.get("period", "day")), **scope)
            used = max(tokens / budget["tokens"] if budget.get("tokens") else 0.0,
                       cost / budget["usd"] if budget.get("usd") else 0.0)
            print(f"  {used:5.0%}  {usage.budget_label(budget)}")
    recent = book.rows(limit=8)
    if recent:
        print("recent calls:")
        for e in reversed(recent):
            print(f"  {time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(e['ts']))} {str(e['project']):14s} "
                  f"{str(e['role']):16s} {str(e['model']):20s} {str(e['route']):14s} "
                  f"{e['seconds'] or 0:>6}s {e['outcome']} {e['total_tokens'] or 0:,} tokens")
    return 0


def _number(value: object) -> str:
    return "-" if value is None else f"{int(value):,}"


def _usage_table(rows: list[dict], groups: list[str]) -> str:
    header = groups + ["calls", "failed", "input", "cache rd", "cache wr", "output", "total", "hit", "cost",
                       "list cost"]
    lines = []
    for row in rows:
        unknown = row["unknown_cost_calls"] or 0
        cost = "-" if row["cost_usd"] is None and unknown else f"${row['cost_usd'] or 0:.2f}"
        if unknown and row["cost_usd"] is not None:
            cost += "+?"
        lines.append([str(row[group]) for group in groups] + [
            str(row["calls"]), str(row["failed_calls"] or 0), _number(row["input_tokens"]),
            _number(row["cache_read_tokens"]),
            _number(row["cache_write_tokens"]), _number(row["output_tokens"]), _number(row["total_tokens"]),
            "-" if row["cache_hit_rate"] is None else f"{row['cache_hit_rate']:.0%}", cost,
            "-" if row["list_cost_usd"] is None else f"${row['list_cost_usd']:.2f}"])
    widths = [max(len(item) for item in column) for column in zip(header, *lines, strict=True)]
    left = len(groups)

    def fmt(cells: list[str]) -> str:
        return "  " + "  ".join(cell.ljust(width) if index < left else cell.rjust(width)
                                for index, (cell, width) in enumerate(zip(cells, widths, strict=True)))
    return "\n".join([fmt(header)] + [fmt(line) for line in lines])


def cmd_usage(args: argparse.Namespace, settings: Settings) -> int:
    book = ledger(settings)
    since = usage.since_timestamp(args.since)
    filters = {key: getattr(args, key) for key in ("project", "role", "model", "route", "engine", "surface")}
    if args.calls:
        rows = book.rows(since=since, **filters)
    else:
        groups = [group.strip() for group in args.by.split(",") if group.strip()]
        rows = book.summary(by=groups, since=since, **filters)
    if args.format == "json":
        print(json.dumps(rows, indent=1))
    elif args.format == "csv":
        if rows:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif args.calls:
        for e in rows:
            cost = "" if e["cost_usd"] is None else f"${e['cost_usd']:.4f}"
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(e['ts']))} {e['project']} {e['role']} "
                  f"{e['model']} {e['route']} {e['outcome']} {e['total_tokens'] or 0:,} tokens {e['cost_kind']} {cost}")
    elif not rows:
        print("no calls recorded in this period")
    else:
        print(_usage_table(rows, groups))
    return 0


# --- chat ----------------------------------------------------------------------------

def _chat_target(args: argparse.Namespace, settings: Settings) -> tuple[str, str]:
    chat = settings.section("chat")
    provider = args.provider or chat.get("provider")
    model = args.model or chat.get("model")
    if not provider or not model:
        sys.exit("ah chat: set [chat] provider and model in your config, or pass --provider and --model\n"
                 "  providers: " + ", ".join(sorted(settings.data.get("providers") or {})))
    return provider, model


def always_refusal(call: ToolCall, root: Path) -> str:
    """Why "always" is not offered for ``call`` ("" when it is): a write to a protected path (git hooks and config,
    agent and shell config, CI workflows, secret-looking files), an interpreter, script runner or test runner, or a
    command that touches a protected path run, or change what runs, on this machine with this user's privileges, and
    are answered one by one."""
    from .core import shell_policy
    from .core.tools import subject

    if call.name in ("edit", "write"):
        return "writes a protected path" if needs_terminal(call, root) else ""
    if call.name == "bash":
        command = subject(call)
        if runner := shell_policy.runner_in_command(command):
            return f"{runner} runs code on this machine"
        if reason := shell_policy.protected_path_in_command(command, root):
            return f"it touches a protected path ({reason})"
    return ""


def yes_refusal(call: ToolCall, root: Path) -> str:
    """Why ``ah chat --yes`` does not answer for ``call`` ("" when it does).

    ``--yes`` answers only an ``edit`` or ``write`` the policy asks about that is not a protected path. It never
    answers for a shell command (every one runs on this machine with this user's privileges, and a command line says
    little about what it will do) or for a write to a protected path: at a terminal those are asked, unattended
    they are refused."""
    if call.name == "bash":
        return "a shell command is always answered by you"
    if call.name not in ("edit", "write"):
        return f"--yes answers only edit and write, not {call.name}"
    return always_refusal(call, Path(root))


def always_rule(call: ToolCall) -> str:
    """The policy rule that ``a`` (always) adds: this tool with exactly this subject. Policy patterns are globs, so
    ``* ? [`` in the subject are escaped (``[*]``): a ``rm *`` the user allowed once does not become ``rm`` of
    anything. The subject is the call's own, never the approver's text with its reason appended."""
    from .core.tools import subject

    escaped = "".join(f"[{char}]" if char in "*?[" else char for char in subject(call))
    return f"{call.name}({escaped})"


def cmd_chat(args: argparse.Namespace, settings: Settings) -> int:
    import uuid

    provider_name, model = _chat_target(args, settings)
    provider = api_provider(settings, provider_name)
    root = (settings.root or Path.cwd()).resolve()
    rules = policy(settings, settings.section("chat"))
    session = f"chat-{uuid.uuid4().hex[:10]}"
    interactive = args.prompt is None and sys.stdin.isatty()

    def approve(call: ToolCall, subject: str) -> bool:
        refusal = always_refusal(call, root)
        yes_covers = args.yes and not yes_refusal(call, root)
        if yes_covers:
            return True
        if not sys.stdin.isatty():
            return False  # unattended: what --yes does not cover is not approved
        # What will run: the tool and the command (or path and text), no ANSI escapes or control characters. A call
        # only a person at a terminal may answer (a shell command, a protected write) is shown whole, with the
        # same footer of the call's own counts as ``ah approve``. Then the question.
        reason = hostexec.approver_reason(call, subject)
        terminal = needs_terminal(call, root)
        print("\n" + hostexec.tool_call_text(call.name, call.arguments, reason=reason, full=terminal), flush=True)
        if terminal:
            print(hostexec.tool_footer(call.name, call.arguments, call_hash(call)), flush=True)
        if args.yes:
            print(f"  --yes does not cover this call: {yes_refusal(call, root)}", flush=True)
        # A write to a protected path, an interpreter or a test runner is answered every time: no "always".
        options = "[y/N]" if refusal else "[y/N/a=always exactly this]"
        answer = input(f"  allow this call? {options} ").strip().lower()
        if answer == "a" and not refusal:
            rules[always_rule(call)] = "allow"
        return answer in ("y", "yes") or (answer == "a" and not refusal)

    def on_event(kind: str, *event: object) -> None:
        if kind == "reply" and event[0].text:
            print(event[0].text, flush=True)
        elif kind == "tool_call":
            call = event[0]
            detail = call.arguments.get("command") or call.arguments.get("path") or call.arguments.get("pattern") or ""
            print(f"  → {call.name} {hostexec.printable(detail)[:160]}", flush=True)
        elif kind == "tool_result" and event[2]:
            print(f"  ✗ {str(event[1]).splitlines()[0][:200] if event[1] else 'failed'}", flush=True)

    tools = tool_set(args.tools or settings.section("chat").get("tools", "edit"))
    agent = Agent(provider, model, CODING_SYSTEM.format(root=root, rules=settings.rules_text()), tools,
                  Context(root=root, policy=rules, approve=approve), role="chat", session=session,
                  budget=Budget(max_turns=args.max_turns), on_event=on_event)
    messages: list[Message] = []
    print(f"[{provider_name} {model} in {root}; session {session}]", file=sys.stderr)
    while True:
        prompt = args.prompt if args.prompt is not None else (input("you> ") if interactive else sys.stdin.read())
        if not prompt.strip():
            if interactive:
                continue
            return 0
        if prompt.strip() in ("/exit", "/quit"):
            return 0
        messages.append(Message("user", prompt))
        try:
            result = agent.run(messages)
        except ProviderError as error:
            print(f"ah chat: {error}", file=sys.stderr)
            messages.pop()
            if not interactive:
                return 1
            continue
        u = result.usage
        print(f"[{result.stop}, {result.turns} turns; input {u.input_tokens:,} + cached {u.cache_read_tokens:,}"
              f" + cache write {u.cache_write_tokens:,}, output {u.output_tokens:,}]", file=sys.stderr)
        if not interactive:
            return 0 if result.stop == "done" else 1


# --- run / research / do ---------------------------------------------------------

def _read_prompt(args: argparse.Namespace) -> str:
    if getattr(args, "prompt_file", None):
        return args.prompt_file.read_text(encoding="utf-8")
    if getattr(args, "prompt", None):
        return args.prompt
    return sys.stdin.read()


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    result = run_role(settings, args.role, _read_prompt(args), cwd=args.cwd, schema=args.schema, timeout=args.timeout)
    if args.out:
        args.out.write_text(result.text, encoding="utf-8")
    print(result.text)
    print(f"[{result.role} {result.model} via {result.account}, {result.seconds}s, ok={result.ok}, "
          f"log={result.log_path}]", file=sys.stderr)
    return 0 if result.ok else 1


def cmd_research(args: argparse.Namespace, settings: Settings) -> int:
    run = Run.new(settings, args.run_id)
    run.meta(id=run.id, kind="research", question=args.question)
    brief = research(settings, args.question, run=run, context=args.context or "")
    if args.out:
        args.out.write_text(brief, encoding="utf-8")
    print(brief or "(research failed; see the run logs)")
    print(f"[saved {run.dir / 'research.md'}]", file=sys.stderr)
    return 0 if brief else 1


@pipeline_sigterm()
def cmd_do(args: argparse.Namespace, settings: Settings) -> int:
    _need_root(settings)
    task = args.task.read_text(encoding="utf-8") if args.task else args.text
    if not task:
        sys.exit("ah do: give --task FILE or a task text")
    plan = args.plan.read_text(encoding="utf-8") if args.plan else None
    for warning in settings.warnings:  # once, here: the repository config tried to widen something
        print(f"warning: {warning}", file=sys.stderr)
    run, status = pipeline(settings, task, plan_text=plan, run_id=args.run_id, planner=args.planner,
                           executor=args.executor, max_rounds=args.max_rounds, with_research=args.research,
                           tests_override=args.tests, sandbox_tests=not args.host_tests, explicit_host=args.host_tests)
    print(hostexec.reason_text(f"run {run.id}: {status}; report {run.dir / 'report.md'}"))
    if status == "blocked":
        try:
            meta = load_run(settings, run.id)
        except (FileNotFoundError, ValueError):
            meta = {}
        reason = hostexec.reason_text(meta.get("reason") or meta.get("tests_summary") or "see report")
        print(reason if reason.startswith("stopped:") else f"blocked: {reason}")
        if args.host_tests and not meta.get("blocked_by"):
            print(f"host tests: {hostexec.POLICY_LINE}")
        if meta.get("sandbox_policy"):
            print("Check [tests] command and timeout, and your user configuration for dependency_dir, "
                  "toolchain_roots, deny_roots and network = \"deny\".")
    if status == "ready" and args.ship:
        return cmd_ship(argparse.Namespace(run=run.id, executor=args.executor, merge=None), settings)
    return 0 if status == "ready" else 1


# --- orchestrate ---------------------------------------------------------------------

@pipeline_sigterm(stop_goal)
def cmd_orchestrate(args: argparse.Namespace, settings: Settings) -> int:
    from . import approval
    from .core.graph import FenceLost, GraphError, LeaseHeld
    from .decompose import parse_graph, validate_graph
    from .supervisor import ApprovalRefused, StartRefused, Supervisor

    _need_root(settings)
    text, run = args.task.read_text(encoding="utf-8") if args.task else args.goal or "", None
    if args.graph is None:
        if args.approve or not text.strip():
            print("ah orchestrate: give a goal to plan, or a task graph with --graph FILE (and its --approve HASH)",
                  file=sys.stderr)
            return 2
        run, validated = _propose(settings, text, args.run_id)
        if validated is None:
            return 2
        if args.dry_run:
            print(f"start it: ah orchestrate --graph {shlex.quote(str(run.dir / 'graph.json'))} "
                  f"--approve {validated.graph_hash}")
            return 0
    else:
        try:
            graph = parse_graph(args.graph.read_text(encoding="utf-8"))
            validated = validate_graph(graph, settings)
        except (OSError, ValueError) as exc:
            errors = getattr(exc, "errors", None) or [str(exc)]
            print("ah orchestrate: invalid graph:\n  " + "\n  ".join(errors), file=sys.stderr)
            return 2
        print(_graph_text(validated))
        if args.dry_run:
            print(_estimate_text(settings, validated))
            return 0
    supervisor = Supervisor(settings)
    try:
        # The person who wrote a graph file approves it with its hash; only a graph that nobody wrote is asked about.
        by_hash = args.graph and (args.approve or approval.reasons(settings, validated))
        if by_hash and not args.detach:
            goal = supervisor.start(graph, approve=args.approve, spec=text)
        else:
            goal = supervisor.submit(
                validated.graph, spec=text, approve=(args.approve or "") if by_hash else None,
                summary="\n".join([_graph_text(validated), _estimate_text(settings, validated)]))
            if run is not None:
                run.meta(goal=goal)
            if (code := _wait_or_detach(settings, supervisor, goal, detach=args.detach)) is not None:
                return code
            supervisor.resume(goal)
    except ApprovalRefused as exc:
        print(f"ah orchestrate: {exc}", file=sys.stderr)
        print(validated.graph_hash)
        return 2
    except gitops.SandboxQuarantineError as exc:
        print(f"ah orchestrate: {exc}", file=sys.stderr)
        _quarantine_help()
        return 2
    except (StartRefused, GraphError, LeaseHeld, gitops.GitError) as exc:
        print(f"ah orchestrate: {exc}", file=sys.stderr)
        if isinstance(exc, gitops.GitError) and supervisor.resumable(supervisor.last_goal):
            return _halted(supervisor.last_goal)  # the goal row exists: this is a halt, not a refusal
        return 2
    except FenceLost as exc:
        print(f"ah orchestrate: {exc}; stopped without further writes", file=sys.stderr)
        return 1
    return _print_goal(settings, goal)


def _by_agent() -> bool:
    """Started for a client of the MCP server: whoever answers here is not a person."""
    return os.environ.get("AGENT_HARNESS_SURFACE") == "mcp"


def _start_it() -> bool:
    """Ask the person at the terminal, who has just read the graph."""
    return hostexec.read_tty_line("Start it now? Type yes: ") == "yes"


def _wait_or_detach(settings: Settings, supervisor: Any, goal: str, *, detach: bool) -> int | None:
    """The exit code when ``goal`` is not run in this process: it waits for its approval, or runs in the background."""
    from . import serve
    from .supervisor import wake

    asked = supervisor.status(goal)["approval"]
    if asked and not detach and not _by_agent() and hostexec.tty_available() and _start_it():
        supervisor.events.decide(asked, True, "at the terminal")
        asked = None
    if asked:
        print(f"goal {goal} waits for your approval: ah approve {asked}    (ah deny {asked} drops it)")
    elif detach:
        wake(settings, goal)
        print(f"goal {goal} runs in the background: ah goal status {goal}")
    if detach:
        serve.deliver(supervisor.events, settings.section("serve"), serve.notify_desktop)
        return 0
    return 2 if asked else None


def _propose(settings: Settings, goal: str, run_id: str | None = None) -> tuple[Run, Any]:
    """Goal → reviewed task graph in a run directory of its own, and ``None`` instead of a graph that nobody approved.
    Starts nothing."""
    from .config import ConfigError
    from .engines import BudgetExhausted, WorkerBlocked
    from .planner import Proposal, propose

    run = Run.new(settings, run_id, prefix="plan-")
    run.meta(id=run.id, kind="plan", task=goal, status="planning")
    try:
        proposal = propose(settings, goal, run=run)
    except (BudgetExhausted, WorkerBlocked, ConfigError) as exc:
        proposal = Proposal("budget" if isinstance(exc, BudgetExhausted) else "blocked",
                            reason=hostexec.reason_text(exc))
    except BaseException as exc:
        run.meta(status="blocked" if isinstance(exc, Exception) else "cancelled",
                 reason=hostexec.reason_text(f"{type(exc).__name__}: {exc}"))
        raise
    run.meta(status=proposal.status, reason=proposal.reason)
    run.finish([f"- {proposal.status}: {proposal.reason or 'approved by the reviewer'}"])
    if proposal.validated is not None:
        print(_graph_text(proposal.validated))
        print(_estimate_text(settings, proposal.validated))
    path = run.dir / "graph.json"
    if path.exists():
        print(f"task graph: {path}")
    if proposal.status != "ready":
        print(f"ah orchestrate: {proposal.status}: {proposal.reason}; report {run.dir / 'report.md'}", file=sys.stderr)
        return run, None
    return run, proposal.validated


def _estimate_text(settings: Settings, validated: Any) -> str:
    from . import budget

    estimate = budget.estimate(settings, validated, ledger(settings).rows(since=usage.since_timestamp("60d")))
    low, high = estimate["low"], estimate["high"]
    tokens = "tokens unknown" if low["tokens"] is None else f"{low['tokens']:,}-{high['tokens']:,} quota tokens"
    basis = ", ".join(f"{count} {role}" for role, count in estimate["basis"].items())
    return (f"estimate: {low['executor']}-{high['executor']} executor and {low['reviewer']}-{high['reviewer']} "
            f"reviewer calls, {tokens} (measured calls in 60 days: {basis})")


def _text(value: Any) -> str:
    """Graph text for the approver, quoted on one line: letters of every language as they are, control and
    bidirectional characters as escapes, so that they cannot hide anything."""
    return hostexec.printable(json.dumps(str(value), ensure_ascii=False))


def _graph_text(validated: Any) -> str:
    """What the approver signs: the hash and every field that tells an agent what to do."""
    graph = validated.graph
    lines = [f"graph {validated.graph_hash}", f"  goal: {_text(graph['goal_summary'])}"]
    if graph.get("contract"):
        lines.append(f"  contract: {_text(graph['contract'])}")
    lines += [f"  acceptance: {_text(item)}" for item in graph.get("acceptance") or []]
    for node in validated.nodes:
        lines += [f"  {node['id']} [{node['kind']}, {node['role']}] deps={node['deps']} "
                  f"write_set={node['params'].get('write_set', [])}",
                  f"    task: {_text(node['task'])}", f"    done_when: {_text(node['done_when'])}"]
    lines += [f"  added overlap edge {src} -> {dst}" for src, dst in validated.overlap_edges]
    if graph.get("shared_files"):
        lines.append(f"  shared_files: {graph['shared_files']}")
    return "\n".join([*lines, "budget " + json.dumps(validated.limits, sort_keys=True)])


def _halted(goal: str) -> int:
    print(f"goal {goal} is halted and can continue: ah goal resume {goal}", file=sys.stderr)
    return 1


def _quarantine_help(goal: str | None = None) -> None:
    print("Inspect and release the sandbox record with ah quarantine.", file=sys.stderr)
    if goal is not None:
        print(f"Then run ah goal resume {goal}", file=sys.stderr)


def _goal_state(status: dict[str, Any]) -> str:
    lines = f"goal {status['goal']}: {status['phase']}" + (f" ({status['status']})" if status["status"] else "")
    if status["wake_at"]:
        until = time.strftime("%Y-%m-%d %H:%M", time.localtime(status["wake_at"]))
        lines += f"\n  waiting for quota until {until}; to go on now or later: ah goal resume {status['goal']}"
    if status["approval"]:
        lines += f"\n  waiting for your approval: ah approve {status['approval']}"
    return lines


def _print_goal(settings: Settings, goal: str, success: str = "ready") -> int:
    from .supervisor import Supervisor

    status = Supervisor(settings).status(goal)
    print(_goal_state(status))
    if status["status"].startswith("blocked:sandbox_quarantine:"):
        _quarantine_help(goal)
    return 0 if status["phase"] == success else 1


@pipeline_sigterm(stop_goal)
def cmd_goal(args: argparse.Namespace, settings: Settings) -> int:
    from .core.graph import FenceLost, GraphError
    from .supervisor import StartRefused, Supervisor

    _need_root(settings)
    supervisor = Supervisor(settings)
    try:
        if args.goal_command == "status" and not args.id:
            goals = [supervisor.status(row["id"]) for row in supervisor.store.unfinished()]
            print(json.dumps(goals, indent=1, sort_keys=True) if args.json
                  else "\n".join(map(_goal_state, goals)) or "no unfinished goal")
            return 0
        if args.goal_command == "status":
            status = supervisor.status(args.id)
            if args.json:
                print(json.dumps(status, indent=1, sort_keys=True))
            else:
                print(_goal_state(status))
                print(f"  branch {status['branch']}, verified head {str(status['verified_head'])[:10]}")
                for node in status["nodes"]:
                    state = f"tests {node['tests']}"
                    if claims := node.get("claims"):
                        state = (f"{claims['accepted']} claims, {claims['unverified']} unverified, "
                                 f"{sum(claims['dropped'].values())} dropped")
                    print(f"  {node['id']}: {node['status']} (attempt {node['attempt']}, {state})"
                          + (f" - {node['reason']}" if node["reason"] else ""))
                for note in status["notes"]:
                    print(f"  note: {note}")
            return 0
        if args.goal_command == "report":
            print(supervisor.report(args.id))
            return 0
        if args.goal_command == "cancel":
            if not supervisor.cancel(args.id):
                print(f"goal {args.id}: cancel request recorded and will be applied by the process that has the goal, "
                      f"or by `ah serve` or `ah goal resume {args.id}` when that process is gone")
            return _print_goal(settings, args.id, success="cancelled")
        goal = supervisor.resume(args.id, announce=lambda: print(
            "resuming: finished attempts are merged; a parked one goes on; attempts that did not finish are discarded "
            "and re-run as N+1"), wait=args.wait)
    except gitops.SandboxQuarantineError as exc:
        print(f"ah goal: {exc}", file=sys.stderr)
        _quarantine_help(args.id)
        return 1 if args.goal_command == "cancel" else 2
    except (StartRefused, GraphError, gitops.GitError) as exc:
        print(f"ah goal: {exc}", file=sys.stderr)
        if not isinstance(exc, StartRefused) and supervisor.resumable(args.id):
            return _halted(args.id)
        return 1 if args.goal_command == "cancel" else 2
    except FenceLost as exc:
        print(f"ah goal: {exc}; stopped without further writes", file=sys.stderr)
        return 1
    finally:
        if args.goal_command == "resume" and args.wait:  # in the background: nobody reads what this prints
            from . import serve

            serve.deliver(supervisor.events, settings.section("serve"), serve.notify_desktop)
    return _print_goal(settings, goal)


# --- ship / review / merge ---------------------------------------------------------

def _goals(settings: Settings, name: str) -> Any:
    """The supervisor when ``name`` is a goal, else ``None``."""
    from .supervisor import Supervisor

    if not (settings.state_dir / "serve.db").exists():
        return None
    supervisor = Supervisor(settings)
    return supervisor if supervisor.store.goal(name) else None


def _load(settings: Settings, name: str, *, merging: bool = False) -> dict[str, Any]:
    """The metadata of a finished goal or of a run that has a branch."""
    from .supervisor import StartRefused

    goals = _goals(settings, name)
    meta = goals.delivery(name, merging=merging) if goals else load_run(settings, name)
    if not meta.get("branch"):  # a plan, a review, or a run that ended before its worktree
        raise StartRefused(f"{name} ({meta.get('kind', 'run')}) has no branch: there is nothing to ship or merge")
    return meta


def cmd_ship(args: argparse.Namespace, settings: Settings) -> int:
    from .supervisor import StartRefused

    try:
        pr = ship(settings, _load(settings, args.run), executor=args.executor, merge=args.merge)
    except (ShipError, StartRefused, gitops.GitError, FileNotFoundError) as exc:
        print(f"ah ship: {exc}", file=sys.stderr)
        return 1
    print(pr)
    return 0


def cmd_review(args: argparse.Namespace, settings: Settings) -> int:
    root = _need_root(settings)
    run = Run.new(settings, args.run_id, prefix="review-")
    run.meta(id=run.id, kind="review", pr=args.pr)
    if args.pr:
        try:
            verdict = review_pr(settings, args.pr, cwd=root, log_dir=run.dir, post=args.post)
        except ShipError as exc:
            print(f"ah review: {exc}", file=sys.stderr)
            return 1
    else:
        from .pipeline import VERDICT_SCHEMA, prompt, review_with_retry

        try:
            checkout = gitops.checkout_of(root, Path.cwd())
            if changed := gitops.untrusted_agent_config(root, checkout):
                raise gitops.GitError(f"agent configuration in {checkout} differs from the main checkout "
                                      f"({', '.join(changed[:10])}); not running a reviewer there. "
                                      "Push the branch and use --pr")
            base = gitops.check_ref(args.base, "--base") if args.base else gitops.configured_base(settings)
            edits = gitops.git_process("diff", "--no-ext-diff", "--no-textconv", "--no-color", gitops.SUBMODULES_SKIP,
                                       "HEAD", "--", cwd=checkout, errors="replace")
            if edits.returncode != 0:  # the reviewer would not know that the edits are missing
                raise gitops.GitError(f"git diff HEAD: {edits.stderr.strip()}")
            diff = gitops.diff_text(checkout, base, "HEAD", three_dot=True) + "\n" + edits.stdout
        except gitops.GitError as exc:
            print(f"ah review: {exc}", file=sys.stderr)
            return 1
        run.meta(checkout=str(checkout), base=base)
        print(f"ah review: {checkout} against {base}", file=sys.stderr)
        call, verdict = review_with_retry(
            lambda text: run_role(settings, "reviewer", text, cwd=checkout, schema=VERDICT_SCHEMA, log_dir=run.dir,
                                  wait_for_quota=False),
            prompt("pr_review", settings, title=f"working tree vs {base}", body="", diff=clip_diff(diff)),
            on_invalid=lambda text: run.save("review.invalid.txt", text))
        run.save("review.raw.txt", call.text)
    from .pipeline import approved
    from .ship import format_review

    run.save("review.json", json.dumps(verdict, indent=1))
    print(format_review(verdict))
    return 0 if approved(verdict) else 1


def cmd_merge(args: argparse.Namespace, settings: Settings) -> int:
    from .supervisor import StartRefused

    try:
        meta = _load(settings, args.run, merging=True)
        if meta.get("worktree"):
            gitops.check_quarantine(Path(meta["worktree"]))
        head = gitops.merge_locally(settings, meta["branch"])
    except (StartRefused, gitops.GitError, FileNotFoundError) as exc:
        print(f"ah merge: {exc}", file=sys.stderr)
        return 1
    print(f"merged {meta['branch']} → {head}")
    return 0


def cmd_runs(args: argparse.Namespace, settings: Settings) -> int:
    from .pipeline import format_tests

    runs_dir = settings.state_dir / "runs"
    for path in sorted(runs_dir.glob("*/run.json"))[-args.limit:]:
        meta = json.loads(path.read_text(encoding="utf-8"))
        alive = Path(meta["worktree"]).exists() if meta.get("worktree") else False
        print(f"{meta.get('id', path.parent.name):24s} {meta.get('status', meta.get('kind', '?')):10s} "
              f"{meta.get('pr', '') or ('worktree' if alive else '')} "
              + ("task graph, nothing was run" if meta.get("kind") == "plan"
                 else format_tests(meta.get("tests_status", "unknown"))))
    return 0


def cmd_clean(args: argparse.Namespace, settings: Settings) -> int:
    from .supervisor import StartRefused

    _need_root(settings)
    skipped = False
    names = set(args.runs)
    for name in args.runs:
        try:
            if goals := _goals(settings, name):
                goals.record(name)
        except StartRefused as exc:
            print(f"skipped {name}: {exc}")
            names.discard(name)
            skipped = True
    runs = sorted((settings.state_dir / "runs").glob("*/run.json"))
    targets = [p for p in runs if args.all or p.parent.name in names]
    try:
        for reason in testbox.clean_scratch(settings):
            print(hostexec.reason_text(reason))
            skipped = True
    except (OSError, ValueError) as exc:
        print(hostexec.reason_text(f"skipped sandbox scratch: {exc}"))
        skipped = True
    for path in targets:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("worktree") and Path(meta["worktree"]).exists():
            keep_branch = bool(meta.get("pr")) and not args.delete_branches
            try:
                gitops.remove_worktree(settings, Path(meta["worktree"]), meta.get("branch"),
                                      delete_branch=not keep_branch, force=args.force)
            except gitops.GitError as exc:
                hint = "" if isinstance(exc, gitops.SandboxQuarantineError) else " (use --force to remove anyway)"
                print(hostexec.reason_text(f"skipped {meta.get('id', path.parent.name)}: {exc}{hint}"))
                skipped = True
                continue
            print(hostexec.reason_text(f"removed worktree {meta['worktree']}"))
        elif path.parent.name in names:
            print(f"{path.parent.name}: no worktree to remove (its logs are kept)")
    try:
        gitops.prune_worktrees(settings.root)
    except gitops.SandboxQuarantineError as exc:
        print(hostexec.reason_text(f"skipped worktree pruning: {exc}"))
        return 1
    return 1 if skipped else 0


QUARANTINE_CHECK = ("before releasing a record, check that all processes of that run have ended, and inspect its "
                    "worktree: releasing does not clean or verify anything")


def cmd_quarantine(args: argparse.Namespace, settings: Settings) -> int:
    action = args.action
    if action and (os.environ.get(hostexec.SURFACE_ENV) == "mcp" or not hostexec.tty_available()):
        sys.exit(f"ah quarantine {action} requires a person at an interactive terminal")
    if action == "stop" and sys.platform != "darwin":
        sys.exit("ah quarantine stop requires macOS")
    try:
        records = testbox.blocking_records()
        for record in records:
            if action:
                if record.path.stem != args.id:
                    continue
                if action == "stop":
                    sandbox.leftovers(record, stop=True)
                    print(f"stopped: {args.id} remains quarantined")
                    return 0
                if record.state != "quarantined":
                    raise ValueError("execution owner is still alive")
                marker_dir = None
                if sys.platform == "darwin":
                    try:
                        marker_dir, pids = sandbox.leftovers(record, release=True)
                    except quarantine.NoMarkers as exc:  # else such a record could never be released
                        pids = []
                        print(hostexec.reason_text(f"warning: cannot tell which processes belong to it: {exc}"))
                    if pids:
                        raise ValueError(f"processes still alive, run ah quarantine stop {args.id} first")
                print(QUARANTINE_CHECK)
                quarantine.release(record, args.note)
                print(f"released {args.id}")
                if marker_dir is not None:
                    for name in ("allow", "deny"):
                        (marker_dir / name).unlink()
                    marker_dir.rmdir()
                return 0
            paths = [path for path, _ in record.scope or ()] or [record.worktree or "unknown"]
            age = max(0, int(time.time() - record.path.lstat().st_mtime))
            details = f"{record.path.stem} {record.state} {age}s {record.reason or 'execution still active'} "
            details += " ".join(map(str, paths))
            if sys.platform == "darwin":
                try:
                    _, pids = sandbox.leftovers(record)
                    details += " | live PIDs: " + (", ".join(map(str, pids)) or "none")
                except (OSError, ValueError) as exc:
                    details += f" | process inspection unavailable: {exc}"
            print(hostexec.reason_text(details))
    except (OSError, ValueError) as exc:
        sys.exit(hostexec.reason_text(f"ah quarantine: {exc}"))
    if action:
        sys.exit(hostexec.reason_text(f"no blocking execution record {args.id!r}"))
    print(QUARANTINE_CHECK if records else "no blocking execution records")
    return 0


def cmd_skills(args: argparse.Namespace, settings: Settings) -> int:
    source = TEMPLATES / "SKILL.md"
    if args.project:
        root = _need_root(settings)
        targets = [root / ".claude" / "skills", root / ".agents" / "skills"]
    else:
        targets = [Path.home() / ".claude" / "skills", Path.home() / ".codex" / "skills"]
    for base in targets:
        target = base / "agent-harness" / "SKILL.md"
        if target.parent.is_symlink():
            print(f"skip {target.parent} (a symlink; managed elsewhere)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
        print(f"installed {target}")
    return 0


def cmd_mcp(args: argparse.Namespace, settings: Settings) -> int:
    from .mcp import serve

    return serve()


# --- parser ------------------------------------------------------------------------

def _ago(stamp: float) -> str:
    seconds = max(0, time.time() - stamp)
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{seconds / size:.0f}{unit} ago"
    return "just now"


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    from . import serve

    if settings.root is None:
        sys.exit("ah serve: run it inside a git repository")
    if args.install:
        path, plist = serve.launch_agent(settings)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(plist, encoding="utf-8")
        subprocess.run(["launchctl", "unload", path], capture_output=True, check=False)
        subprocess.run(["launchctl", "load", path], check=False)
        print(f"installed {path}; logs in {settings.state_dir / 'serve.log'} (remove: launchctl unload {path})")
        return 0
    service = serve.Service(settings)
    if args.web:
        from . import web

        _server, url = web.start(web.WebApp(service), port=args.port)
        print(f"web chat: {url}", flush=True)
        if args.open:
            import webbrowser

            webbrowser.open(url)
    if args.once:
        found, handled = service.run_once(github=not args.no_github)
        print(f"{found} new GitHub event(s); {handled} batch(es) handled")
        return 0
    service.run_forever(poll_seconds=args.poll, github=not args.no_github)
    return 0


def cmd_web(args: argparse.Namespace, settings: Settings) -> int:
    from . import web

    if settings.root is None:
        sys.exit("ah web: run it inside a git repository")
    url = f"http://127.0.0.1:{args.port}/#token={web.token_for(settings)}"
    print(url + "\n(the page is served by `ah serve --web`; start it if it is not running)")
    if args.open:
        import webbrowser

        webbrowser.open(url)
    return 0


def cmd_ship_session(args: argparse.Namespace, settings: Settings) -> int:
    from . import serve

    serve.request_ship(settings, args.session, " ".join(args.title or []))
    print(f"asked to ship {args.session}; `ah serve` commits it and asks your approval before pushing")
    return 0


def cmd_send(args: argparse.Namespace, settings: Settings) -> int:
    from . import serve

    session, event = serve.send(settings, " ".join(args.text), args.session)
    print(f"queued for session {session}" + ("" if event else " (duplicate ignored)") +
          "; `ah serve` handles it, `ah notifications` shows the reply")
    return 0


def cmd_decide(args: argparse.Namespace, settings: Settings) -> int:
    from . import serve
    from .approval import ACTION

    store = serve.store_for(settings)
    approval = store.approval(args.id)
    if approval is None:
        sys.exit(f"no approval {args.id!r}; pending: " + (", ".join(a["id"] for a in store.approvals()) or "none"))
    approve = args.func_name == "approve"
    human = False
    if approve and hostexec.unreviewable(approval):
        sys.exit(f"approval {args.id} cannot be approved: {hostexec.unreviewable(approval)}")
    if approve and human_only(approval):
        # Running the repository's test command or a chat session's shell command on the host, or a write to a
        # protected path: only a person at a terminal can allow it.
        if _by_agent() or not hostexec.tty_available():
            sys.exit(f"approval {args.id} runs code on this machine unsandboxed or changes what runs later (the "
                     "repository's test command, a shell command or a write to a protected path); approve it "
                     "yourself from an interactive terminal (`ah approve` needs a tty), not from a script, an "
                     "agent or MCP")
        # What will run, from the stored call itself (the tool and the whole command, an edit or write in full), not
        # the model's words (a one-line untrusted note before the command). A footer with the numbers of the stored
        # call comes last, right before the question.
        summary = hostexec.describe_approval(approval, full=True) + "\n" + hostexec.approval_footer(approval)
        print(summary)
        hostexec.write_tty(summary)  # also on the terminal itself: redirecting stdout cannot hide the command
        if hostexec.read_tty_line(f"Type 'approve {args.id}' to allow it: ") != f"approve {args.id}":
            sys.exit("not approved: the confirmation did not match")
        human = True
    if approve and approval["action"] == ACTION:
        if _by_agent():
            sys.exit(f"approval {args.id} starts a goal: that is for a person, not for an agent or MCP")
        print(hostexec.describe_approval(approval))
        if hostexec.tty_available() and not _start_it():
            sys.exit("not approved: the goal still waits")
    if not store.decide(args.id, approve, args.note or "", human=human):
        sys.exit(f"approval {args.id} was already answered ({approval['status']})")
    if approval["action"] == ACTION:
        from .supervisor import StartRefused, Supervisor, wake

        goal = approval["detail"]["goal"]
        if approve:
            wake(settings, goal)
            print(f"approved: goal {goal} runs in the background: ah goal status {goal}")
            return 0
        try:
            Supervisor(settings).cancel(goal)
        except StartRefused as exc:
            sys.exit(f"denied: {exc}")
        print(f"denied: goal {goal} was dropped")
        return 0
    waiting = "ah do continues" if approval["action"] == hostexec.ACTION else "ah serve continues"
    print(f"{'approved' if approve else 'denied'}: {hostexec.printable(approval['title'])} ({waiting})")
    return 0


def cmd_notifications(args: argparse.Namespace, settings: Settings) -> int:
    from . import serve

    store = serve.store_for(settings)
    pending = store.approvals()
    if pending:
        print("Waiting for you:")
        for approval in pending:
            print(f"  [{approval['id']}] {hostexec.printable(approval['title'])} ({_ago(approval['created'])})")
            # Always whole: who answers has to know what was left out, and a command or a plan cut at some line is not
            # what will run.
            for line in hostexec.describe_approval(approval, title_fallback=False).strip().splitlines():
                print(f"      {line}")
            print(f"      ah approve {approval['id']}   ·   ah deny {approval['id']}")
        print()
    notes = store.notifications(unseen=not args.all, limit=args.limit, mark_seen=True)
    for note in notes:
        if note["kind"] == "approval":
            continue
        print(f"- {hostexec.printable(note['title'])} ({_ago(note['created'])})")
        if note["body"]:
            print("  " + hostexec.printable(note["body"].strip(), multiline=True).replace("\n", "\n  ")[:3000])
    if not pending and not notes:
        print("nothing new" + ("" if args.all else " (--all shows earlier ones)"))
    return 0


def cmd_inbox(args: argparse.Namespace, settings: Settings) -> int:
    from . import serve

    for event in serve.store_for(settings).events(limit=args.limit):
        payload = json.dumps(event["payload"], ensure_ascii=False)[:100]
        print(f"{event['id']:>5} {event['status']:<8} {event['kind']:<10} {event['session'] or '-':<22} "
              f"{_ago(event['created']):>9}  {payload}")
    return 0


def cmd_timer(args: argparse.Namespace, settings: Settings) -> int:
    from datetime import datetime

    from . import serve

    store = serve.store_for(settings)
    if args.action == "list":
        for timer in store.timers():
            when = datetime.fromtimestamp(timer["next_due"]).strftime("%Y-%m-%d %H:%M")
            repeat = f"every {timer['every']:.0f}s" if timer["kind"] == "every" else "once"
            payload = json.dumps(timer["payload"], ensure_ascii=False)[:80]
            print(f"{timer['name']:<20} {repeat:<14} next {when}  {payload}")
        return 0
    if args.action == "rm":
        return 0 if store.cancel_timer(args.name) else (print(f"no timer {args.name!r}") or 1)
    if not args.message or not (args.every or args.at or args.after):
        sys.exit("ah timer add NAME --message TEXT (--every 1d | --after 30m | --at 'YYYY-MM-DD HH:MM')")
    payload = {"text": args.message}
    session = args.session or f"timer-{args.name}"
    if args.every:
        store.schedule(args.name, "message", payload, every=serve.parse_duration(args.every), session=session)
    else:
        at = (time.time() + serve.parse_duration(args.after)) if args.after else \
            datetime.strptime(args.at, "%Y-%m-%d %H:%M").timestamp()
        store.schedule(args.name, "message", payload, at=at, session=session)
    print(f"timer {args.name} saved (session {session})")
    return 0


def cmd_memory(args: argparse.Namespace, settings: Settings) -> int:
    from . import serve

    memory = serve.memory_for(settings)
    if args.action == "list":
        print(memory.index_text() or "no notes yet")
    elif args.action == "show":
        print(memory.read(args.name))
    elif args.action == "add":
        memory.write(args.name, args.description, args.text)
        print(f"saved {args.name}")
    elif args.action == "forget":
        print("forgotten" if memory.forget(args.name) else f"no note {args.name!r}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ah", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"agent-harness {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="set up this machine (model access) and this repository")
    p.add_argument("--ci", action="store_true", help="also write .github/workflows/ci.yml")
    p.add_argument("--force", action="store_true", help="rewrite the project config")
    p.add_argument("--yes", action="store_true", help="accept the detected defaults without asking")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--machine", action="store_true", help="only the machine settings")
    scope.add_argument("--project", action="store_true", help="only this repository")
    p.set_defaults(func=cmd_init)

    sub.add_parser("doctor", help="check the setup").set_defaults(func=cmd_doctor)
    sub.add_parser("status", help="accounts, roles, budgets, recent calls").set_defaults(func=cmd_status)

    p = sub.add_parser("usage", help="calls, tokens, cache hit rate and cost from the usage ledger")
    p.add_argument("--since", default="today", help="today | week | month | 7d | YYYY-MM-DD | all")
    p.add_argument("--by", default="role", help="comma list of: surface, project, session, role, engine, "
                                                 "model, route, billing, day")
    for key in ("project", "role", "model", "route", "engine", "surface"):
        p.add_argument(f"--{key}", help=f"filter by {key} (glob)")
    p.add_argument("--calls", action="store_true", help="list individual calls instead of totals")
    p.add_argument("--format", choices=("table", "csv", "json"), default="table")
    p.set_defaults(func=cmd_usage)

    p = sub.add_parser("chat", help="chat with a coding agent on any configured provider (API key or gateway)")
    p.add_argument("prompt", nargs="?", help="one message, then exit; omit for an interactive chat")
    p.add_argument("--provider", help="a [providers.<name>] entry")
    p.add_argument("--model")
    p.add_argument("--tools", choices=("read", "edit"), help="read-only or editing tools (default edit)")
    p.add_argument("--yes", action="store_true",
                   help="approve edits and writes that are asked about, except to protected paths; shell commands "
                        "are never approved by --yes (asked at a terminal, refused when unattended). Use with care")
    p.add_argument("--max-turns", type=int, default=40)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("run", help="one role call")
    p.add_argument("role")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--cwd", type=Path)
    p.add_argument("--schema", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--timeout", type=int, default=3600)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("research", help="web research brief")
    p.add_argument("question")
    p.add_argument("--context")
    p.add_argument("--out", type=Path)
    p.add_argument("--run-id")
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("do", help="plan → execute → test → review in a worktree")
    p.add_argument("text", nargs="?", help="task text (or --task FILE)")
    p.add_argument("--task", type=Path)
    p.add_argument("--plan", type=Path, help="skip planning and use this approved plan")
    p.add_argument("--run-id")
    p.add_argument("--planner", default="planner")
    p.add_argument("--executor", default="executor")
    p.add_argument("--max-rounds", type=int)
    p.add_argument("--research", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--tests", help="test command for this run")
    p.add_argument("--host-tests", action="store_true", help="run tests on the host with approval or user opt-in")
    p.add_argument("--ship", action="store_true", help="ship when ready")
    p.set_defaults(func=cmd_do)

    p = sub.add_parser("orchestrate", help="plan a goal as a task graph and run it on a goal branch")
    p.add_argument("goal", nargs="?", help="what to do: without --graph, plans a reviewed task graph for it, asks for "
                                           "your approval and runs it")
    p.add_argument("--task", type=Path, help="file with the goal")
    p.add_argument("--graph", type=Path, help="task graph JSON file")
    p.add_argument("--approve", metavar="HASH", help="the hash of --graph, printed by a dry run")
    p.add_argument("--dry-run", action="store_true", help="print the graph, start nothing")
    p.add_argument("--detach", action="store_true", help="run the goal in the background, once it is approved")
    p.add_argument("--run-id", help="name of the planning run")
    p.set_defaults(func=cmd_orchestrate)

    p = sub.add_parser("goal", help="show, read, resume or cancel an orchestrated goal")
    goal_sub = p.add_subparsers(dest="goal_command", required=True)
    q = goal_sub.add_parser("status", help="print a goal's state, or every unfinished goal's")
    q.add_argument("id", nargs="?")
    q.add_argument("--json", action="store_true")
    q = goal_sub.add_parser("report", help="print what the reading tasks of a goal found")
    q.add_argument("id")
    q = goal_sub.add_parser("resume", help="start an approved goal, or claim a released or expired lease and continue")
    q.add_argument("id")
    q.add_argument("--wait", action="store_true", help="stay for as long as the quota takes, and notify at the end")
    q = goal_sub.add_parser("cancel", help="request cancellation and wait for the goal to stop")
    q.add_argument("id")
    p.set_defaults(func=cmd_goal)

    p = sub.add_parser("ship", help="push, PR, CI, review, merge per policy")
    p.add_argument("run", help="a run, or a goal that is ready or partial")
    p.add_argument("--executor", default="executor")
    p.add_argument("--merge", choices=["manual", "auto"])
    p.set_defaults(func=cmd_ship)

    p = sub.add_parser("review", help="review a PR or the current branch")
    p.add_argument("--pr")
    p.add_argument("--base")
    p.add_argument("--post", action="store_true", help="post the review on the PR")
    p.add_argument("--run-id")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("merge", help="guarded local merge of a run's or a ready goal's branch")
    p.add_argument("run")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("runs", help="list runs")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("clean", help="remove run worktrees (logs are kept)")
    p.add_argument("runs", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--delete-branches", action="store_true", help="also delete branches that have a PR")
    p.add_argument("--force", action="store_true",
                   help="remove even with uncommitted changes or commits that are not merged or pushed")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("quarantine", help="list blocking sandbox records, stop processes or release a record")
    p.set_defaults(func=cmd_quarantine)
    actions = p.add_subparsers(dest="action")
    actions.add_parser("stop").add_argument("id")
    release = actions.add_parser("release")
    release.add_argument("id")
    release.add_argument("--note", required=True)

    p = sub.add_parser("mcp", help="serve the harness as an MCP server on stdio (for Claude Code, Codex, ...)")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("serve", help="always-on service: GitHub CI fixes, chat sessions, timers, approvals")
    p.add_argument("--poll", type=float, help="seconds between GitHub polls (default [serve] poll_seconds or 180)")
    p.add_argument("--once", action="store_true", help="poll once, handle what is due, exit")
    p.add_argument("--no-github", action="store_true", help="do not poll GitHub")
    p.add_argument("--install", action="store_true", help="macOS: keep it running with a LaunchAgent")
    p.add_argument("--web", action="store_true", help="also serve the web chat on 127.0.0.1")
    p.add_argument("--port", type=int, default=8765, help="web chat port (default 8765)")
    p.add_argument("--open", action="store_true", help="open the web chat in the browser")
    p.set_defaults(func=cmd_serve)
    p = sub.add_parser("web", help="print (or open) the web chat URL of `ah serve --web`")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")
    p.set_defaults(func=cmd_web)
    p = sub.add_parser("ship-session", help="ship a chat session's changes as a PR (asks approval first)")
    p.add_argument("session")
    p.add_argument("title", nargs="*")
    p.set_defaults(func=cmd_ship_session)
    p = sub.add_parser("send", help="send a message to the always-on agent (a chat session)")
    p.add_argument("text", nargs="+")
    p.add_argument("--session", help="continue this session (default: a new one)")
    p.set_defaults(func=cmd_send)
    for name, what in (("approve", "approve"), ("deny", "deny")):
        p = sub.add_parser(name, help=f"{what} a pending request from ah serve")
        p.add_argument("id")
        p.add_argument("--note", help="a note for the agent")
        p.set_defaults(func=cmd_decide, func_name=name)
    p = sub.add_parser("notifications", help="approvals waiting for you and outcomes from ah serve")
    p.add_argument("--all", action="store_true", help="include ones already shown")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_notifications)
    p = sub.add_parser("inbox", help="recent events of the always-on service")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(func=cmd_inbox)
    p = sub.add_parser("timer", help="scheduled messages for the always-on agent")
    p.add_argument("action", choices=["add", "list", "rm"])
    p.add_argument("name", nargs="?", default="")
    p.add_argument("--message")
    p.add_argument("--every", help="repeat: 30m, 6h, 1d")
    p.add_argument("--after", help="once, after: 30m, 2h")
    p.add_argument("--at", help="once, at 'YYYY-MM-DD HH:MM'")
    p.add_argument("--session")
    p.set_defaults(func=cmd_timer)
    p = sub.add_parser("memory", help="project memory notes (.agent-harness/memory)")
    p.add_argument("action", choices=["list", "show", "add", "forget"])
    p.add_argument("name", nargs="?", default="")
    p.add_argument("description", nargs="?", default="")
    p.add_argument("text", nargs="?", default="")
    p.set_defaults(func=cmd_memory)
    p = sub.add_parser("skills", help="install the head-agent skill")
    p.add_argument("action", choices=["install"])
    p.add_argument("--project", action="store_true", help="into this repository instead of your user folders")
    p.set_defaults(func=cmd_skills)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load()
    user_dir().mkdir(parents=True, exist_ok=True)
    return int(args.func(args, settings) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
