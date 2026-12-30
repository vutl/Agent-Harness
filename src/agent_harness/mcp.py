"""``ah mcp``: the harness as an MCP server (stdio, JSON-RPC 2.0, standard library only).

Any MCP client can use it, for example Claude Code (through the plugin in this repository) or
Codex (``codex mcp add agent-harness -- ah mcp``).

- Quick tools answer directly: status, usage, runs, run.
- Long work starts as a background job and returns a run id: do, goal, review, research. The client
  checks it later with ``harness_run``, a goal with ``harness_goal_status``.
- One job per project runs at a time (``[mcp] max_jobs``), because runs spend shared model quota.
- Shipping and merging are left to the CLI, because they push or change the main branch.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__, gitops, jobs
from .config import ConfigError, Settings, load
from .pipeline import RunCollision, generated_id, reserve_run_directory

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = """agent-harness runs coding work through several models: plan → plan review → execute in an
isolated git worktree → tests → review. Long runs return a run id at once; poll harness_run (every few
minutes, not seconds). Read the report and the diff before shipping; shipping and merging are done with
the `ah` CLI after the user agrees. For work too large for one change, harness_goal plans a graph of
tasks; the user approves it with `ah approve <id>`, never you. Runs spend the user's model quota: start
one only when the task needs it, and say so."""

_REPO = {"type": "string", "description": "repository path (default: the project the client opened)"}
TOOLS: list[dict[str, Any]] = [
    {"name": "harness_status", "description": "Accounts, cooldowns, roles, budgets and today's usage.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO}}},
    {"name": "harness_usage", "description": "Model calls, tokens, cache hit rate and cost from the usage ledger.",
     "inputSchema": {"type": "object", "properties": {
         "repo": _REPO, "since": {"type": "string", "description": "today | week | month | 7d | YYYY-MM-DD | all"},
         "by": {"type": "string", "description": "comma list: project, role, engine, model, route, day"}}}},
    {"name": "harness_runs", "description": "Recent harness runs and background jobs in this repository.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "limit": {"type": "integer"}}}},
    {"name": "harness_run", "description": "Status of one run or job: state, report, review findings, log tail.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "run_id": {"type": "string"}},
                     "required": ["run_id"]}},
    {"name": "harness_do",
     "description": "Start a multi-model change in the background: plan, plan review, execute in a git worktree, "
                    "tests, code review and fix rounds. It costs many model calls. Returns a run id at once. "
                    "Project tests use the sandbox on macOS 15.4 or later. With a test command and no available "
                    "sandbox, the run ends blocked. Host tests require a foreground `ah do --host-tests`. "
                    "Projects without a test command run normally.",
     "inputSchema": {"type": "object", "properties": {
         "repo": _REPO,
         "task": {"type": "string", "description": "the task, written like a ticket: goal, behaviour, constraints, "
                                                   "files, how to test"},
         "plan": {"type": "string", "description": "an approved plan; skips planning"},
         "executor": {"type": "string", "description": "role that writes the code (default executor)"},
         "research": {"type": "boolean", "description": "research the web before planning"}},
         "required": ["task"], "additionalProperties": False}},
    {"name": "harness_goal",
     "description": "Plan a larger goal in the background as a graph of tasks, reviewed by another model. Each task "
                    "is then coded, tested and reviewed on the goal's own branch. The goal starts after the user "
                    "approved its graph with `ah approve <id>`, or at once where their configuration allows it. "
                    "Returns the run id of the planning; harness_run shows the graph and the goal's id.",
     "inputSchema": {"type": "object", "properties": {
         "repo": _REPO,
         "goal": {"type": "string", "description": "what should be true at the end, with constraints and how to test"},
         "dry_run": {"type": "boolean", "description": "plan and review only; start nothing and ask nothing"}},
         "required": ["goal"], "additionalProperties": False}},
    {"name": "harness_goal_status",
     "description": "State of a goal: phase, tasks, budget, and the approval or quota it waits for. Without a goal "
                    "id, every unfinished goal. With report, what its reading tasks found.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "goal": {"type": "string"},
                                                      "report": {"type": "boolean"}}}},
    {"name": "harness_review", "description": "Start a code review of a PR, or of the branch checked out in repo "
                                              "(also a linked worktree) against its base, in the background. "
                                              "Returns a run id.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "pr": {"type": "string"},
                                                      "base": {"type": "string"}}}},
    {"name": "harness_research", "description": "Start a web research brief with sources, in the background. "
                                                "Returns a run id.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "question": {"type": "string"}},
                     "required": ["question"]}},
    {"name": "harness_notifications",
     "description": "What the always-on service (ah serve) wants the user to see: approvals waiting (with the "
                    "command the user runs to answer) and outcomes such as CI fixes and chat replies.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "all": {"type": "boolean"}}}},
    {"name": "harness_send",
     "description": "Queue a message for the always-on agent (ah serve) in a chat session; the reply arrives in "
                    "harness_notifications. Approvals are answered by the user with `ah approve`, never by you.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "text": {"type": "string"},
                                                      "session": {"type": "string"}}, "required": ["text"]}},
    {"name": "harness_cancel", "description": "Stop a running background job, or a goal.",
     "inputSchema": {"type": "object", "properties": {"repo": _REPO, "run_id": {"type": "string"}},
                     "required": ["run_id"]}},
]


class ToolFailure(Exception):
    pass


def _repo_path(arguments: dict[str, Any]) -> Path:
    repo = arguments.get("repo") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    path = Path(repo).expanduser()
    if not path.is_dir():
        raise ToolFailure(f"no such directory: {repo}")
    return path


def _settings(arguments: dict[str, Any]) -> Settings:
    return load(_repo_path(arguments))


def _cli(settings: Settings, *argv: str) -> str:
    """Run a quick ``ah`` command in-process and return its output."""
    from . import cli

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        try:
            args = cli.build_parser().parse_args(list(argv))
            args.func(args, settings)
        except SystemExit as exc:
            if exc.code not in (0, None):
                buffer.write(f"\n(exit {exc.code})")
    return buffer.getvalue().strip("\n") or "(no output)"


def _start(settings: Settings, kind: str, argv: list[str], *, task: str | None = None,
           plan: str | None = None, cwd: Path | None = None) -> str:
    """``cwd``: where the job runs, when that is not the main checkout."""
    if settings.root is None:
        raise ToolFailure("not inside a git repository; pass repo")
    limit = int(settings.section("mcp").get("max_jobs", 1))
    busy = jobs.running(settings)
    if len(busy) >= limit:
        raise ToolFailure(f"{len(busy)} harness job(s) already running ({', '.join(j['id'] for j in busy)}); "
                          f"wait for it or cancel it (limit [mcp] max_jobs = {limit})")
    while True:
        run_id = generated_id(f"{kind}-")
        try:
            directory = reserve_run_directory(settings, run_id, worktree=True)
        except (RunCollision, gitops.WorktreeCollision):
            continue
        inputs = settings.state_dir / "tasks"
        task_file, plan_file = inputs / f"{run_id}.md", inputs / f"{run_id}.plan.md"
        created = []
        # -P -E: see jobs.start
        command = [sys.executable, "-P", "-E", "-m", "agent_harness.cli", *argv, "--run-id", run_id]
        try:
            jobs.check_name(settings, run_id)
            for path in (task_file, plan_file):
                if gitops.path_occupied(path):
                    raise RunCollision(f"job input already occupied: {path}")
            for option, path, content in (("--task", task_file, task), ("--plan", plan_file, plan)):
                if content is None:
                    continue
                inputs.mkdir(parents=True, exist_ok=True)
                try:
                    handle = path.open("x", encoding="utf-8")
                except FileExistsError as exc:
                    raise RunCollision(f"job input already occupied: {path}") from exc
                created.append(path)
                with handle:
                    handle.write(content)
                command += [option, str(path)]
        except Exception as exc:
            for path in created:
                path.unlink()
            directory.rmdir()
            if isinstance(exc, (RunCollision, jobs.JobCollision)):
                continue
            raise
        try:
            jobs.start(settings, run_id, kind, command, cwd=cwd or settings.root)
        except jobs.JobCollision:
            for path in created:
                path.unlink()
            directory.rmdir()
            continue
        break
    return (f"started {kind} run {run_id} in {cwd or settings.root}.\n"
            f"Check it with harness_run(run_id={run_id!r}) every few minutes; it can take a long time.")


def _run_report(settings: Settings, run_id: str) -> str:
    parts = []
    job = jobs.status(settings, run_id)
    if job:
        line = f"job: {job['state']}"
        if "exit_code" in job:
            line += f" (exit {job['exit_code']})"
        parts.append(line + f", started {time.strftime('%Y-%m-%d %H:%M', time.localtime(job['started']))}")
    run_dir = settings.state_dir / "runs" / run_id
    meta_path = run_dir / "run.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        shown = ("status", "branch", "worktree", "base", "pr", "goal")
        parts.append("run: " + json.dumps({key: meta[key] for key in shown if meta.get(key)}))
    for name in ("report.md", "research.md"):
        if (run_dir / name).exists():
            parts.append(f"--- {name}\n" + (run_dir / name).read_text(encoding="utf-8")[-6000:])
    reviews = sorted(run_dir.glob("review*.json"), key=lambda path: path.stat().st_mtime)
    if reviews:
        parts.append(f"--- latest review ({reviews[-1].name})\n" + reviews[-1].read_text(encoding="utf-8")[-4000:])
    if job and job["log_tail"] and job["state"] not in jobs.ACTIVE_STATES:
        parts.append("--- log tail\n" + job["log_tail"][-2500:])
    elif job:
        lines = [line for line in job["log_tail"].splitlines() if line.strip()]
        parts.append("--- progress\n" + "\n".join(lines[-15:]))
    if not parts:
        raise ToolFailure(f"no run or job {run_id!r}")
    return "\n\n".join(parts)


def call_tool(name: str, arguments: dict[str, Any]) -> str:
    settings = _settings(arguments)
    if name == "harness_status":
        return _cli(settings, "status")
    if name == "harness_usage":
        return _cli(settings, "usage", "--since", str(arguments.get("since") or "today"),
                    "--by", str(arguments.get("by") or "role"))
    if name == "harness_runs":
        listing = _cli(settings, "runs", "--limit", str(int(arguments.get("limit") or 20)))
        busy = jobs.running(settings)
        details = [f"{j['id']} ({j['kind']})" + (" [cancelling]" if j["state"] == "cancelling" else "") for j in busy]
        return listing + ("\n\nrunning jobs: " + ", ".join(details) if details else "")
    if name == "harness_run":
        return _run_report(settings, str(arguments["run_id"]))
    if name == "harness_notifications":
        return _cli(settings, "notifications", *(["--all"] if arguments.get("all") else []))
    if name == "harness_send":
        from . import serve

        session, event = serve.send(settings, str(arguments["text"]), arguments.get("session"))
        return f"queued in session {session}" + ("" if event else " (duplicate)") + "; ah serve must be running"
    if name == "harness_cancel":
        from . import cli

        run_id = str(arguments["run_id"])
        if cli._goals(settings, run_id):
            return _cli(settings, "goal", "cancel", run_id)
        if not jobs.cancel(settings, run_id):
            return "not running"
        job = jobs.status(settings, run_id)
        return "cancelling" if job and job["state"] == "cancelling" else "cancelled"
    if name == "harness_goal_status":
        if arguments.get("report"):
            return _cli(settings, "goal", "report", str(arguments["goal"]))
        return _cli(settings, "goal", "status", *([str(arguments["goal"])] if arguments.get("goal") else []))
    if name in ("harness_do", "harness_goal"):
        schema = next(tool["inputSchema"] for tool in TOOLS if tool["name"] == name)
        if arguments.keys() - schema["properties"].keys():
            raise ToolFailure(f"unsupported {name} argument")
    if name == "harness_goal":
        return _start(settings, "plan", ["orchestrate", "--dry-run" if arguments.get("dry_run") else "--detach"],
                      task=str(arguments["goal"]))
    if name == "harness_do":
        argv = ["do"]
        if arguments.get("executor"):
            argv += ["--executor", str(arguments["executor"])]
        if arguments.get("research") is not None:
            argv.append("--research" if arguments["research"] else "--no-research")
        return _start(settings, "do", argv, task=str(arguments["task"]),
                      plan=str(arguments["plan"]) if arguments.get("plan") else None)
    if name == "harness_review":
        argv, cwd = ["review"], None
        if arguments.get("pr"):
            argv += ["--pr", str(arguments["pr"])]
        elif settings.root is not None:
            try:
                cwd = gitops.checkout_of(settings.root, _repo_path(arguments))
            except gitops.GitError as exc:
                raise ToolFailure(str(exc)) from exc
        if arguments.get("base"):
            argv += ["--base", str(arguments["base"])]
        return _start(settings, "review", argv, cwd=cwd)
    if name == "harness_research":
        return _start(settings, "research", ["research", str(arguments["question"])])
    raise ToolFailure(f"unknown tool {name!r}")


def handle(message: dict[str, Any], *, tools: list[dict[str, Any]] = TOOLS,
           call: Callable[[str, Any], str | tuple[str, bool]] | None = None,
           instructions: str = INSTRUCTIONS, server_name: str = "agent-harness") -> dict[str, Any] | None:
    """One JSON-RPC message in, one response out (None for notifications)."""
    method, params, msg_id = message.get("method"), message.get("params") or {}, message.get("id")
    if msg_id is None:
        return None                                    # notifications (initialized, cancelled, ...)

    def ok(result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def error(code: int, text: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": text}}

    if not isinstance(params, dict):
        return error(-32602, "params must be an object")
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return ok({"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": server_name, "version": __version__}, "instructions": instructions})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": tools})
    if method == "tools/call":
        name, arguments = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in {tool["name"] for tool in tools}:
            return error(-32602, f"unknown tool {name!r}")
        try:
            if call is None:
                call = call_tool
                arguments = arguments or {}
                if not isinstance(arguments, dict):
                    raise ToolFailure("arguments must be an object")
            result = call(name, arguments)
            text, failed = result if isinstance(result, tuple) else (result, False)
        except (ToolFailure, ConfigError, KeyError, ValueError, OSError) as exc:
            text, failed = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ToolFailure) else str(exc), True
        return ok({"content": [{"type": "text", "text": text}], "isError": failed})
    return error(-32601, f"method not found: {method}")


def serve(stdin: Any = None, stdout: Any = None, *,
          handler: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
          line_limit: int | None = None) -> int:
    """Answer one JSON message per line until the client leaves or sends a line longer than ``line_limit``."""
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    handler = handle if handler is None else handler
    while line := stdin.readline(-1 if line_limit is None else line_limit + 1):
        if line_limit is not None and len(line) > line_limit:
            break
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            response: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None,
                                               "error": {"code": -32700, "message": "parse error"}}
        else:
            batch = message if isinstance(message, list) else [message]
            replies = [r for r in (handler(m) for m in batch if isinstance(m, dict)) if r is not None]
            response = (replies if isinstance(message, list) else replies[0]) if replies else None
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()
    return 0
