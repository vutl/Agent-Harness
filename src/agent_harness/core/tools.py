"""Built-in tools and the permission policy for the harness's own agent loop.

Tools act inside one root directory. Paths that escape it, including through symlinks, are
refused. Every call passes the policy first.

Policy entries map ``tool`` or ``tool(pattern)`` to ``allow``, ``ask`` or ``deny``. The pattern is a
glob on the call's subject: the path for file tools, and for bash each simple command in the parsed
command line (``core.shell_policy``). When several entries match, the strictest wins
(deny > ask > allow). Built-in defaults:

- reading, searching and editing inside the root: allowed, except secret-looking files (ask), credential
  stores (deny) and edits to git hooks/config or the harness's own config (ask);
- exec: allow in the sandbox when a shell is supplied;
- bash: ask, except read-only git and listing commands, judged per simple command; shell features
  that could change what runs (substitution, redirection, subshells...) need an answer;
- test runners (``pytest``, ``npm test``, ``go test``, ``cargo test``...): ask, always. They run the repository's
  own code (and, after an edit, code the agent wrote) on the host, unsandboxed. A user who wants them allowed
  writes the rule in ``[permissions]``; even then they ask again once the session has edited files, unless
  ``tests_after_edit = "allow"``;
- ``git push``, ``rm -rf`` and package installs: ask.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import gitops, gitsafe
from . import shell_policy
from .providers import ToolCall, ToolSpec

MAX_OUTPUT = 20_000
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", "dist",
             "build", ".agent-harness"}
# Variables a child process never inherits: anything that looks like a credential, a connection string with a
# password (DATABASE_URL, *_DSN), a short password name (*_PASS, *_PWD), the Codex account directory, and the
# SSH agent socket (SSH_AUTH_SOCK: a process that can reach the agent can sign with the user's SSH keys, push
# and log in as the user without ever seeing a key file, so it is never handed to repository or agent code).
SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH|SSH_AUTH_SOCK|DATABASE_URL|_DSN$|_PASS$|_PWD$"
                        r"|^CODEX_HOME$", re.IGNORECASE)
# Harmless variables the broad pattern above would otherwise drop: git identity (GIT_AUTHOR_* matches AUTH) and a
# tokenizers flag (matches TOKEN) that test suites set.
SAFE_ENV = re.compile(r"^(GIT_AUTHOR_|GIT_COMMITTER_)|^TOKENIZERS_PARALLELISM$", re.IGNORECASE)


def secret_env_name(name: str) -> bool:
    return bool(SECRET_ENV.search(name) and not SAFE_ENV.search(name))


def scrub_env(env: dict[str, str]) -> dict[str, str]:
    """``env`` without secret-looking variables (see ``SECRET_ENV``), keeping the ``SAFE_ENV`` names."""
    return {key: value for key, value in env.items() if not secret_env_name(key)}

DEFAULT_POLICY = {
    "read": "allow", "glob": "allow", "grep": "allow", "edit": "allow", "write": "allow",
    "memory_read": "allow", "memory_write": "allow",
    "bash": "ask", "exec": "allow",
    # Each simple command is matched on its own (see shell_policy): "git status" and "git status ..."
    # are allowed, "git statusx" and "git status; other" are not.
    **{f"bash({prefix}{suffix})": "allow" for prefix in (
        "git status", "git diff", "git log", "git show", "git branch", "ls", "pwd", "cat", "head", "tail", "wc")
       for suffix in ("", " *")},
    # Test runners execute the repository's code (conftest.py, plugins, build scripts) with the user's
    # privileges: always an answer, before and after the session edits anything.
    **{f"bash({runner}{suffix})": "ask" for runner in shell_policy.TEST_RUNNERS for suffix in ("", " *")},
    **{f"bash({pattern})": "ask" for pattern in (
        "*git push*", "*rm -rf*", "*pip install*", "*npm install*", "*brew install*", "*curl*|*sh*", "*sudo *")},
}
ORDER = shell_policy.ORDER
FILE_TOOLS = {"read", "edit", "write", "grep", "glob"}

Approver = Callable[[ToolCall, str], bool]


class ToolError(Exception):
    """A tool failure the model should see and recover from."""


class ApprovalNeeded(Exception):
    """An ``ask`` call in a deferred run: the session is saved and the run ends until the user answers."""

    def __init__(self, call: ToolCall, subject: str, reason: str = ""):
        super().__init__(f"{call.name} {subject}")
        self.call, self.subject, self.reason = call, subject, reason


@dataclass
class Context:
    root: Path
    policy: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_POLICY))
    approve: Approver | None = None          # None: "ask" decisions are refused (unattended runs)
    bash_timeout: int = 120
    # Always-on runs: an "ask" call raises ApprovalNeeded instead of being refused. The answer comes back when the
    # session resumes: ``approved`` holds (call id, ``call_hash``) pairs, so an approval covers exactly the call
    # that was shown (the same id with other arguments asks again) and is used up by the call it covers;
    # ``denied`` holds call ids.
    defer: bool = False
    approved: set[tuple[str, str]] = field(default_factory=set)
    denied: set[str] = field(default_factory=set)
    # Call ids whose approval cannot be used (a row that was not bound to the call's arguments): the model is told
    # the approval expired and may ask again; it is never told the user declined.
    expired: set[str] = field(default_factory=set)
    # Called before an approved call or exec runs: the caller saves that fact (the pair
    # gone, a "started" placeholder as the call's result), so an error or a crash after the command ran cannot make
    # a retry run it again. If it raises, the call does not run.
    on_start: Callable[[ToolCall], None] | None = None
    memory: Any = None                        # core.memory.Memory for the memory tools
    edited: bool = False                      # the session changed files: test runners need an answer
    # Unattended sessions (``ah serve``): interpreters, script runners and test runners are denied, not asked
    # about, because nobody at a terminal can vouch for the code they would run on the host.
    deny_runners: bool = False
    shell: Callable[[str, int], tuple[str, bool]] | None = None

    def path(self, value: str) -> Path:
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root.resolve()):
            raise ToolError(f"{value}: outside the working directory {self.root}")
        return resolved

    def relative(self, path: Path) -> str:
        return str(path.relative_to(self.root.resolve()))


def subject(call: ToolCall) -> str:
    args = call.arguments
    return str(args.get("command") or args.get("path") or args.get("pattern") or "")


def call_hash(call: ToolCall) -> str:
    """sha256 of the tool name and the canonical JSON of its arguments: what an approval is bound to."""
    canonical = json.dumps({"tool": call.name, "arguments": call.arguments}, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def needs_terminal(call: ToolCall, root: Path | None) -> bool:
    """True when only a person at a terminal may approve ``call``: every shell command, and an ``edit`` or ``write``
    of a protected path (git hooks and config, the harness's and the agents' own config, CI workflows, ``.mcp.json``,
    a ``.git`` component) or of a secret-looking file. Whatever cannot be judged counts as protected."""
    if call.name in ("bash", "exec"):
        return True
    if call.name in ("edit", "write"):
        try:
            return shell_policy.file_decision(call.name, str(call.arguments.get("path") or ""), root)[0] != "allow"
        except (OSError, ValueError):
            return True
    return False


def decide(policy: dict[str, str], call: ToolCall, root: Path | None = None, *, edited: bool = False,
           deny_runners: bool = False) -> str:
    return decide_with_reason(policy, call, root, edited=edited, deny_runners=deny_runners)[0]


def decide_with_reason(policy: dict[str, str], call: ToolCall, root: Path | None = None, *,
                       edited: bool = False, deny_runners: bool = False, has_exec: bool = False) -> tuple[str, str]:
    """(allow / ask / deny, reason). bash commands are parsed and each simple command is judged on its own
    (core.shell_policy). For other tools, rules with a pattern beat the tool-wide rule and the strictest
    matching rule wins; file tools also ask about secret-looking files and protected paths (git hooks and
    config, the harness's own config) and deny credential stores. Unknown tools are asked about."""
    text = subject(call)
    if call.name == "bash":
        if shell_policy.unusual_characters(text):    # first: whatever else would apply, this one is never asked
            return "deny", shell_policy.HIDDEN_COMMAND_REASON
        if too_long := shell_policy.command_too_long(text):
            return "deny", too_long
        if deny_runners and (runner := shell_policy.runner_in_command(text)):
            hint = " Use exec for tests and builds in the sandbox." if has_exec else ""
            return "deny", (f"{runner} runs code on the host and nobody is at a terminal to vouch for it "
                            "(unattended sessions cannot run interpreters, script runners or tests on the host)" + hint)
        return shell_policy.bash_decision(policy, text, root, edited=edited)
    prefix = call.name + "("
    specific = [decision for rule, decision in policy.items()
                if rule.startswith(prefix) and rule.endswith(")") and fnmatch.fnmatchcase(text, rule[len(prefix):-1])]
    decision = shell_policy.strictest(specific) if specific else policy.get(call.name, "ask")
    reason = ""
    if call.name == "exec" and decision == "ask":
        if shell_policy.unusual_characters(text):
            return "deny", shell_policy.HIDDEN_COMMAND_REASON
        if too_long := shell_policy.command_too_long(text):
            return "deny", too_long
        reason = "This command runs in the sandbox."
    if call.name in FILE_TOOLS and decision == "allow":
        decision, reason = shell_policy.file_decision(call.name, str(call.arguments.get("path") or ""), root)
    return decision, reason


def _clip(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit // 2] + f"\n... [{len(text) - limit:,} characters cut] ...\n" + text[-limit // 2:]


def regular_file(path: Path, root: Path) -> bool:
    """Whether ``path``, found by walking ``root``, is a file to read: not a pipe, nor a link that leads out."""
    try:
        mode = path.lstat().st_mode
        return stat.S_ISREG(mode) or (stat.S_ISLNK(mode) and path.is_file() and path.resolve().is_relative_to(root))
    except (OSError, RuntimeError):
        return False


def _walk(root: Path):
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            path = Path(directory) / name
            if regular_file(path, root):
                yield path


# --- tools ---------------------------------------------------------------------

def tool_read(ctx: Context, path: str, offset: int = 1, limit: int = 2000) -> str:
    target = ctx.path(path)
    if not target.is_file():
        raise ToolError(f"{path}: not a file")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, int(offset))
    chunk = lines[start - 1:start - 1 + int(limit)]
    body = "\n".join(f"{start + i}\t{line[:2000]}" for i, line in enumerate(chunk))
    more = len(lines) - (start - 1 + len(chunk))
    return _clip(body + (f"\n[{more} more lines; read with offset={start + len(chunk)}]" if more > 0 else ""))


def tool_glob(ctx: Context, pattern: str) -> str:
    root = ctx.root.resolve()
    found = [p for p in _walk(root) if fnmatch.fnmatch(ctx.relative(p), pattern)
             or fnmatch.fnmatch(p.name, pattern)]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    names = [ctx.relative(p) for p in found[:200]]
    return "\n".join(names) + (f"\n[{len(found) - 200} more]" if len(found) > 200 else "") if names else "no matches"


def tool_grep(ctx: Context, pattern: str, path: str = ".", glob: str = "") -> str:
    target = ctx.path(path)
    if not target.is_dir() and not target.is_file():
        raise ToolError(f"{path}: not a file or directory")
    rg = shutil.which("rg")
    if rg:
        command = [rg, "--line-number", "--no-heading", "--color", "never", "--max-columns", "400", "-e", pattern]
        if glob:
            command += ["--glob", glob]
        if not target.is_file():          # a file named on purpose was already checked by the policy
            command += [arg for name in (".env", ".env.*", "*.env", *shell_policy.SECRET_NAMES)
                        for arg in ("--iglob", f"!{name}")]
            command += [arg for store in shell_policy.CREDENTIAL_STORES for arg in ("--iglob", f"!{store}/**")]
        completed = subprocess.run([*command, str(target)], cwd=ctx.root, capture_output=True, text=True, timeout=60)
        if completed.returncode > 1:
            raise ToolError(completed.stderr.strip()[:500])
        lines = [line.replace(str(ctx.root.resolve()) + os.sep, "") for line in completed.stdout.splitlines()]
    else:
        try:
            regex = re.compile(pattern)
        except re.error as error:
            raise ToolError(f"bad pattern: {error}") from error
        lines = []
        files = [target] if target.is_file() else _walk(target)
        for file in files:
            if glob and not fnmatch.fnmatch(file.name, glob):
                continue
            if file != target and (shell_policy.secret_name(file) or shell_policy.credential_store(file.resolve())):
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            lines += [f"{ctx.relative(file)}:{n}:{line[:400]}" for n, line in enumerate(text.splitlines(), 1)
                      if regex.search(line)]
    if not lines:
        return "no matches"
    return "\n".join(lines[:300]) + (f"\n[{len(lines) - 300} more matches]" if len(lines) > 300 else "")


def _write_target(ctx: Context, path: str) -> Path:
    target = ctx.path(path)
    try:
        gitops.guard_worktree(target)
    except gitops.GitError as exc:
        raise ToolError(str(exc)) from exc
    if target.is_file() and target.stat().st_nlink > 1:  # the policy judged this name, not the others
        raise ToolError(f"{path}: this file has other names (hard links); remove it first or write another file")
    return target


def tool_edit(ctx: Context, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    target = _write_target(ctx, path)
    if not target.is_file():
        raise ToolError(f"{path}: not a file")
    text = target.read_text(encoding="utf-8")
    count = text.count(old_string)
    if not old_string or count == 0:
        raise ToolError("old_string not found; read the file and copy the exact text")
    if count > 1 and not replace_all:
        raise ToolError(f"old_string occurs {count} times; add context or set replace_all")
    target.write_text(text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1),
                      encoding="utf-8")
    return f"edited {ctx.relative(target)} ({count if replace_all else 1} replacement)"


def tool_write(ctx: Context, path: str, content: str) -> str:
    target = _write_target(ctx, path)
    if target.exists() and not target.is_file():
        raise ToolError(f"{path}: not a regular file")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {ctx.relative(target)} ({len(content.splitlines())} lines)"


# What every ``git`` the chat tool starts gets through the environment: ``gitsafe.GIT_SAFE_CONFIG`` (git never looks
# inside a submodule, no hook or fsmonitor program runs; the list the harness's own git and ``gh`` use too). The
# policy asks about the options that could undo it (``shell_policy.GIT_RISKY``).
GIT_SAFE_CONFIG = gitsafe.GIT_SAFE_CONFIG


def git_safe_env(env: dict[str, str]) -> dict[str, str]:
    """``env`` plus ``GIT_CONFIG_COUNT`` / ``GIT_CONFIG_KEY_n`` / ``GIT_CONFIG_VALUE_n`` for ``GIT_SAFE_CONFIG``; any
    such variables already in it are replaced."""
    return gitsafe.git_config_env(env)


def bash_environment(root: Path) -> dict[str, str]:
    """The environment of a chat session's shell in ``root``: the one the harness gives ``gh``
    (``gitops.git_environment``: in a harness worktree the pinned git directory, literal pathspecs and
    ``GIT_SAFE_CONFIG``), without secrets. The scrub comes first: ``GIT_CONFIG_KEY_n`` looks like a credential to it,
    and the config is added afterwards.

    A tampered worktree (``.git`` replaced, a populated gitlink, no pin) raises ``ToolError``: the shell does not
    run unpinned, because the ``git status`` / ``git diff`` a model starts unasked would follow a planted ``.git``."""
    try:
        return git_safe_env(scrub_env(gitops.git_environment(root)))
    except gitops.GitError as error:
        raise ToolError(f"not running a command in this worktree: {error}") from None


def kill_and_reap(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe is not None:
            with suppress(OSError):
                pipe.close()
    with suppress(OSError):
        process.wait()


@contextmanager
def _defer_sigterm() -> Iterator[None]:
    """Let the caller take ownership of a newly spawned child before a handler can raise."""
    previous = signal.getsignal(signal.SIGTERM)
    if not callable(previous) or threading.current_thread() is not threading.main_thread():
        yield
        return
    pending = False

    def defer(_signum: int, _frame: Any) -> None:
        nonlocal pending
        pending = True

    signal.signal(signal.SIGTERM, defer)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
        if pending:
            previous(signal.SIGTERM, None)


@contextmanager
def worker_process(command: list[str] | str, **kwargs: Any) -> Iterator[subprocess.Popen]:
    """Own a model worker's process group through exceptions, including cancellation during spawn."""
    process = None
    try:
        with _defer_sigterm():
            process = subprocess.Popen(command, start_new_session=True, **kwargs)
        yield process
    except BaseException:
        if process is not None and process.returncode is None:
            kill_and_reap(process)
        raise


COMMAND_LIMIT = 20_000
DEFAULT_TIMEOUT = 120
EXEC_SPEC = ToolSpec(
    "exec",
    "Run one shell command in the worktree in a sandbox. Use it for tests and builds. "
    "There is no network. Writes are allowed only in the worktree and a new temporary directory "
    "for each call. Git is read-only. Background processes end with the command.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string", "minLength": 1, "maxLength": COMMAND_LIMIT},
            "timeout": {"type": "integer", "minimum": 1, "default": DEFAULT_TIMEOUT},
        },
        "required": ["command"],
        "additionalProperties": False,
    },
)


def exec_error(arguments: Any) -> str:
    if not isinstance(arguments, dict):
        return "arguments must be an object"
    command = arguments.get("command")
    if not isinstance(command, str) or not 1 <= len(command) <= COMMAND_LIMIT:
        return f"command must be a string of 1 to {COMMAND_LIMIT} characters"
    if arguments.keys() - {"command", "timeout"}:
        return "only command and timeout are accepted"
    timeout = arguments.get("timeout", DEFAULT_TIMEOUT)
    if type(timeout) is not int or timeout < 1:
        return "timeout must be a positive integer in seconds"
    return ""


def tool_exec(ctx: Context, command: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    if ctx.shell is None:
        raise ToolError("sandbox unavailable")
    output, failed = ctx.shell(command, timeout)
    if failed:
        raise ToolError(output)
    return output


def tool_bash(ctx: Context, command: str, timeout: int | None = None) -> str:
    seconds = min(int(timeout or ctx.bash_timeout), 600)
    env = bash_environment(ctx.root)
    with worker_process(command, shell=True, cwd=ctx.root, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True) as process:
        try:
            output, _ = process.communicate(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
            return _clip(output or "") + f"\n[timed out after {seconds}s]"
    return _clip(output or "") + (f"\n[exit code {process.returncode}]" if process.returncode else "")


_PATH = {"type": "string", "description": "path relative to the working directory"}
def _memory(ctx: Context):
    if ctx.memory is None:
        raise ToolError("no project memory in this session")
    return ctx.memory


def tool_memory_read(ctx: Context, name: str) -> str:
    try:
        return _memory(ctx).read(name)
    except ValueError as error:
        raise ToolError(str(error)) from None


def tool_memory_write(ctx: Context, name: str, description: str, text: str) -> str:
    try:
        _memory(ctx).write(name, description, text)
    except ValueError as error:
        raise ToolError(str(error)) from None
    return f"saved note {name!r}"


BUILTINS: dict[str, tuple[ToolSpec, Callable[..., str]]] = {
    "read": (ToolSpec("read", "Read a text file with line numbers.", {
        "type": "object", "properties": {"path": _PATH, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
        "required": ["path"]}), tool_read),
    "glob": (ToolSpec("glob", "Find files by glob pattern (e.g. src/**/*.py), newest first.", {
        "type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}), tool_glob),
    "grep": (ToolSpec("grep", "Search file contents with a regular expression; returns path:line:text.", {
        "type": "object", "properties": {"pattern": {"type": "string"}, "path": _PATH,
                                         "glob": {"type": "string", "description": "file name filter"}},
        "required": ["pattern"]}), tool_grep),
    "edit": (ToolSpec("edit", "Replace an exact, unique string in a file (read it first).", {
        "type": "object", "properties": {"path": _PATH, "old_string": {"type": "string"},
                                         "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}},
        "required": ["path", "old_string", "new_string"]}), tool_edit),
    "write": (ToolSpec("write", "Create or overwrite a file.", {
        "type": "object", "properties": {"path": _PATH, "content": {"type": "string"}},
        "required": ["path", "content"]}), tool_write),
    "exec": (EXEC_SPEC, tool_exec),
    "bash": (ToolSpec("bash", "Run a shell command in the working directory (no secrets in its environment).", {
        "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
        "required": ["command"]}), tool_bash),
}
BUILTINS["memory_read"] = (ToolSpec("memory_read", "Read a project memory note listed in the memory index.", {
    "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}), tool_memory_read)
BUILTINS["memory_write"] = (ToolSpec(
    "memory_write", "Save one durable fact for later sessions (a decision, user preference or gotcha; not code or "
    "history, which can be looked up). Same name replaces the note.", {
        "type": "object", "properties": {"name": {"type": "string", "description": "lowercase-dashed id"},
                                         "description": {"type": "string", "description": "one line for the index"},
                                         "text": {"type": "string"}},
        "required": ["name", "description", "text"]}), tool_memory_write)
TOOL_SETS = {"read": ["read", "glob", "grep"]}
TOOL_SETS["edit"] = [*TOOL_SETS["read"], "edit", "write", "bash"]
TOOL_SETS["code"] = [*TOOL_SETS["edit"], "exec"]
TOOL_SETS["assistant"] = [*TOOL_SETS["code"], "memory_read", "memory_write"]


def run_tool(ctx: Context, call: ToolCall, available: dict[str, tuple[ToolSpec, Callable[..., str]]]
             ) -> tuple[str, bool]:
    """(output, is_error) after the permission check."""
    if call.name not in available or (call.name == "exec" and ctx.shell is None):
        return f"unknown tool {call.name!r}", True
    if call.name == "exec" and (error := exec_error(call.arguments)):
        return error, True
    decision, reason = decide_with_reason(ctx.policy, call, ctx.root, edited=ctx.edited,
                                          deny_runners=ctx.deny_runners,
                                          has_exec="exec" in available and ctx.shell is not None)
    because = f" ({reason})" if reason else ""
    if decision == "deny":
        return f"denied by policy: {call.name} {subject(call)}{because}", True
    if call.id in ctx.denied:
        return f"the user declined: {call.name} {subject(call)} (choose another way or ask why)", True
    if call.id in ctx.expired:
        return (f"the approval for {call.name} {subject(call)} expired before it could be used (it was not bound to "
                "this call); it was not run: ask again"), True
    used_approval = False
    if decision == "ask":
        key = (call.id, call_hash(call))
        if key in ctx.approved:
            ctx.approved.discard(key)          # one approval, one call
            used_approval = True
        elif ctx.defer:
            raise ApprovalNeeded(call, subject(call), reason)
        elif not (ctx.approve and ctx.approve(call, subject(call) + because)):
            return f"not approved: {call.name} {subject(call)} (ask the user or choose another way)", True
    _spec, handler = available[call.name]
    if call.name in ("edit", "write", "exec") or (call.name == "bash" and decision != "allow"):
        ctx.edited = True
    if (used_approval or call.name == "exec") and ctx.on_start is not None:
        ctx.on_start(call)            # saved before the command runs: the approval is gone, the call has started
    try:
        return handler(ctx, **call.arguments), False
    except ToolError as error:
        return str(error), True
    except TypeError as error:
        return f"bad arguments for {call.name}: {error}", True
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        return f"{call.name} failed: {error}", True


def tool_set(names: list[str] | str) -> dict[str, tuple[ToolSpec, Callable[..., str]]]:
    chosen = TOOL_SETS[names] if isinstance(names, str) else names
    unknown = [name for name in chosen if name not in BUILTINS]
    if unknown:
        raise ValueError(f"unknown tools: {', '.join(unknown)}")
    return {name: BUILTINS[name] for name in chosen}


def describe(tools: dict[str, Any]) -> list[ToolSpec]:
    return [spec for spec, _handler in tools.values()]
