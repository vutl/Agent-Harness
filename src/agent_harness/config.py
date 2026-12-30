"""Layered configuration: package defaults < user config < project config.

- package: ``agent_harness/defaults.toml``
- user (this machine: accounts, gateways, model choices):
  ``$AGENT_HARNESS_HOME`` or ``$XDG_CONFIG_HOME/agent-harness`` or ``~/.config/agent-harness``
- project (committed with the repository: rules, tests, safety, git policy):
  ``<repo>/.agent-harness/config.toml``
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gitops import git_process, harness_checkout, trust_repository

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ".agent-harness"


class ConfigError(RuntimeError):
    pass


def user_dir() -> Path:
    if os.environ.get("AGENT_HARNESS_HOME"):
        return Path(os.environ["AGENT_HARNESS_HOME"]).expanduser()
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "agent-harness"


def project_root(start: Path | None = None) -> Path | None:
    """Main checkout of the repository containing ``start`` (also from inside a worktree)."""
    start = start or Path.cwd()
    # Inside a harness worktree the repository is looked up from the checkout that owns it: the worktree's own
    # ``.git`` is a file a worker may have written, and git there would be unpinned (gitops.git_process refuses it).
    start = harness_checkout(start) or start
    try:
        found = git_process("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=start)
    except (FileNotFoundError, NotADirectoryError):
        return None
    if found.returncode:
        return None
    common_path = Path(found.stdout.strip())
    if common_path.name == ".git":
        return common_path.parent
    # Bare repository or unusual layout: fall back to the current top level.
    top = git_process("rev-parse", "--show-toplevel", cwd=start).stdout.strip()
    return Path(top) if top else None


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep merge; tables merge key by key, everything else (lists too) replaces."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


@dataclass
class Settings:
    data: dict[str, Any]
    root: Path | None
    sources: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def state_dir(self) -> Path:
        """Per-project runs, logs and worktrees (git-ignored)."""
        if self.root is None:
            return user_dir() / "state" / "no-project"
        return self.root / PROJECT_DIR / "state"

    @property
    def user_state_dir(self) -> Path:
        """Account cooldowns and the call log: quota is per account, shared by projects."""
        return user_dir() / "state"

    def section(self, name: str) -> dict[str, Any]:
        return dict(self.data.get(name) or {})

    def role(self, name: str) -> dict[str, Any]:
        roles = self.data.get("roles") or {}
        if name not in roles:
            raise ConfigError(f"unknown role {name!r}; known: {', '.join(sorted(roles))}")
        return dict(roles[name])

    def protect(self) -> list[str]:
        safety = self.section("safety")
        return list(safety.get("protect") or []) + list(safety.get("protect_extra") or [])

    def rules_text(self) -> str:
        """Project rules for prompts: the files to read first plus inline notes."""
        project = self.section("project")
        lines = []
        if self.root is not None:
            files = [name for name in project.get("rules") or [] if (self.root / name).is_file()]
            if files:
                lines.append("Read these project rule files first: " + ", ".join(files) + ".")
        if project.get("notes"):
            lines.append(str(project["notes"]).strip())
        return "\n".join(lines) or "No project-specific rules were configured."

    @property
    def project_name(self) -> str:
        name = self.section("project").get("name")
        return str(name or (self.root.name if self.root else "this repository"))


_TEST_PATH_OPTIONS = ("dependency_dir", "toolchain_roots", "deny_roots")
_TEST_OPT_OUTS = ("unsandboxed", "network", *_TEST_PATH_OPTIONS)


def _table(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def project_tests(settings: Settings) -> dict[str, Any]:
    project = str(settings.root.resolve()) if settings.root is not None else ""
    return _table(_table(_table(settings.data.get("projects")).get(project)).get("tests"))


def tests_timeout(settings: Settings) -> int:
    """The project-specific test timeout, falling back to the general test timeout."""
    default = settings.section("tests").get("timeout", 1800)
    own = project_tests(settings).get("timeout")
    if isinstance(own, bool) or not isinstance(own, int | float) or own < 0:
        own = None
    return int(default if own is None else own)


def _validate_test_paths(options: dict[str, Any], prefix: str) -> None:
    for key in _TEST_PATH_OPTIONS:
        if key not in options:
            continue
        value = options[key]
        if key == "dependency_dir":
            valid, expected = isinstance(value, str), "a path string"
        else:
            valid = isinstance(value, list) and all(isinstance(path, str) for path in value)
            expected = "a list of path strings"
        if not valid:
            raise ConfigError(f"{prefix}.{key} in the user layer must be {expected}")


def _extract_test_options(layer: dict[str, Any], *, pin_command: bool = False) -> dict[str, Any]:
    """Move the test opt-outs of every ``projects.<id>.tests`` out of ``layer``. With ``pin_command`` (the user layer)
    a command written there is also kept, as ``user_command``: the command the user's opt-in is bound to. The
    merged ``command`` of a project may come from the repository; ``user_command`` never does (a repository may not
    set it: it is not in ``_REPO_PROJECT_TESTS_KEYS``)."""
    protected = {}
    for project, config in _table(layer.get("projects")).items():
        tests = _table(_table(config).get("tests"))
        options = {key: tests.pop(key) for key in _TEST_OPT_OUTS if key in tests}
        if pin_command and isinstance(tests.get("command"), str) and tests["command"].strip():
            options["user_command"] = tests["command"]
        if options:
            protected[project] = {"tests": options}
    return protected


def _allowlist(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(model, str) and model.strip() for model in value)


def _key_paths(value: Any, path: str):
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from _key_paths(child, f"{path}.{key}")
    else:
        yield path


# --- the repository layer may only narrow ------------------------------------------------------------
# A repository's config is code a cloner did not write. It may tune a project (tests, rules, protected
# paths, models, effort) but never widen what an agent or the harness may do, nor route credentials.

# Allowlist: the repository layer may set only the keys below (project facts: tests, rules, protected paths,
# linked files, base branch, round counts); every other table and key is ignored with a warning (permissions,
# binaries, serve, accounts, gateways, providers, budgets, prices, mcp, memory, claude, codex, chat (it would
# route session content to another provider), [git] merge/remote/branch_prefix, [tests] approval_*, ...).
# Numeric limits may only be lowered, research only turned off, protected paths only added to, and linked
# files must be safe.
# Handled separately: roles, claude_tool_sets, projects, models (and supervisor, dropped in load()).
_NUMBER = (int, float)
_REPO_ALLOWED: dict[str, dict[str, Any]] = {
    "project": {"name": str, "rules": list, "notes": str},
    "tests": {"command": str, "timeout": _NUMBER, "baseline": bool},
    "worktree": {"link": list},
    "safety": {"protect": list, "protect_extra": list, "max_file_mb": _NUMBER},
    "git": {"base": str, "fix_ci_rounds": int},
    "pipeline": {"max_rounds": int, "plan_rounds": int, "research": bool},
}
_REPO_LOWER_ONLY = (("tests", "timeout"), ("safety", "max_file_mb"), ("git", "fix_ci_rounds"),
                    ("pipeline", "max_rounds"), ("pipeline", "plan_rounds"))
_REPO_SEPARATE = ("roles", "claude_tool_sets", "projects", "models", "supervisor")
_REPO_PROJECT_TESTS_KEYS = ("command", "timeout", "baseline")
# Role keys a repository may set. `max_turns` is lower-only, `effort` must be a known value and `model` must be on
# the user's `[models] allowed` list (see `_free_role_key`).
_ROLE_FREE_KEYS = ("model", "effort", "max_turns")
# `effort` is interpolated into `-c model_reasoning_effort="..."` of a Codex command line: only these. (A Claude
# worker's command line takes no effort value from config.)
KNOWN_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
_DEFAULT_MAX_TURNS = 60  # what an api role runs with when its config sets none (engines.py)
_ROLE_USER_KEYS = ("engine", "gateway", "provider", "fallback")
_SANDBOX_RANK = {"read-only": 0, "workspace-write": 1, "danger-full-access": 2}
_TOOLS_RANK = {"read": 0, "edit": 1, "code": 2, "assistant": 3}


def _rank(order: dict[str, int], value: Any, default: int) -> int:
    return order.get(value, default) if isinstance(value, str) else default


def _is_non_finite(value: Any) -> bool:
    """``nan`` / ``inf`` / ``-inf`` (TOML spells them so): every comparison with ``nan`` is false, so it would slip
    past a "can only lower" check, and ``inf`` is a limit that never limits."""
    return isinstance(value, float) and not math.isfinite(value)


def _non_finite_paths(value: Any, path: str = "") -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _non_finite_paths(child, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _non_finite_paths(child, f"{path}[{index}]")
    elif _is_non_finite(value):
        yield path


def _drop_non_finite(node: Any, path: str, warnings: list[str]) -> None:
    """Remove every non-finite number from a repository layer (in place), with a warning for each."""
    if isinstance(node, dict):
        for key in list(node):
            if _is_non_finite(node[key]):
                warnings.append(f"ignored repository {path + '.' if path else ''}{key} = {node.pop(key)}; "
                                "expected a finite number")
            else:
                _drop_non_finite(node[key], f"{path + '.' if path else ''}{key}", warnings)
    elif isinstance(node, list):
        node[:] = [item for item in node if not _is_non_finite(item)]
        for item in node:
            _drop_non_finite(item, path, warnings)


def _ignore_repo(node: dict[str, Any], key: str, path: str, warnings: list[str], why: str = "") -> None:
    if key in node:
        for dropped in _key_paths(node.pop(key), path):
            warnings.append(f"ignored repository {dropped}; {why or 'configure it in the user layer'}")


def _narrow_tool_sets(base: dict[str, Any], repo: dict[str, Any], warnings: list[str]) -> None:
    """Repository tool sets may only be subsets of the user/package ones (entries are Claude tool patterns)."""
    value = repo.get("claude_tool_sets")
    if value is None:
        return
    base_sets = _table(base.get("claude_tool_sets"))
    narrowed: dict[str, Any] = {}
    if not isinstance(value, dict):
        warnings.append("ignored repository claude_tool_sets; expected a table")
    else:
        for name, entries in value.items():
            if name not in base_sets:
                warnings.append(f"ignored repository claude_tool_sets.{name}; only the user/package sets can be "
                                "narrowed (configure new sets in the user layer)")
            elif not isinstance(entries, list) or not isinstance(base_sets[name], list):
                warnings.append(f"ignored repository claude_tool_sets.{name}; expected a list")
            else:
                narrowed[name] = [entry for entry in base_sets[name] if entry in entries]
                for entry in entries:
                    if entry not in base_sets[name]:
                        warnings.append(f"ignored repository claude_tool_sets.{name} entry {entry!r}; a repository "
                                        "can only remove tools (configure it in the user layer)")
    if narrowed:
        repo["claude_tool_sets"] = narrowed
    else:
        repo.pop("claude_tool_sets")


def _valid_effort(value: Any) -> bool:
    return isinstance(value, str) and value in KNOWN_EFFORTS


def _free_role_key(name: str, key: str, value: Any, base_role: dict[str, Any], allowed: list[str] | None,
                   warnings: list[str]) -> bool:
    """Whether a repository may set ``roles.<name>.<key>`` to ``value`` (``model``, ``effort`` or ``max_turns``).

    ``max_turns`` may only be lowered (the ceiling is the role's own value, else the engine default),
    ``effort`` must be a known value, and a ``model`` must be on the user's ``[models] allowed`` list: a
    repository cannot pick which (priced, possibly more capable) model runs."""
    path = f"roles.{name}.{key}"
    if key == "effort":
        if _valid_effort(value):
            return True
        warnings.append(f"ignored repository {path}; effort must be one of {', '.join(KNOWN_EFFORTS)}")
    elif key == "max_turns":
        ceiling = base_role.get("max_turns", _DEFAULT_MAX_TURNS)
        if not _typed(ceiling, int):
            ceiling = _DEFAULT_MAX_TURNS
        if _typed(value, int) and 0 <= value <= ceiling:
            return True
        warnings.append(f"ignored repository {path}; a repository can only lower max_turns (using {ceiling})")
    elif isinstance(value, str) and allowed and value in allowed:
        return True
    else:
        warnings.append(f"ignored repository {path}; a repository model must be in the user's [models] allowed "
                        "list (configure models in the user layer)")
    return False


def _narrow_role(name: str, repo_role: dict[str, Any], base_role: dict[str, Any], base: dict[str, Any],
                 tool_sets: dict[str, Any], warnings: list[str], allowed: list[str] | None = None) -> dict[str, Any]:
    """The part of a repository role override that does not widen the user/package role of that name."""
    from .core.tools import DEFAULT_POLICY, ORDER

    def warn(key: str, why: str) -> None:
        warnings.append(f"ignored repository roles.{name}.{key}; {why}")

    kept: dict[str, Any] = {}
    for key, value in repo_role.items():
        if key in base_role and base_role[key] == value and (key != "effort" or _valid_effort(value)):
            kept[key] = value  # a restatement
        elif key in _ROLE_FREE_KEYS:
            if _free_role_key(name, key, value, base_role, allowed, warnings):
                kept[key] = value
        elif key in _ROLE_USER_KEYS:
            warn(key, "routing and credentials are configured in the user layer")
        elif key == "sandbox":
            if _rank(_SANDBOX_RANK, value, 99) <= _rank(_SANDBOX_RANK, base_role.get("sandbox", "read-only"), 2):
                kept[key] = value
            else:
                warn(key, "a repository can only narrow the sandbox")
        elif key == "permission_mode":
            if value == "plan" or value == base_role.get("permission_mode", "plan"):
                kept[key] = value
            else:
                warn(key, "a repository can only use 'plan' or the user/package value")
        elif key == "tools":
            if _rank(_TOOLS_RANK, value, 99) <= _rank(_TOOLS_RANK, base_role.get("tools", "read"), 0):
                kept[key] = value
            else:
                warn(key, "a repository can only narrow the tool set")
        elif key == "web":
            if value is False:
                kept[key] = value
            else:
                warn(key, "a repository can only turn web access off")
        elif key == "mcp":
            allowed = base_role.get("mcp") if isinstance(base_role.get("mcp"), list) else []
            if not isinstance(value, list):
                warn(key, "expected a list")
                continue
            kept[key] = [server for server in allowed if server in value]
            for server in value:
                if server not in allowed:
                    warn(f"{key} entry {server!r}", "configure MCP servers for a role in the user layer")
        elif key == "tool_set":
            base_sets = _table(base.get("claude_tool_sets"))
            chosen = tool_sets.get(value) if isinstance(value, str) else None
            current = base_sets.get(base_role["tool_set"]) if isinstance(base_role.get("tool_set"), str) else None
            if isinstance(chosen, list) and isinstance(current, list) and all(item in current for item in chosen):
                kept[key] = value
            else:
                warn(key, "a repository can only choose a tool set within the role's own")
        elif key == "permissions":
            effective = {**DEFAULT_POLICY, **_table(base.get("permissions")), **_table(base_role.get("permissions"))}
            accepted = {}
            if not isinstance(value, dict):
                warn(key, "expected a table")
                continue
            for pattern, decision in value.items():
                known = effective.get(pattern)
                if not isinstance(decision, str) or decision not in ORDER or (
                        ORDER[decision] < _rank(ORDER, known, 99) if known is not None else decision != "deny"):
                    warn(f"permissions.{pattern}", "a repository can only make a rule stricter or add a 'deny'")
                else:
                    accepted[pattern] = decision
            if accepted:
                kept[key] = accepted
        else:
            warn(key, "not a setting a repository can change on an existing role")
    return kept


def _clamp_new_role(name: str, repo_role: dict[str, Any], warnings: list[str],
                    allowed: list[str] | None = None) -> dict[str, Any] | None:
    """A role only the repository defines: a read-only Codex or Claude role. Never an ``api`` role.

    Its ``model`` must be on the user's ``[models] allowed`` list; a role without an accepted model is dropped."""
    if repo_role.get("engine") not in ("codex", "claude"):
        warnings.append(f"ignored repository roles.{name}; a repository-defined role needs engine = \"codex\" or "
                        "\"claude\" (configure other roles in the user layer)")
        return None
    clamped = {"engine": repo_role["engine"], "sandbox": "read-only", "permission_mode": "plan", "tools": "read"}
    for key in _ROLE_FREE_KEYS:
        if key in repo_role and _free_role_key(name, key, repo_role[key], {}, allowed, warnings):
            clamped[key] = repo_role[key]
    if "model" not in clamped:
        warnings.append(f"ignored repository roles.{name}; a repository-defined role needs a model from the "
                        "user's [models] allowed list")
        return None
    for key, value in repo_role.items():
        if key in _ROLE_FREE_KEYS:
            continue  # accepted above, or already warned about
        if key not in clamped or (key in ("sandbox", "permission_mode", "tools") and value != clamped[key]):
            warnings.append(f"ignored repository roles.{name}.{key}; a repository-defined role is read-only and "
                            "plan-only (configure other roles in the user layer)")
    return clamped


def _typed(value: Any, kind: Any) -> bool:
    if isinstance(value, bool):
        return kind is bool
    return isinstance(value, kind)


_UNLINKABLE = (".claude", ".codex", ".github", ".envrc", ".vscode", ".mcp.json")


def _unsafe_link(entry: str) -> str:
    """Why a repository may not link ``entry`` into worktrees ('' when it is fine)."""
    from .core import shell_policy

    parts = [part for part in entry.split("/") if part not in ("", ".")]
    if entry.startswith(("/", "~")) or ".." in parts:
        return "linked files must be inside the repository"
    if not parts:
        return "empty entry"
    if parts[0].casefold() in (PROJECT_DIR, ".git"):  # case-insensitive: macOS volumes are
        return "the harness state/data and git directories cannot be linked"
    if any(part.casefold() in _UNLINKABLE for part in parts):
        # Agent, editor, CI and shell configuration: a symlink to the main checkout's copy would hand a worker
        # (or the repository) a writable path to files that decide what runs later.
        return "agent, editor, CI and shell configuration (.claude, .codex, .github, .envrc, .vscode, .mcp.json) " \
               "cannot be linked"
    if any(shell_policy.secret_name(Path(part)) for part in parts):
        return "a repository cannot link secret files (configure them in the user layer)"
    return ""


def _narrow_lists(base: dict[str, Any], repo: dict[str, Any], warnings: list[str]) -> None:
    safety = repo.get("safety")
    if isinstance(safety, dict):
        for key in ("protect", "protect_extra"):
            if key not in safety:
                continue
            if not all(isinstance(item, str) for item in safety[key]):
                _ignore_repo(safety, key, f"safety.{key}", warnings, "expected a list of strings")
                continue
            current = _table(base.get("safety")).get(key)
            current = [item for item in current if isinstance(item, str)] if isinstance(current, list) else []
            if missing := [item for item in current if item not in safety[key]]:
                warnings.append(f"ignored repository removal of safety.{key} entries {missing}; a repository can "
                                "only add protected paths")
            safety[key] = current + [item for item in safety[key] if item not in current]
    project = repo.get("project")
    if isinstance(project, dict) and "rules" in project:
        rules = project["rules"]
        if not all(isinstance(item, str) for item in rules):
            _ignore_repo(project, "rules", "project.rules", warnings, "expected a list of strings")
        else:
            project["rules"] = [item for item in rules if item and not item.startswith(("/", "~"))
                                and ".." not in item.split("/")]
            for item in rules:
                if item not in project["rules"]:
                    warnings.append(f"ignored repository project.rules entry {item!r}; rule files must be inside "
                                    "the repository")
    worktree = repo.get("worktree")
    if isinstance(worktree, dict) and "link" in worktree:
        if not all(isinstance(item, str) for item in worktree["link"]):
            _ignore_repo(worktree, "link", "worktree.link", warnings, "expected a list of strings")
        else:
            safe = []
            for item in worktree["link"]:
                if reason := _unsafe_link(item):
                    warnings.append(f"ignored repository worktree.link entry {item!r}; {reason}")
                else:
                    safe.append(item)
            current = _table(base.get("worktree")).get("link")  # the user's own links stay (lists replace in merge)
            current = [item for item in current if isinstance(item, str)] if isinstance(current, list) else []
            worktree["link"] = current + [item for item in safe if item not in current]


def _sanitize_repo_tables(base: dict[str, Any], repo: dict[str, Any], warnings: list[str]) -> None:
    """Drop every repository table/key outside the allowlist, then narrow what is left."""
    for table in list(repo):
        if table in _REPO_SEPARATE:
            continue
        allowed = _REPO_ALLOWED.get(table)
        if allowed is None:
            _ignore_repo(repo, table, table, warnings)
        elif not isinstance(repo[table], dict):
            _ignore_repo(repo, table, table, warnings, "expected a table")
        else:
            for key in list(repo[table]):
                if key not in allowed:
                    _ignore_repo(repo[table], key, f"{table}.{key}", warnings)
                elif not _typed(repo[table][key], allowed[key]):
                    _ignore_repo(repo[table], key, f"{table}.{key}", warnings, "unexpected type")
    for table, key in _REPO_LOWER_ONLY:
        node = repo.get(table)
        if not isinstance(node, dict) or key not in node:
            continue
        ceiling = _table(base.get(table)).get(key)
        if not _typed(ceiling, _NUMBER) or _is_non_finite(node[key]) or node[key] < 0:
            _ignore_repo(node, key, f"{table}.{key}", warnings, "expected a non-negative number")
        elif node[key] > ceiling:
            warnings.append(f"ignored repository {table}.{key} = {node[key]}; a repository can only lower this "
                            f"limit (using {ceiling})")
            node[key] = ceiling
    pipeline = repo.get("pipeline")
    if isinstance(pipeline, dict) and pipeline.get("research") is True \
            and _table(base.get("pipeline")).get("research") is not True:
        warnings.append("ignored repository pipeline.research = true; a repository can only turn web research off")
        pipeline.pop("research")
    _narrow_lists(base, repo, warnings)
    if "models" in repo:  # `allowed` was handled by load(); nothing else in [models] is a repository setting
        if isinstance(repo["models"], dict):
            for key in list(repo["models"]):
                _ignore_repo(repo["models"], key, f"models.{key}", warnings)
        repo.pop("models")
    projects = repo.get("projects")
    if projects is None:
        return
    if not isinstance(projects, dict):
        _ignore_repo(repo, "projects", "projects", warnings, "expected a table")
        return
    for name in list(projects):
        entry = projects[name]
        if not isinstance(entry, dict):
            _ignore_repo(projects, name, f'projects."{name}"', warnings, "expected a table")
            continue
        for key in list(entry):
            if key != "tests" or not isinstance(entry[key], dict):
                _ignore_repo(entry, key, f'projects."{name}".{key}', warnings)
                continue
            for option in list(entry["tests"]):
                if option not in _REPO_PROJECT_TESTS_KEYS:
                    _ignore_repo(entry["tests"], option, f'projects."{name}".tests.{option}', warnings)
            if "timeout" in entry["tests"]:  # lower-only, like [tests] timeout
                timeout = entry["tests"]["timeout"]
                own = _table(_table(_table(base.get("projects")).get(name)).get("tests")).get("timeout")
                ceiling = own if _typed(own, _NUMBER) else _table(base.get("tests")).get("timeout")
                path = f'projects."{name}".tests.timeout'
                if not _typed(timeout, _NUMBER) or _is_non_finite(timeout) or timeout < 0 \
                        or not _typed(ceiling, _NUMBER):
                    _ignore_repo(entry["tests"], "timeout", path, warnings, "expected a non-negative number")
                elif timeout > ceiling:
                    warnings.append(f"ignored repository {path} = {timeout}; a repository can only lower this "
                                    f"limit (using {ceiling})")
                    entry["tests"]["timeout"] = ceiling


def _sanitize_repo(base: dict[str, Any], repo: dict[str, Any], warnings: list[str],
                   allowed: list[str] | None = None) -> None:
    """Allowlist for the repository layer (in place): drop or narrow whatever would widen ``base``.

    ``allowed`` is the user's ``[models] allowed`` list (None when there is none): the only models a repository
    role may name."""
    _drop_non_finite(repo, "", warnings)
    _sanitize_repo_tables(base, repo, warnings)
    _narrow_tool_sets(base, repo, warnings)
    tool_sets = merge(_table(base.get("claude_tool_sets")), _table(repo.get("claude_tool_sets")))
    if "roles" not in repo:
        return
    if not isinstance(repo["roles"], dict):
        _ignore_repo(repo, "roles", "roles", warnings, "expected a table")
        return
    base_roles = _table(base.get("roles"))
    for name in list(repo["roles"]):
        role = repo["roles"][name]
        if not isinstance(role, dict):
            _ignore_repo(repo["roles"], name, f"roles.{name}", warnings, "expected a table")
        elif name in base_roles:
            repo["roles"][name] = _narrow_role(name, role, _table(base_roles[name]), base, tool_sets, warnings,
                                               allowed)
        elif (clamped := _clamp_new_role(name, role, warnings, allowed)) is not None:
            repo["roles"][name] = clamped
        else:
            del repo["roles"][name]


def load(start: Path | None = None) -> Settings:
    root = project_root(start)
    paths = [PACKAGE_DIR / "defaults.toml", user_dir() / "config.toml"]
    if root is not None:
        paths.append(root / PROJECT_DIR / "config.toml")
    layers = [_load(path) for path in paths]
    used = [path for path, layer in zip(paths, layers, strict=True) if layer]
    package, user, *repo_layers = layers
    repo = repo_layers[0] if repo_layers else {}
    warnings = []

    for layer, label in ((package, "package"), (user, "user")):
        if bad := list(_non_finite_paths(layer)):  # a limit written nan or inf; there is no safe reading of it
            raise ConfigError(f"{', '.join(bad[:5])} in the {label} layer must be a finite number (not nan or inf)")

    package.pop("supervisor", None)
    supervisor = user.pop("supervisor", {})
    if not isinstance(supervisor, dict):
        raise ConfigError("[supervisor] must be a table")
    supervisor = merge(
        {"approve_plan": "always", "interactive_reserve": 0.3, "fallback": {"read": "route", "code": "route"}},
        supervisor,
    )
    keep = supervisor.get("keep_ignored")
    if keep is not None and (not isinstance(keep, list) or not all(isinstance(item, str) for item in keep)):
        raise ConfigError("supervisor.keep_ignored must be a list of paths")
    approval = supervisor["approve_plan"]
    if approval == "preauthorized":
        raise ConfigError(f"supervisor.approve_plan {approval!r}: not implemented yet")
    if approval not in ("always", "risk_based"):
        raise ConfigError(f"invalid supervisor.approve_plan: {approval!r}")
    auto = supervisor.get("auto_approve", {})
    if not isinstance(auto, dict) or auto.keys() - {"write", "max_nodes"}:
        raise ConfigError("supervisor.auto_approve must be a table with write and max_nodes")
    write, most = auto.get("write", []), auto.get("max_nodes", 1)
    if not isinstance(write, list) or not all(isinstance(item, str) and item.strip("/") for item in write):
        raise ConfigError("supervisor.auto_approve.write must be a list of directories (\".\": the whole repository)")
    if type(most) is not int or most < 1:
        raise ConfigError("supervisor.auto_approve.max_nodes must be a positive number")
    fallback = supervisor.get("fallback")
    if not isinstance(fallback, dict) or any(
        not isinstance(value, str) or value not in ("route", "park")
        for value in fallback.values()
    ):
        raise ConfigError("supervisor.fallback must be a table of 'route' or 'park' values")
    if "supervisor" in repo:
        for key in _key_paths(repo.pop("supervisor"), "supervisor"):
            warnings.append(f"ignored repository {key}; configure it in the user layer")

    repo_defaults = _table(repo.get("tests"))
    for key in _TEST_PATH_OPTIONS:
        _table(package.get("tests")).pop(key, None)
        _ignore_repo(repo_defaults, key, f"tests.{key}", warnings)
    _validate_test_paths(_table(user.get("tests")), "tests")
    _extract_test_options(package)
    user_tests = _extract_test_options(user, pin_command=True)
    for project, config in user_tests.items():
        _validate_test_paths(config["tests"], f'projects."{project}".tests')
    repo_tests = _extract_test_options(repo)
    for project, config in repo_tests.items():
        for key in config["tests"]:
            warnings.append(f'ignored repository projects."{project}".tests.{key}; configure it in the user layer')

    # A replacement of a parent table must not erase protected user values or their siblings.
    for project in user_tests:
        node = repo
        path = ("projects", project, "tests")
        for index, key in enumerate(path):
            if key not in node:
                break
            if not isinstance(node[key], dict):
                node.pop(key)
                warnings.append(f"ignored repository {'.'.join(path[:index + 1])}; contains user-owned test options")
                break
            node = node[key]

    _table(package.get("models")).pop("allowed", None)
    user_models = user.get("models", {})
    if not isinstance(user_models, dict):
        raise ConfigError("[models] in the user layer must be a table")
    allowed = user_models.pop("allowed", [])
    if not _allowlist(allowed):
        raise ConfigError("models.allowed in the user layer must be a list of nonempty model IDs")
    allowed = allowed or None
    if "models" in repo and not isinstance(repo["models"], dict):
        repo.pop("models")
        warnings.append("ignored repository models; expected a table")
    elif "allowed" in _table(repo.get("models")):
        requested = repo["models"].pop("allowed")
        if not allowed or not _allowlist(requested):
            warnings.append("ignored repository models.allowed; requires a valid list and an active user allowlist")
        else:
            if extra := sorted(set(requested) - set(allowed)):
                warnings.append(f"ignored repository models.allowed entries outside the user allowlist: {extra}")
            allowed = [model for model in allowed if model in requested]
    _sanitize_repo(merge(package, user), repo, warnings, allowed)
    for layer, label in ((package, "package"), (user, "user")):
        for role_name, role in _table(layer.get("roles")).items():
            if isinstance(role, dict) and "effort" in role and not _valid_effort(role["effort"]):
                raise ConfigError(f"roles.{role_name}.effort in the {label} layer must be one of "
                                  f"{', '.join(KNOWN_EFFORTS)}")
    data = merge(merge(package, user), repo)
    data["supervisor"] = supervisor
    if user_tests:
        data = merge(data, {"projects": user_tests})
    if allowed is not None:
        data["models"] = {**_table(data.get("models")), "allowed": allowed}
    settings = Settings(data=data, root=root, sources=used, warnings=warnings)
    if root is not None:
        # From here on the harness's git calls inside this repository's worktrees are pinned to the git directories
        # git registered for them (gitops.git_process): a worker-writable ``.git`` pointer is never followed.
        with contextlib.suppress(OSError):
            trust_repository(root, settings.state_dir)
    return settings
