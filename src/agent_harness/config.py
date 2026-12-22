"""Layered configuration: package defaults < user config < project config.

- package: ``agent_harness/defaults.toml``
- user (this machine: accounts, gateways, model choices):
  ``$AGENT_HARNESS_HOME`` or ``$XDG_CONFIG_HOME/agent-harness`` or ``~/.config/agent-harness``
- project (committed with the repository: rules, tests, safety, git policy):
  ``<repo>/.agent-harness/config.toml``
"""

from __future__ import annotations

import copy
import os
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gitops import git_process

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
    try:
        common = git_process("rev-parse", "--path-format=absolute", "--git-common-dir",
                             cwd=start or Path.cwd(), check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None
    common_path = Path(common)
    if common_path.name == ".git":
        return common_path.parent
    # Bare repository or unusual layout: fall back to the current top level.
    top = git_process("rev-parse", "--show-toplevel", cwd=start or Path.cwd()).stdout.strip()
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


_TEST_OPT_OUTS = ("unsandboxed", "network")


def _table(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _extract_test_options(layer: dict[str, Any]) -> dict[str, Any]:
    protected = {}
    for project, config in _table(layer.get("projects")).items():
        tests = _table(_table(config).get("tests"))
        options = {key: tests.pop(key) for key in _TEST_OPT_OUTS if key in tests}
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

# Whole tables the repository layer cannot set (permissions, host binaries, service tools, credentials,
# endpoints, spending limits).
_REPO_IGNORED_TABLES = ("permissions", "binaries", "serve", "accounts", "gateways", "providers", "budgets")
# Keys of otherwise project-owned tables.
_REPO_IGNORED_KEYS = {
    "chat": ("permissions", "tools", "workspace"),
    "claude": ("lean",),
    "codex": ("ignore_user_config",),
    "tests": ("approval_timeout", "approval_poll"),
}
_ROLE_FREE_KEYS = ("model", "effort", "max_turns")
_ROLE_USER_KEYS = ("engine", "gateway", "provider", "fallback")
_SANDBOX_RANK = {"read-only": 0, "workspace-write": 1, "danger-full-access": 2}
_TOOLS_RANK = {"read": 0, "edit": 1, "assistant": 2}


def _rank(order: dict[str, int], value: Any, default: int) -> int:
    return order.get(value, default) if isinstance(value, str) else default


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


def _narrow_role(name: str, repo_role: dict[str, Any], base_role: dict[str, Any], base: dict[str, Any],
                 tool_sets: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    """The part of a repository role override that does not widen the user/package role of that name."""
    from .core.tools import DEFAULT_POLICY, ORDER

    def warn(key: str, why: str) -> None:
        warnings.append(f"ignored repository roles.{name}.{key}; {why}")

    kept: dict[str, Any] = {}
    for key, value in repo_role.items():
        if key in base_role and base_role[key] == value:
            kept[key] = value  # a restatement
        elif key in _ROLE_FREE_KEYS:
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


def _clamp_new_role(name: str, repo_role: dict[str, Any], warnings: list[str]) -> dict[str, Any] | None:
    """A role only the repository defines: a read-only Codex or Claude role. Never an ``api`` role."""
    if repo_role.get("engine") not in ("codex", "claude"):
        warnings.append(f"ignored repository roles.{name}; a repository-defined role needs engine = \"codex\" or "
                        "\"claude\" (configure other roles in the user layer)")
        return None
    clamped = {"engine": repo_role["engine"], "sandbox": "read-only", "permission_mode": "plan", "tools": "read"}
    clamped.update({key: repo_role[key] for key in _ROLE_FREE_KEYS if key in repo_role})
    for key, value in repo_role.items():
        if key not in clamped or (key in ("sandbox", "permission_mode", "tools") and value != clamped[key]):
            warnings.append(f"ignored repository roles.{name}.{key}; a repository-defined role is read-only and "
                            "plan-only (configure other roles in the user layer)")
    return clamped


def _sanitize_repo(base: dict[str, Any], repo: dict[str, Any], warnings: list[str]) -> None:
    """Default-deny for the repository layer (in place): drop or narrow whatever would widen ``base``."""
    for table in _REPO_IGNORED_TABLES:
        _ignore_repo(repo, table, table, warnings)
    for table, keys in _REPO_IGNORED_KEYS.items():
        if table not in repo:
            continue
        if not isinstance(repo[table], dict):
            _ignore_repo(repo, table, table, warnings, "expected a table")
            continue
        for key in keys:
            _ignore_repo(repo[table], key, f"{table}.{key}", warnings)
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
            repo["roles"][name] = _narrow_role(name, role, _table(base_roles[name]), base, tool_sets, warnings)
        elif (clamped := _clamp_new_role(name, role, warnings)) is not None:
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
    if approval in ("risk_based", "preauthorized"):
        raise ConfigError(f"supervisor.approve_plan {approval!r}: not implemented yet")
    if approval != "always":
        raise ConfigError(f"invalid supervisor.approve_plan: {approval!r}")
    fallback = supervisor.get("fallback")
    if not isinstance(fallback, dict) or any(
        not isinstance(value, str) or value not in ("route", "park")
        for value in fallback.values()
    ):
        raise ConfigError("supervisor.fallback must be a table of 'route' or 'park' values")
    if "supervisor" in repo:
        for key in _key_paths(repo.pop("supervisor"), "supervisor"):
            warnings.append(f"ignored repository {key}; configure it in the user layer")

    _extract_test_options(package)
    user_tests = _extract_test_options(user)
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
    _sanitize_repo(merge(package, user), repo, warnings)
    data = merge(merge(package, user), repo)
    data["supervisor"] = supervisor
    if user_tests:
        data = merge(data, {"projects": user_tests})
    if allowed is not None:
        data["models"] = {**_table(data.get("models")), "allowed": allowed}
    return Settings(data=data, root=root, sources=used, warnings=warnings)
