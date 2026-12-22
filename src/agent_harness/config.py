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
    data = merge(merge(package, user), repo)
    data["supervisor"] = supervisor
    if user_tests:
        data = merge(data, {"projects": user_tests})
    if allowed is not None:
        data["models"] = {**_table(data.get("models")), "allowed": allowed}
    return Settings(data=data, root=root, sources=used, warnings=warnings)
