"""Machine setup for ``ah init``: detect what model access this machine has and write the user config.

Detected:
- Codex logins: ``~/.codex`` and ``~/.codex-*`` with ``auth.json``.
- The ``claude`` CLI.
- Local gateways on their usual ports, with their model lists.
- API keys in the environment.

The proposal is TOML text. An existing user config is never rewritten: only tables it does not have
yet are appended, after confirmation.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# (name, port, OpenAI-compatible base path, billing)
KNOWN_GATEWAYS = [("9router", 20128, "/v1", "subscription"), ("cliproxy", 8317, "/v1", "subscription"),
                  ("litellm", 4000, "/v1", "api"), ("ollama", 11434, "/v1", "local")]
# (provider name, kind, environment variables)
KNOWN_KEYS = [("anthropic", "anthropic", ["ANTHROPIC_API_KEY"]), ("openai", "openai", ["OPENAI_API_KEY"]),
              ("google", "gemini", ["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
              ("openrouter", "openai", ["OPENROUTER_API_KEY"])]
OPENROUTER_URL = "https://openrouter.ai/api/v1"
# Preferred model families per provider kind, best first; matched against the provider's model list.
PREFERENCES = {"anthropic": ["sonnet", "opus", "claude"], "gemini": ["pro", "flash", "gemini"],
               "openai": ["sol", "gpt", "claude", "sonnet", "qwen", "llama", ""]}
SKIP_MODELS = re.compile(r"embed|audio|realtime|tts|whisper|image|dall-e|moderation|transcribe|search|vision-preview",
                         re.IGNORECASE)

Ask = Callable[[str, str], str]
BILLING_ORDER = {"subscription": 0, "api": 1, "local": 2}


@dataclass
class Provider:
    name: str
    kind: str
    base_url: str | None
    billing: str
    key_env: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)


@dataclass
class Detected:
    codex_homes: list[tuple[str, Path]]
    codex_cli: bool
    claude_cli: bool
    providers: list[Provider]


def codex_homes(home: Path | None = None) -> list[tuple[str, Path]]:
    home = home or Path.home()
    found = []
    for path in sorted(home.glob(".codex*")):
        if path.is_dir() and (path / "auth.json").is_file():
            name = path.name[len(".codex-"):] if path.name.startswith(".codex-") else "default"
            found.append((name or "default", path))
    return found


def _get_json(url: str, headers: dict[str, str] | None = None, timeout: float = 2.0) -> Any:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (fixed local/provider URLs)
        return json.loads(response.read() or b"null")


def list_models(provider: Provider, key: str = "", timeout: float = 10.0) -> list[str]:
    """Model ids the provider reports; [] when it cannot be asked."""
    try:
        if provider.kind == "anthropic":
            data = _get_json(f"{provider.base_url or 'https://api.anthropic.com'}/v1/models?limit=100",
                             {"x-api-key": key, "anthropic-version": "2023-06-01"}, timeout)
            return [m["id"] for m in data.get("data") or []]
        if provider.kind == "gemini":
            data = _get_json(f"{provider.base_url or 'https://generativelanguage.googleapis.com'}/v1beta/models"
                             "?pageSize=200", {"x-goog-api-key": key}, timeout)
            return [m["name"].removeprefix("models/") for m in data.get("models") or []
                    if "generateContent" in (m.get("supportedGenerationMethods") or [])]
        headers = {"authorization": f"Bearer {key}"} if key else {}
        data = _get_json(f"{provider.base_url or 'https://api.openai.com/v1'}/models", headers, timeout)
        return [m["id"] for m in data.get("data") or [] if isinstance(m, dict) and m.get("id")]
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def preferred_model(kind: str, models: list[str]) -> str:
    usable = [m for m in models if not SKIP_MODELS.search(m)]
    for family in PREFERENCES.get(kind, [""]):
        matches = [m for m in usable if family in m.lower()]
        if matches:
            # Newest-looking first: model ids usually carry versions or dates.
            return sorted(matches, key=lambda m: [int(n) for n in re.findall(r"\d+", m)] or [0], reverse=True)[0]
    return usable[0] if usable else ""


def gateway_reachable(port: int, path: str, timeout: float = 4.0) -> bool:
    try:
        _get_json(f"http://127.0.0.1:{port}{path}/models", timeout=timeout)
        return True
    except urllib.error.HTTPError:
        return True          # it answered (e.g. 401): something is listening
    except (urllib.error.URLError, OSError, ValueError):
        return False


def detect(*, home: Path | None = None, env: dict[str, str] | None = None, which: Callable[[str], bool],
           probe: Callable[[int, str], bool] = gateway_reachable,
           models: Callable[[Provider, str], list[str]] = list_models) -> Detected:
    env = dict(os.environ if env is None else env)
    providers = []
    for name, port, path, billing in KNOWN_GATEWAYS:
        if probe(port, path):
            provider = Provider(name, "openai", f"http://127.0.0.1:{port}{path}", billing)
            provider.models = models(provider, "")
            providers.append(provider)
    for name, kind, names in KNOWN_KEYS:
        present = [n for n in names if env.get(n)]
        if present:
            provider = Provider(name, kind, OPENROUTER_URL if name == "openrouter" else None, "api", names)
            provider.models = models(provider, env[present[0]])
            providers.append(provider)
    # The first provider becomes the chat and fallback default: subscription gateways, then paid APIs,
    # then local models (usually small).
    providers.sort(key=lambda provider: BILLING_ORDER.get(provider.billing, 3))
    return Detected(codex_homes(home), which("codex"), which("claude"), providers)


# --- proposal ------------------------------------------------------------------------

def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return json.dumps(str(value))        # a TOML basic string is a JSON string for our values


def block(header: str, values: dict[str, Any], comment: str = "") -> str:
    lines = [f"# {line}" for line in comment.splitlines()] + [header]
    lines += [f"{key} = {_toml(value)}" for key, value in values.items() if value not in (None, "")]
    return "\n".join(lines)


def propose(detected: Detected, ask: Ask) -> list[tuple[str, str]]:
    """[(table key, TOML block)] for the user config, asking where a choice matters."""
    blocks: list[tuple[str, str]] = []
    for name, path in detected.codex_homes:
        home = "~/" + str(path.relative_to(Path.home())) if path.is_relative_to(Path.home()) else str(path)
        blocks.append((f"accounts.{name}", block("[[accounts]]", {"name": name, "codex_home": home},
                                                 "Codex login (detected)")))
    chosen: list[tuple[Provider, str]] = []
    for provider in detected.providers:
        default = preferred_model(provider.kind, provider.models)
        shown = ", ".join(provider.models[:12]) + (" ..." if len(provider.models) > 12 else "")
        where = provider.base_url or "API key in " + "/".join(provider.key_env)
        if ask(f"Use {provider.name} ({where})?", "y").lower() not in ("y", "yes"):
            continue
        model = ask(f"  model for {provider.name}" + (f" [{shown}]" if shown else ""), default)
        values: dict[str, Any] = {"kind": provider.kind, "base_url": provider.base_url, "billing": provider.billing}
        if provider.key_env:
            values["api_key_env"] = provider.key_env if len(provider.key_env) > 1 else provider.key_env[0]
        elif provider.billing != "local":
            answer = ask(f"  {provider.name} key: an environment variable, or FILE:KEY for a KEY=value file "
                         "such as an .env (empty: none)", "")
            if ":" in answer:
                values["token_file"], values["token_key"] = answer.rsplit(":", 1)
            elif answer:
                values["api_key_env"] = answer
        blocks.append((f"providers.{provider.name}", block(f"[providers.{provider.name}]", values)))
        if model:
            chosen.append((provider, model))
    if chosen:
        provider, model = chosen[0]
        blocks.append(("chat", block("[chat]", {"provider": provider.name, "model": model},
                                     "ah chat: the harness's own agent")))
        roles = {"planner": "read", "plan_review": "read", "executor": "edit", "coder": "edit", "reviewer": "read",
                 "researcher": "read", "scout": "read"}
        if not detected.codex_homes:
            # No Codex login: every role runs on the harness's own agent loop.
            for role, tools in roles.items():
                blocks.append((f"roles.{role}", block(f"[roles.{role}]", {
                    "engine": "api", "provider": provider.name, "model": model, "tools": tools, "fallback": ""},
                    "no Codex login: this role uses the agent loop" if role == "planner" else "")))
        else:
            # Codex first; when its accounts are out of quota, the API provider takes over.
            for role, tools in roles.items():
                blocks.append((f"roles.{role}_api", block(f"[roles.{role}_api]", {
                    "engine": "api", "provider": provider.name, "model": model, "tools": tools, "fallback": ""})))
                blocks.append((f"roles.{role}", block(f"[roles.{role}]", {"fallback": f"{role}_api"},
                                                      "Codex first, then the API provider")))
    elif not detected.codex_homes and not detected.claude_cli:
        blocks.append(("note", "# No model access found: log in with `codex login`, install Claude Code, start a\n"
                               "# gateway, or export an API key (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY),\n"
                               "# then run `ah init` again."))
    return blocks


def _has(data: dict[str, Any], key: str) -> bool:
    if key.startswith("accounts."):
        return bool(data.get("accounts"))
    if key == "note":
        return False
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def write_user_config(path: Path, blocks: list[tuple[str, str]], confirm: Callable[[str], bool]) -> list[str]:
    """Write a new config, or append the tables an existing one lacks. Returns the keys written."""
    existing: dict[str, Any] = {}
    if path.is_file():
        existing = tomllib.loads(path.read_text(encoding="utf-8"))
    new = [(key, text) for key, text in blocks if not _has(existing, key)]
    # An API fallback role is only useful when its main role will point at it: skip it when the user's
    # config already gives that role a fallback.
    roles = existing.get("roles") or {}
    new = [(key, text) for key, text in new
           if not (key.startswith("roles.") and key.endswith("_api")
                   and "fallback" in (roles.get(key[len("roles."):-len("_api")]) or {}))]
    if not new:
        return []
    body = "\n\n".join(text for _key, text in new) + "\n"
    if path.is_file():
        if not confirm(body):
            return []
        stamp = dt.date.today().isoformat()
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"\n\n# --- added by `ah init` on {stamp} ---\n\n" + body)
    else:
        if not confirm(body):
            return []
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# agent-harness settings for this machine (written by `ah init`; edit freely).\n\n" + body,
                        encoding="utf-8")
    tomllib.loads(path.read_text(encoding="utf-8"))      # never leave an unreadable config behind
    return [key for key, _text in new]
