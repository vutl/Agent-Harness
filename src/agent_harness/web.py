"""The web chat: a local page over the service, served by ``ah serve --web``.

Standard library only (``http.server``), so the package keeps no dependencies and needs no Node.
The page is static (``web/``); everything it shows comes from this JSON API.

Safety:
- it listens on 127.0.0.1 only;
- every ``/api`` request carries the token printed by ``ah serve --web`` (``Authorization: Bearer``),
  which another site in the browser cannot read or send;
- the ``Host`` header must be this address (a DNS-rebinding page gets nothing);
- API keys are written to ``keys.env`` (mode 600) in the user config directory and never sent back.

API (JSON):
    GET  /api/state                       sessions, pending approvals, recent notifications, usage, setup
    GET  /api/sessions/<id>               messages and state of one chat session
    GET  /api/sessions/<id>/diff          what the session changed against its base branch
    POST /api/sessions                    {text, session?}      a message (new session when absent)
    POST /api/sessions/<id>/ship          {title?}              ship the session as a PR (asks approval)
    GET  /api/approvals/<id>/diff         the diff an approval would push
    POST /api/approvals/<id>              {approve, note?}      answer an approval (host tests and shell commands
                                          and writes to protected paths can only be approved from a terminal:
                                          ``ah approve <id>``; 403 here)
    GET  /api/setup                       providers (key set or not) and the chat model
    POST /api/setup                       {provider, api_key, model?}  store a key, set the chat model
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import config as config_module
from . import gitops
from .core import hostexec
from .core.events import human_only
from .core.providers import resolve_key
from .core.session import to_json

STATIC = Path(__file__).resolve().parent / "web"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
SETUP_PROVIDERS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY"}
SESSION = re.compile(r"[A-Za-z0-9._-]{1,80}")


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def token_for(settings: config_module.Settings) -> str:
    """The page's access token, kept in the project state (mode 600) so ``ah web`` can print the URL again."""
    path = settings.state_dir / "web-token"
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(24)
    path.write_text(token, encoding="utf-8")
    path.chmod(0o600)
    return token


def save_key(env_name: str, value: str, directory: Path | None = None) -> Path:
    """Write ``ENV_NAME=value`` to the user's ``keys.env`` (mode 600), replacing an older value."""
    path = (directory or config_module.user_dir()) / "keys.env"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [line for line in (path.read_text(encoding="utf-8").splitlines() if path.is_file() else [])
             if line.partition("=")[0].strip() != env_name]
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    path.write_text("\n".join(lines + [f"{env_name}={value}"]) + "\n", encoding="utf-8")
    return path


class WebApp:
    """The API over one running service (``serve.Service``)."""

    def __init__(self, service: Any, *, token: str | None = None, list_models=None) -> None:
        from .setup import list_models as default_list_models

        self.service = service
        self.token = token or token_for(service.settings)
        self.list_models = list_models or default_list_models

    # --- reads ------------------------------------------------------------------------

    def session_summary(self, session: str) -> dict[str, Any]:
        messages, state = self.service.sessions.load(session)
        asks = [m.content for m in messages if m.role == "user" and m.content.strip()]
        path = self.service.sessions._path(session)
        return {"id": session, "title": (asks[0].strip().splitlines()[0][:80] if asks else session),
                "updated": path.stat().st_mtime if path.exists() else 0, "messages": len(messages),
                "waiting": state.get("waiting"), "branch": state.get("branch"),
                "busy": self.busy(session)}

    def busy(self, session: str) -> bool:
        """A message or ship request for this session is queued or being handled."""
        return any(e["session"] == session and e["kind"] in {"message", "ship"}
                   for status in ("pending", "running") for e in self.service.store.events(status, limit=200))

    def state(self) -> dict[str, Any]:
        store = self.service.store
        sessions = [self.session_summary(s) for s in self.service.sessions.sessions()]
        queued = {e["session"] for status in ("pending", "running") for e in store.events(status, limit=200)
                  if e["kind"] == "message"}
        for session in queued - {s["id"] for s in sessions}:
            sessions.append({"id": session, "title": session, "updated": time.time(), "messages": 0,
                             "waiting": None, "branch": None, "busy": True})
        sessions.sort(key=lambda s: s["updated"], reverse=True)
        # What the person is asked to approve is shown with control characters and ANSI escapes removed.
        approvals = [{k: a[k] for k in ("id", "session", "action", "created")} |
                     {"terminal_only": human_only(a),
                      "title": hostexec.printable(a["title"]),
                      # A tool call is rebuilt from the stored call (the tool and the whole command), not from
                      # anything the model said; its own words, if any, are in the summary once: one line, clipped,
                      # labelled untrusted, before the command. The page shows ``summary`` and nothing else of it.
                      "summary": hostexec.describe_approval(a, title_fallback=False),
                      "command": hostexec.printable((a.get("detail") or {}).get("command", ""))}
                     for a in store.approvals()]
        return {"repo": str(self.service.root), "project": self.service.settings.project_name,
                "sessions": sessions[:100], "approvals": approvals,
                "notifications": store.notifications(limit=30), "usage": self.usage(), "setup": self.setup()}

    def session(self, session: str) -> dict[str, Any]:
        messages, state = self.service.sessions.load(session)
        shown = [{**m, "tool_calls": [{k: c[k] for k in ("id", "name", "arguments")} for c in m["tool_calls"]]}
                 for m in to_json(messages)]
        return {"id": session, "messages": shown, "busy": self.busy(session),
                "waiting": state.get("waiting"), "branch": state.get("branch"),
                "shippable": bool(state.get("worktree"))}

    def usage(self) -> dict[str, Any]:
        from .core.usage import period_start
        from .engines import ledger

        try:
            rows = ledger(self.service.settings).summary(by=(), since=period_start("day"))
        except Exception:  # noqa: BLE001 (the meter is informative; a broken ledger must not break the page)
            return {}
        row = rows[0] if rows else {}
        return {"calls_today": row.get("calls") or 0, "tokens_today": row.get("total_tokens") or 0,
                "cost_today_usd": round(row.get("cost_usd") or 0.0, 4), "cache_hit_rate": row.get("cache_hit_rate")}

    def setup(self) -> dict[str, Any]:
        settings = self.service.settings
        providers = settings.data.get("providers") or {}
        chat = settings.section("chat")
        return {"providers": [{"name": name, "kind": (providers.get(name) or {}).get("kind", ""),
                               "key_set": bool(resolve_key(providers.get(name) or {}, settings.root))}
                              for name in SETUP_PROVIDERS if name in providers],
                "chat": {"provider": chat.get("provider"), "model": chat.get("model")},
                "ready": bool(chat.get("provider") and chat.get("model"))}

    def approval_diff(self, approval_id: str) -> str:
        approval = self.service.store.approval(approval_id)
        if approval is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "no such approval")
        detail = approval.get("detail") or {}
        worktree = Path(detail.get("worktree") or "")
        base = detail.get("base") or detail.get("sha")
        if not worktree.exists() or not base:
            return ""
        try:
            # Commit against commit: ``SUBMODULES_SEE`` keeps a gitlink change in the text the person approves.
            return gitops.git("diff", gitops.SUBMODULES_SEE, f"{base}..{detail.get('commit') or 'HEAD'}",
                              cwd=worktree, check=False)
        except gitops.GitTamperError as exc:  # blocked: git is not run in a worktree whose .git was changed
            return f"(diff not shown: the worktree's git directory was changed: {exc})"

    # --- writes -----------------------------------------------------------------------

    def send(self, body: dict[str, Any]) -> dict[str, Any]:
        from .serve import send

        text = str(body.get("text") or "").strip()
        if not text:
            raise ApiError(HTTPStatus.BAD_REQUEST, "empty message")
        session = body.get("session") or None
        if session is not None and not SESSION.fullmatch(str(session)):
            raise ApiError(HTTPStatus.BAD_REQUEST, "bad session id")
        if not self.setup()["ready"]:
            raise ApiError(HTTPStatus.CONFLICT, "set an API key and a model first (Setup)")
        session, event = send(self.service.settings, text, session)
        self.service.wake.set()
        return {"session": session, "event": event}

    def ship(self, session: str, body: dict[str, Any]) -> dict[str, Any]:
        from .serve import request_ship

        event = request_ship(self.service.settings, session, str(body.get("title") or "")[:120])
        self.service.wake.set()
        return {"event": event}

    def decide(self, approval_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body.get("approve"), bool):
            raise ApiError(HTTPStatus.BAD_REQUEST, "approve must be true or false")
        row = self.service.store.approval(approval_id)
        if body["approve"] and human_only(row):
            # Running the repository's test command or a chat session's shell command on the host: whoever can
            # reach this page (a script, a browser tab) is not a person at the terminal. Declining is harmless.
            raise ApiError(HTTPStatus.FORBIDDEN, f"approve from a terminal: ah approve {approval_id}")
        if not self.service.store.decide(approval_id, body["approve"], str(body.get("note") or "")[:500]):
            raise ApiError(HTTPStatus.CONFLICT, "already answered or unknown")
        self.service.wake.set()
        return {"ok": True}

    def configure(self, body: dict[str, Any]) -> dict[str, Any]:
        """Store an API key (validated by listing the provider's models) and choose the chat model."""
        from .setup import Provider, block, preferred_model, write_user_config

        name, key = str(body.get("provider") or ""), str(body.get("api_key") or "").strip()
        if name not in SETUP_PROVIDERS:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"provider must be one of {', '.join(SETUP_PROVIDERS)}")
        settings = self.service.settings
        kind = ((settings.data.get("providers") or {}).get(name) or {}).get("kind", name)
        if key:
            models = self.list_models(Provider(name=name, kind=kind, base_url=None, billing="api",
                                               key_env=[SETUP_PROVIDERS[name]]), key)
            if not models:
                raise ApiError(HTTPStatus.BAD_REQUEST, f"{name} did not accept this key (no models listed)")
            path = save_key(SETUP_PROVIDERS[name], key)
        else:
            if not resolve_key((settings.data.get("providers") or {}).get(name) or {}, settings.root):
                raise ApiError(HTTPStatus.BAD_REQUEST, "an API key is needed")
            models, path = [], config_module.user_dir() / "keys.env"
        model = str(body.get("model") or "").strip() or preferred_model(kind, models)
        if not model:
            raise ApiError(HTTPStatus.BAD_REQUEST, "choose a model")
        blocks = [(f"providers.{name}.token_file", block(f"[providers.{name}]", {
            "kind": kind, "api_key_env": SETUP_PROVIDERS[name], "token_file": str(path),
            "token_key": SETUP_PROVIDERS[name]}, "key stored by the web setup (keys.env, mode 600)"))]
        user = config_module.user_dir() / "config.toml"
        written = write_user_config(user, blocks, confirm=lambda _text: True)
        chat = settings.section("chat")
        if not (chat.get("provider") and chat.get("model")):
            written += write_user_config(user, [("chat", block("[chat]", {"provider": name, "model": model},
                                                               "ah chat / web chat: the harness's own agent"))],
                                         confirm=lambda _text: True)
        self.service.reload()
        return {"written": written, "models": models[:40], "setup": self.setup()}


def handler_for(app: WebApp, host: str, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "agent-harness"

        def log_message(self, *args: Any) -> None:   # quiet: the service log is for outcomes
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; "
                             "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: Any) -> None:
            self._send(status, json.dumps(data, default=str).encode("utf-8"), "application/json")

        def _route(self, method: str) -> None:
            if self.headers.get("Host") not in allowed_hosts:
                return self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
            path = self.path.split("?", 1)[0]
            if not path.startswith("/api/"):
                if method != "GET":
                    return self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method"})
                name = "index.html" if path in ("/", "") else path.lstrip("/")
                file = (STATIC / name).resolve()
                if not file.is_relative_to(STATIC) or not file.is_file() or file.suffix not in TYPES:
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return self._send(HTTPStatus.OK, file.read_bytes(), TYPES[file.suffix])
            if not secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {app.token}"):
                return self._json(HTTPStatus.UNAUTHORIZED, {"error": "token"})
            body: dict[str, Any] = {}
            if method == "POST":
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send JSON"})
                length = int(self.headers.get("Content-Length") or 0)
                if length > 200_000:
                    return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "too large"})
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": "bad JSON"})
                if not isinstance(body, dict):
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": "send an object"})
            parts = [p for p in path.split("/")[2:] if p]
            try:
                result = self._dispatch(method, parts, body)
            except ApiError as error:
                return self._json(error.status, {"error": str(error)})
            except Exception as error:  # noqa: BLE001
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})
            if result is None:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return self._json(HTTPStatus.OK, result)

        def _dispatch(self, method: str, parts: list[str], body: dict[str, Any]) -> Any:
            if parts and parts[0] == "sessions" and len(parts) > 1 and not SESSION.fullmatch(parts[1]):
                raise ApiError(HTTPStatus.BAD_REQUEST, "bad session id")
            match method, parts:
                case "GET", ["state"]:
                    return app.state()
                case "GET", ["sessions", session]:
                    return app.session(session)
                case "GET", ["sessions", session, "diff"]:
                    return {"diff": app.service.session_diff(session)}
                case "POST", ["sessions"]:
                    return app.send(body)
                case "POST", ["sessions", session, "ship"]:
                    return app.ship(session, body)
                case "GET", ["approvals", approval, "diff"]:
                    return {"diff": app.approval_diff(approval)}
                case "POST", ["approvals", approval]:
                    return app.decide(approval, body)
                case "GET", ["setup"]:
                    return app.setup()
                case "POST", ["setup"]:
                    return app.configure(body)
            return None

        def do_GET(self) -> None:  # noqa: N802
            self._route("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._route("POST")

    return Handler


def start(app: WebApp, port: int = 8765) -> tuple[ThreadingHTTPServer, str]:
    """Serve in a daemon thread; returns the server and the URL to open (with the token)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), handler_for(app, "127.0.0.1", port))
    server.daemon_threads = True
    port = server.server_address[1]
    server.RequestHandlerClass = handler_for(app, "127.0.0.1", port)
    threading.Thread(target=server.serve_forever, name="ah-web", daemon=True).start()
    return server, f"http://127.0.0.1:{port}/#token={app.token}"


__all__ = ["WebApp", "start", "token_for", "save_key", "ApiError"]
