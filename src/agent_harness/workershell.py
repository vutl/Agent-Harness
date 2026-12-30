"""One sandboxed command tool for a Claude worker."""

from __future__ import annotations

import json
import os
import select
import shutil
import socket
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import gitops, mcp, testbox
from .config import Settings, tests_timeout
from .core import sandbox
from .core.tools import DEFAULT_TIMEOUT, EXEC_SPEC, exec_error
from .engines import WorkerBlocked
from .pipeline import Run, _ran_to_its_end, _test_diagnostic, tests_command

_NC = "/usr/bin/nc"
_OUTPUT_LIMIT = 30_000
_LINE_LIMIT = 1024 * 1024
_TOOLS = [{"name": EXEC_SPEC.name, "description": EXEC_SPEC.description, "inputSchema": EXEC_SPEC.parameters}]


class WorkerShell:
    def __init__(self, settings: Settings, worktree: Path, run: Run | None, cancel: sandbox.Cancellation | None = None,
                 tests: str | None = None):
        self.settings = settings
        self.worktree = worktree
        self._run = run
        self.audit_failed = False
        self.cancel = cancel
        # A worker must not make a program readable by naming it: the test command of the run decides that.
        self._program_of = (tests_command(settings) if tests is None else tests) or "sh"
        self._closing = threading.Event()
        self._lock = threading.Lock()
        self._connection: socket.socket | None = None
        self._refusal: sandbox.ExecResult | None = None  # set once: no command runs after it
        self._config = gitops.agent_config_fingerprint(worktree)

    @property
    def run(self) -> Run:
        if self._run is None:
            self._run = Run.new(self.settings, prefix="chat-")
        return self._run

    def unavailable(self) -> str:
        if reason := sandbox.unavailable_reason():
            return reason
        if not os.access(_NC, os.X_OK):
            return f"{_NC} is unavailable"
        pin = gitops.verified_worktree_pin(self.worktree, root=self.settings.root)
        if pin is None or pin.worktree != self.worktree.resolve():
            return "not the root of a registered harness worktree"
        return ""

    @contextmanager
    def open(self) -> Iterator[Path]:
        self._closing.clear()
        finished = threading.Event()
        listener = thread = None
        # Claude starts the program that mcp.json names, on the host: keep it out of every worker's reach.
        directory = Path(tempfile.mkdtemp(prefix="ah-", dir=testbox.private_directory()))
        try:
            address = directory / "s"
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(str(address))
            listener.listen()
            listener.settimeout(0.2)
            config = directory / "mcp.json"
            fd = os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump({"mcpServers": {"ah": {"type": "stdio", "command": _NC, "args": ["-U", str(address)]}}},
                          file)
            thread = threading.Thread(target=self._serve, args=(listener, finished))
            thread.start()
            yield config
        finally:
            self._close(directory, listener, thread, finished)

    def _close(self, directory: Path, listener: socket.socket | None, thread: threading.Thread | None,
               finished: threading.Event) -> None:
        interrupted = None
        while True:
            try:
                self._closing.set()
                with self._lock:
                    if self._connection is not None:
                        with suppress(OSError):
                            self._connection.shutdown(socket.SHUT_RDWR)
                if thread is not None and thread.ident is not None:
                    # Wait for the server before joining, even if a signal interrupts the wait.
                    finished.wait()
                    thread.join()
                if listener is not None:
                    listener.close()
                if directory.exists():
                    shutil.rmtree(directory)
                break
            except (KeyboardInterrupt, SystemExit) as exc:
                interrupted = exc
        if interrupted is not None:
            raise interrupted

    def _serve(self, listener: socket.socket, finished: threading.Event) -> None:
        try:
            while not self._closing.is_set():
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                with connection:
                    with self._lock:
                        if self._closing.is_set():
                            return
                        self._connection = connection
                    try:
                        with connection.makefile("rb") as source, connection.makefile("w", encoding="utf-8") as sink:
                            mcp.serve(source, sink, handler=self.handle, line_limit=_LINE_LIMIT)
                    except OSError:
                        pass  # The client disconnected.
                    finally:
                        with self._lock:
                            self._connection = None
        finally:
            finished.set()

    def is_set(self) -> bool:
        return self._closing.is_set() or (self.cancel is not None and self.cancel.is_set()) or self._client_left()

    def _client_left(self) -> bool:
        with self._lock:
            if self._connection is None:
                return False
            poll = select.poll()
            poll.register(self._connection, select.POLLIN)
            state = next((state for _, state in poll.poll(0)), 0)
            if state & ~select.POLLIN:  # closed, although a message may still wait to be read
                return True
            try:
                return bool(state) and self._connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
            except OSError:
                return True

    def check_handover(self) -> None:
        """Raise if no other worker may go on in this worktree after a call that used the shell."""
        gitops.check_quarantine(self.worktree)
        if changed := gitops.agent_config_changes(self.worktree, self._config):
            raise WorkerBlocked("agent/shell configuration appeared or changed in the worktree during the call ("
                                + ", ".join(changed[:10]) + "); not running another agent")

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        return mcp.handle(message, tools=_TOOLS, call=self._call, instructions=_TOOLS[0]["description"],
                          server_name="ah")

    def _call(self, _name: str, arguments: Any) -> tuple[str, bool]:
        if reason := exec_error(arguments):
            command = arguments.get("command") if isinstance(arguments, dict) else None
            return self._refuse(command if isinstance(command, str) else "", reason)
        return self.execute(arguments["command"], arguments.get("timeout", DEFAULT_TIMEOUT))

    def _refuse(self, command: str, reason: str) -> tuple[str, bool]:
        result = self._refusal or sandbox.ExecResult("blocked", reason=reason)
        return self._reply(command, time.time(), replace(result, execution_id=uuid.uuid4().hex), 0)

    def execute(self, command: str, timeout: int) -> tuple[str, bool]:
        start = time.time()
        execution_id = uuid.uuid4().hex
        seconds = 0.0
        try:
            if self._refusal:
                result = self._refusal
            else:
                seconds = min(timeout, tests_timeout(self.settings))
                if self.is_set():
                    result = sandbox.ExecResult("blocked", reason="cancelled")
                else:
                    result = testbox.run(self.settings, self.worktree, command, timeout=seconds,
                                         program_of=self._program_of,
                                         execution_id=execution_id, cancel=self, log=self.run.test_log)
        except (Exception, KeyboardInterrupt, SystemExit) as exc:
            result = sandbox.ExecResult("blocked", reason=f"{type(exc).__name__}: {exc}")
        return self._reply(command, start, replace(result, execution_id=execution_id), seconds)

    def _reply(self, command: str, start: float, result: sandbox.ExecResult, timeout: float) -> tuple[str, bool]:
        reason = _test_diagnostic(self.run.redactor, result.reason)
        if result.quarantined:
            reason = reason or "sandbox quarantined"
            self._refusal = sandbox.ExecResult("blocked", reason=reason, quarantined=True)
        output = self._output(result)
        audited = replace(result, reason=reason, output=b"", cut=None)
        if not self.run.audit_sandbox("worker", command, self.worktree, start, audited):
            self.audit_failed = True
            if not self._refusal:
                self._refusal = sandbox.ExecResult("blocked", reason="the audit record could not be written")
            result, reason, output = self._refusal, self._refusal.reason, ""
        failed = True
        if result.quarantined:
            line = f"blocked: {reason}"
        elif result.status == "timeout":
            line = f"timed out after {timeout:g} s"
        elif result.status in ("blocked", "cancelled") or reason.startswith("stopped:"):
            line = f"blocked: {reason or result.status}"
        elif result.exit_code is None:
            line = "blocked: sandbox did not report an exit code"
        else:
            line = f"exit code {result.exit_code}"
            failed = not _ran_to_its_end(result.exit_code)
        return _cut(f"{line}\n{output}" if output else line), failed

    def _output(self, result: sandbox.ExecResult) -> str:
        head = result.output[:result.cut].decode("utf-8", errors="replace")
        if result.truncated:
            tail = "" if result.cut is None else result.output[result.cut:].decode("utf-8", errors="replace")
            first, last = self.run.redactor.cut(head, tail)
            output = f"{first}\n[output truncated, {result.bytes_seen} bytes seen]\n{last}"
        else:
            output = self.run.redactor.text(head)
        return output


def _cut(text: str) -> str:
    if len(text) <= _OUTPUT_LIMIT:
        return text
    note = "\n[output cut to 30,000 characters]\n"
    keep = (_OUTPUT_LIMIT - len(note)) // 2
    return text[:keep] + note + text[-(_OUTPUT_LIMIT - len(note) - keep):]
