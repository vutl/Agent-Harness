import io
import json
import socket
import stat
import threading
from types import SimpleNamespace

import pytest

from agent_harness import mcp, testbox, workershell
from agent_harness.core import sandbox
from agent_harness.pipeline import Run


@pytest.fixture
def shell(settings):
    return workershell.WorkerShell(settings, settings.root, Run.new(settings, "worker-shell"))


def message(method, **params):
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


def call(shell, **arguments):
    result = shell.handle(message("tools/call", name="exec", arguments=arguments))["result"]
    return result["content"][0]["text"], result["isError"]


def audit(shell):
    return [json.loads(line) for line in (shell.run.dir / "sandbox.jsonl").read_text().splitlines()]


def connect(config):
    server = json.loads(config.read_text())["mcpServers"]["ah"]
    assert server == {"type": "stdio", "command": "/usr/bin/nc", "args": ["-U", str(config.parent / "s")]}
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(30)
    try:
        connection.connect(server["args"][1])
    except BaseException:
        connection.close()
        raise
    return connection


def test_protocol_without_a_socket(shell, monkeypatch):
    def run(settings, worktree, command, **kwargs):
        assert command == "build"
        return sandbox.ExecResult("completed", exit_code=7, output=b"test failure")

    monkeypatch.setattr(testbox, "run", run)
    assert shell.handle(message("server/discover"))["error"]["code"] == -32601
    init = shell.handle(message("initialize", protocolVersion="2024-11-05"))["result"]
    assert init["serverInfo"]["name"] == "ah"
    assert init["protocolVersion"] == "2024-11-05" and init["capabilities"]["tools"] == {"listChanged": False}
    assert shell.handle({"method": "notifications/initialized"}) is None
    tool, = shell.handle(message("tools/list"))["result"]["tools"]
    assert tool["name"] == "exec" and tool["inputSchema"]["additionalProperties"] is False
    assert shell.handle(message("tools/call", name="other"))["error"]["code"] == -32602
    assert call(shell, command="build") == ("exit code 7\ntest failure", False)
    record, = audit(shell)
    assert record["phase"] == "worker" and record["exit_code"] == 7 and record["command"] == "build"


@pytest.mark.parametrize("arguments", [
    None, [], {}, {"command": 3}, {"command": ""}, {"command": "a" * 20_001},
    {"command": "ok", "cwd": "."}, {"command": "ok", "timeout": True}, {"command": "ok", "timeout": None},
    {"command": "ok", "timeout": 1.5}, {"command": "ok", "timeout": "2"}, {"command": "ok", "timeout": 0},
])
def test_invalid_arguments_are_audited(shell, monkeypatch, arguments):
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: pytest.fail("invalid command ran"))
    result = shell.handle(message("tools/call", name="exec", arguments=arguments))["result"]
    assert result["isError"] is True and result["content"][0]["text"].startswith("blocked: ")
    record, = audit(shell)
    assert record["phase"] == "worker" and record["status"] == "blocked"


@pytest.mark.parametrize(("cap", "arguments", "seconds"), [
    (180, {}, 120), (23, {}, 23), (180, {"timeout": 300}, 180), (180, {"timeout": 5}, 5),
])
def test_timeout_limits(shell, monkeypatch, cap, arguments, seconds):
    shell.settings.data["tests"]["timeout"] = cap

    def run(settings, worktree, command, *, timeout, execution_id, cancel, log):
        assert worktree == shell.worktree and settings is shell.settings
        assert timeout == seconds and execution_id and not cancel.is_set() and log == shell.run.test_log
        return sandbox.ExecResult("timeout", output=b"partial", execution_id=execution_id)

    monkeypatch.setattr(testbox, "run", run)
    assert call(shell, command="check", **arguments) == (f"timed out after {seconds} s\npartial", True)
    record, = audit(shell)
    assert record["status"] == "timeout" and record["execution_id"]


def test_testbox_timeout_defaults_to_the_configured_limit(settings):
    settings.data["tests"]["timeout"] = 30
    assert testbox.check_options(settings, "true")[-1] == 30
    assert testbox.check_options(settings, "true", timeout=7.5)[-1] == 7.5


def test_redaction_happens_before_cut_and_audit(shell, monkeypatch):
    shell.run.redactor = SimpleNamespace(text=lambda value: value.replace("SECRET", "[hidden]"))
    output = "SECRET" + "a" * 20_000 + "SECRET" * 7_000 + "b" * 20_000 + "SECRET"
    result = sandbox.ExecResult("blocked", reason="SECRET", output=output.encode())
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: result)
    text, failed = call(shell, command="check SECRET")
    line, output = text.split("\n", 1)
    assert failed and line == "blocked: [hidden]"
    assert len(output) == 30_000 and "SECRET" not in output
    assert output.startswith("[hidden]aaaa") and output.endswith("bbbb[hidden]") and "[output cut" in output
    record, = audit(shell)
    assert record["reason"] == "[hidden]" and record["command"] == "check [hidden]"


def test_quarantine_refuses_every_later_call(shell, monkeypatch):
    def run(*args, **kwargs):
        monkeypatch.setattr(testbox, "run", lambda *a, **kw: pytest.fail("quarantined command ran"))
        return sandbox.ExecResult("blocked", reason="unclean process", quarantined=True)

    monkeypatch.setattr(testbox, "run", run)
    for arguments in ({"command": "first"}, {"command": "second"}, {"command": "third", "timeout": False}):
        assert call(shell, **arguments) == ("blocked: unclean process", True)
    assert [(r["command"], r["quarantined"]) for r in audit(shell)] == [
        ("first", True), ("second", True), ("third", True),
    ]


def test_cancel_and_runner_error_are_audited(shell, monkeypatch):
    def run(*args, **kwargs):
        raise RuntimeError("runner failed")

    shell.cancel = threading.Event()
    monkeypatch.setattr(testbox, "run", run)
    assert call(shell, command="first") == ("blocked: RuntimeError: runner failed", True)
    shell.cancel.set()
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: pytest.fail("cancelled command ran"))
    assert call(shell, command="second") == ("blocked: cancelled", True)
    assert [r["status"] for r in audit(shell)] == ["blocked", "blocked"]


def test_oversized_line_ends_the_protocol_without_a_socket(shell):
    data = b"x" * (1024 * 1024 + 1) + b'\n{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
    output = io.StringIO()
    mcp.serve(io.BytesIO(data), output, handler=shell.handle)
    assert output.getvalue() == ""


@pytest.mark.outside_sandbox("a Unix socket")
def test_socket_protocol_and_modes(shell, monkeypatch):
    def run(*args, **kwargs):
        raise OSError("runner failed")

    monkeypatch.setattr(testbox, "run", run)
    with shell.open() as config:
        assert stat.S_IMODE(config.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(config.stat().st_mode) == 0o600
        with connect(config) as client, client.makefile("rb") as replies:
            client.sendall(json.dumps(message("initialize")).encode() + b"\n")
            assert json.loads(replies.readline())["result"]["serverInfo"]["name"] == "ah"
            request = message("tools/call", name="exec", arguments={"command": "build"})
            client.sendall(json.dumps(request).encode() + b"\n")
            failure = json.loads(replies.readline())["result"]
            assert failure["isError"] and failure["content"][0]["text"] == "blocked: OSError: runner failed"
            client.sendall(b"x" * (1024 * 1024 + 1))
            assert replies.readline() == b""
        with connect(config) as other, other.makefile("rb") as replies:
            other.sendall(json.dumps(message("tools/list")).encode() + b"\n")
            assert json.loads(replies.readline())["result"]["tools"][0]["name"] == "exec"
    assert not config.parent.exists()


@pytest.mark.outside_sandbox("a Unix socket")
@pytest.mark.parametrize("body_raises", [False, True])
def test_exit_cancels_and_joins_command(shell, monkeypatch, body_raises):
    started, cancelled = threading.Event(), threading.Event()

    def run(*args, cancel, **kwargs):
        started.set()
        assert shell._closing.wait(30) and cancel.is_set()
        cancelled.set()
        return sandbox.ExecResult("cancelled", reason="cancelled")

    monkeypatch.setattr(testbox, "run", run)
    config = client = None
    try:
        with shell.open() as config:
            client = connect(config)
            request = message("tools/call", name="exec", arguments={"command": "wait"})
            client.sendall(json.dumps(request).encode() + b"\n")
            assert started.wait(30)
            if body_raises:
                raise ValueError("worker failed")
    except ValueError as exc:
        assert body_raises and str(exc) == "worker failed"
    else:
        assert not body_raises
    finally:
        if client is not None:
            client.close()
    assert cancelled.is_set() and not config.parent.exists()
    assert [r["status"] for r in audit(shell)] == ["cancelled"]


@pytest.mark.outside_sandbox("a Unix socket")
def test_interrupt_during_join_still_removes_directory(shell, monkeypatch):
    join = threading.Thread.join

    def interrupted(thread):
        monkeypatch.setattr(threading.Thread, "join", join)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt), shell.open() as config:
        monkeypatch.setattr(threading.Thread, "join", interrupted)
        raise ValueError("worker failed")
    assert not config.parent.exists()


def test_unavailable_reason_checks_the_backend_and_bridge(shell, monkeypatch):
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: "no sandbox")
    assert shell.unavailable() == "no sandbox"
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: "")
    monkeypatch.setattr(workershell, "_NC", str(shell.run.dir / "missing"))
    assert "missing" in shell.unavailable()
