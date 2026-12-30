"""Run the ah do pipeline with a fake Claude CLI and real sandboxed commands."""

import json
import shlex
import socket
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_do_seatbelt import home as home
from test_seatbelt import _alive, kill_left_over
from test_serve import Turns, chat_with, done_reply, drain, tool_reply
from test_testbox import _DENIED, put

from agent_harness import engines, pipeline, serve, testbox
from conftest import git

pytestmark = [pytest.mark.seatbelt, pytest.mark.skipif(sys.platform != "darwin", reason="requires Seatbelt")]

_DETACH = """
import os
import signal
from pathlib import Path
read, write = os.pipe()
if os.fork() == 0:
    os.close(read)
    os.setsid()
    Path("detached.pid").write_text(str(os.getpid()))
    os.close(write)
    signal.pause()
    os._exit(0)
os.close(write)
assert os.read(read, 1) == b""
assert Path("detached.pid").read_text()
"""

_WAIT = """
import os
import signal
from pathlib import Path
Path("pending.tmp").write_text(str(os.getpid()))
os.replace("pending.tmp", "pending.pid")
signal.pause()
"""

_FAKE_CLAUDE = r"""
import json
import os
import select
import signal
import subprocess
import sys
from pathlib import Path

sys.stdin.read()
assert "--strict-mcp-config" in sys.argv and "--restricted" in sys.argv
assert "mcp__ah__exec" in sys.argv[sys.argv.index("--allowedTools") + 1].split(",")
config = json.loads(Path(sys.argv[sys.argv.index("--mcp-config") + 1]).read_text())
server = config["mcpServers"]["ah"]
bridge = subprocess.Popen([server["command"], *server["args"]], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

def send(method, **params):
    request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    bridge.stdin.write(json.dumps(request) + "\n")
    bridge.stdin.flush()

def receive():
    signal.alarm(30)
    try:
        return json.loads(bridge.stdout.readline())["result"]
    finally:
        signal.alarm(0)

def command(text):
    send("tools/call", name="exec", arguments={"command": text})

send("initialize", protocolVersion="2024-11-05")
assert receive()["serverInfo"]["name"] == "ah"
for text in commands[:-1]:
    command(text)
    result = receive()
    assert not result["isError"] and result["content"][0]["text"].startswith("exit code 0"), result

watch = select.kqueue()
directory = os.open(".", os.O_RDONLY)
watch.control([select.kevent(directory, filter=select.KQ_FILTER_VNODE, flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                             fflags=select.KQ_NOTE_WRITE)], 0)
command(commands[-1])
while not Path("pending.pid").exists():
    assert watch.control(None, 1, 30), "sandboxed command did not start"
os.kill(int(Path("pending.pid").read_text()), 0)
print(json.dumps({"type": "result", "is_error": False, "result": "done"}))
"""


@pytest.fixture
def bridge(monkeypatch):
    """The path of a Unix socket has about 100 characters at most; pytest's directories are longer."""
    with tempfile.TemporaryDirectory(prefix="ah-", dir="/private/tmp") as directory:
        monkeypatch.setattr(testbox, "private_directory", lambda: Path(directory))
        yield


@pytest.mark.outside_sandbox("a Unix socket")
def test_worker_commands_use_seatbelt_and_stop_before_the_test_round(settings, home, bridge, monkeypatch):
    credential = put(home / ".aws/credentials", "planted")
    assert credential.read_text() == "planted"
    settings.data["tests"].update(command="test -f feature && echo tested", baseline=False, timeout=30)
    settings.data["roles"]["executor"] = {**settings.role("coder_claude"), "tool_set": "code"}
    run_id = "worker-shell"
    tree = settings.state_dir / "wt" / run_id
    markers = [tree / "detached.pid", tree / "pending.pid"]
    run_role = pipeline.run_role
    stage_and_commit = pipeline.stage_and_commit

    def role(settings, name, prompt, **kwargs):
        if name == "executor":
            return run_role(settings, name, prompt, **kwargs)
        assert name == "reviewer" and "shell" not in kwargs
        return engines.CallResult(ok=True, text='{"verdict":"approve","issues":[]}',
                                  role=name, model="fake", account=None, seconds=0, log_path=None)

    def stage(*args, **kwargs):
        assert all(not _alive(int(marker.read_text())) for marker in markers)
        return stage_and_commit(*args, **kwargs)

    with socket.socket() as listener:
        listener.settimeout(30)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        with socket.create_connection(address, timeout=30), listener.accept()[0]:
            pass
        probe = _DENIED + f"""
import socket
from pathlib import Path
assert Path("feature").read_text() == "ok"
git_dir = Path(Path(".git").read_text().split(": ", 1)[1].strip())
assert (git_dir / "HEAD").read_text()
Path("control").write_text("writable")
denied(Path({str(credential)!r}).read_bytes, "credential")
denied(lambda: socket.create_connection({address!r}, timeout=5), "listener")
denied(lambda: (git_dir / "worker-probe").write_text("unexpected"), "git directory")
"""
        put(settings.root / "probe.py", probe)
        git(settings.root, "add", "probe.py")
        git(settings.root, "commit", "-qm", "sandbox probe")
        commands = ["printf ok > feature", "python3 probe.py",
                    shlex.join(["python3", "-c", _DETACH]), shlex.join(["python3", "-c", _WAIT])]
        fake = put(home.parent / "claude", f"#!{sys.executable}\ncommands = {commands!r}\n" + _FAKE_CLAUDE)
        fake.chmod(0o700)
        monkeypatch.setattr(engines, "binary", lambda s, name: str(fake))
        monkeypatch.setattr(pipeline, "run_role", role)
        monkeypatch.setattr(pipeline, "stage_and_commit", stage)
        try:
            run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True,
                                            max_rounds=0, run_id=run_id)
            listener.setblocking(False)
            with pytest.raises(BlockingIOError):
                listener.accept()
            assert status == "ready" and git(tree, "show", "HEAD:feature").strip() == "ok"
            assert pipeline.load_run(settings, run.id)["tests_status"] == "passed"
            assert "tested" in (run.dir / "tests.r1.log").read_text()
            records = [json.loads(line) for line in (run.dir / "sandbox.jsonl").read_text().splitlines()]
            assert [r["phase"] for r in records] == ["worker"] * 4 + ["round"]
            assert [r["status"] for r in records] == ["completed"] * 3 + ["cancelled", "completed"]
            assert all(r["backend"] == "seatbelt" and not r["quarantined"] for r in records)
            git_dir = (tree / ".git").read_text().split(": ", 1)[1].strip()
            git_probe = tree / git_dir / "worker-probe"
            assert not git_probe.exists() and credential.read_text() == "planted"
            git_probe.write_text("host write works")
            git_probe.unlink()
            assert all(not _alive(int(marker.read_text())) for marker in markers)
        finally:
            for marker in markers:
                if marker.exists() and _alive(pid := int(marker.read_text())):
                    kill_left_over(SimpleNamespace(records=home / testbox._RECORDS), pid)


def test_chat_exec_runs_a_test_in_seatbelt_and_ships(settings, home):
    outside = home.parent / "outside"
    test = f"""from pathlib import Path

try:
    Path({str(outside)!r}).write_text("outside")
except PermissionError:
    print("outside write denied")
else:
    raise AssertionError("outside write succeeded")
"""
    settings.data["tests"].update(command="python3 check.py", timeout=30)
    provider = Turns(tool_reply("", "w", "write", path="check.py", content=test),
                     tool_reply("", "e", "exec", command="python3 check.py"),
                     tool_reply("", "b", "bash", command="python3 check.py"), done_reply())
    svc = chat_with(settings, provider)
    serve.send(settings, "add a test", "chat-seatbelt")
    drain(svc)
    messages, state = svc.sessions.load("chat-seatbelt")
    written, ran, denied = [m for m in messages if m.role == "tool"]
    assert not written.is_error and not ran.is_error and "exit code 0" in ran.content
    assert "outside write denied" in ran.content and not outside.exists()
    assert denied.is_error and "denied by policy: bash python3" in denied.content
    assert not svc.store.approvals()
    audit = settings.state_dir / "runs" / state["exec_run"] / "sandbox.jsonl"
    record, = [json.loads(line) for line in audit.read_text().splitlines()]
    assert record["backend"] == "seatbelt" and record["status"] == "completed"
    serve.request_ship(settings, "chat-seatbelt")
    drain(svc)
    [approval] = svc.store.approvals()
    assert approval["action"] == "ship" and approval["detail"]["tests_passed"]
    assert git(Path(state["worktree"]), "show", "HEAD:check.py") == test.rstrip()
    assert not outside.exists()
