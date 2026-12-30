"""Real Seatbelt probes for approved goals and service tests."""

import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_do_seatbelt import home as home
from test_orchestrate_sandbox import GRAPH, audit, forbidden, snapshot
from test_seatbelt import _alive, eventually, kill_left_over
from test_serve import FakeGh, remote  # noqa: F401
from test_supervisor import TWO, Roles, approve_hash, commit_ignore_rules, reload, run_goal, write_node_file
from test_testbox import _DENIED, put

from agent_harness import cli, pipeline, serve, ship, testbox
from agent_harness.core import graph as g
from agent_harness.core import hostexec
from agent_harness.supervisor import Supervisor
from conftest import git

pytestmark = [pytest.mark.seatbelt, pytest.mark.skipif(sys.platform != "darwin", reason="requires Seatbelt")]


def commit_probe(repo, probe):
    put(repo / "probe.py", probe)
    git(repo, "add", "probe.py")
    git(repo, "commit", "-qm", "test probe")


DETACH = """
import os
import time
from pathlib import Path

def detach():
    parent = os.getpid()
    child = os.fork()
    marker = Path("started")
    if child == 0:
        os.setsid()
        marker.write_text(f"{parent} {os.getpid()}")
        time.sleep(120)
        os._exit(0)
    while not marker.exists() or len(marker.read_text().split()) != 2:
        time.sleep(0.01)
    return child
"""


def test_goal_seatbelt_policy_and_process_cleanup(repo, home, monkeypatch):
    credential = put(home / ".aws/credentials", "planted")
    outside = put(repo / "outside", "outside")
    settings = reload(repo, tests="exec python3 probe.py", baseline=True)
    Roles(monkeypatch, write_node_file)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        with socket.create_connection(address, timeout=2), listener.accept()[0]:
            pass
        commit_probe(repo, _DENIED + DETACH + f"""
import socket
Path("inside").write_text("positive")
assert Path("inside").read_text() == "positive"
denied(Path({str(credential)!r}).read_bytes, "credential")
denied(lambda: Path({str(outside)!r}).write_text("changed"), "outside")
denied(lambda: socket.create_connection({address!r}, timeout=2), "listener")
print("denials and positive control passed")
print("child", detach())
""")
        runner, goal, row = run_goal(settings, TWO)
        assert row["phase"] == g.READY, runner.status(goal)
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    assert credential.read_text() == "planted" and outside.read_text() == "outside"

    runs = settings.state_dir / "runs"
    goal_run = runs / f"{goal}.supervisor"
    goal_records = audit(goal_run)
    assert [record["phase"] for record in goal_records] == ["goal_baseline", "integrate", "integrate", "final"]
    logs = list(goal_run.glob("*.log"))
    records = list(goal_records)
    for node_id in ("a", "b"):
        node_run = runs / g.attempt_name(goal, node_id, 1)
        node_records = audit(node_run)
        assert [record["phase"] for record in node_records] == ["baseline", "round"]
        records.extend(node_records)
        logs.extend(node_run.glob("tests.*.log"))
    assert len(logs) == len(records) == 8
    for record in records:
        assert record["backend"] == "seatbelt" and len(record["policy_hash"]) == 64
        assert record["status"] == "completed" and record["exit_code"] == 0
    for log in logs:
        output = log.read_text()
        assert "denials and positive control passed" in output
        child, = [int(line.split()[1]) for line in output.splitlines() if line.startswith("child ")]
        assert not _alive(child)
    assert not testbox.blocking_records()


def test_service_ci_fix_seatbelt_policy_and_cleanup(repo, home, remote, monkeypatch):  # noqa: F811
    credential = put(home / ".aws/credentials", "planted")
    settings = reload(repo, tests="exec python3 probe.py", baseline=True)
    gh = FakeGh(remote)
    monkeypatch.setattr(ship, "gh", gh)

    def fix(tree, task):
        put(tree / "app.py", "VALUE = 2\n")
        return "fix"

    svc = serve.Service(settings, gh=gh, fixer=fix, desktop=None)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        with socket.create_connection(address, timeout=2), listener.accept()[0]:
            pass
        git(repo, "checkout", "-q", "feature")
        commit_probe(repo, _DENIED + DETACH + f"""
import socket
Path("inside").write_text("positive")
assert Path("inside").read_text() == "positive"
denied(Path({str(credential)!r}).read_bytes, "credential")
denied(lambda: socket.create_connection({address!r}, timeout=2), "listener")
print("child", detach())
""")
        git(repo, "push", "-q", "origin", "feature")
        git(repo, "checkout", "-q", "main")
        assert svc.poll_github() == 1 and svc.tick()
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()

    [approval] = svc.store.approvals()
    assert approval["action"] == "push" and approval["detail"]["tests_status"] == "passed"
    assert "tests: passed" in approval["detail"]["summary"]
    run = settings.state_dir / "runs" / approval["detail"]["run"]
    [record] = audit(run)
    assert record["phase"] == "ci_fix" and record["backend"] == "seatbelt"
    output = (run / "tests.log").read_text()
    child, = [int(line.split()[1]) for line in output.splitlines() if line.startswith("child ")]
    assert not _alive(child)
    assert not testbox.blocking_records()


def test_slow_seatbelt_baseline_renews_the_lease(repo, home, monkeypatch):
    settings = reload(repo, tests="exec python3 probe.py", baseline=True,
                      supervisor="[supervisor]\nlease_seconds = 4\nheartbeat_seconds = 1\n")
    commit_probe(repo, """
import time
from pathlib import Path
if "." not in Path.cwd().name and not Path("a/mod.py").exists():
    time.sleep(8)
""")
    Roles(monkeypatch, write_node_file)
    runner, goal, row = run_goal(settings, GRAPH)
    assert row["phase"] == g.READY and row["lease_token"] == 1, runner.status(goal)
    baseline = audit(settings.state_dir / "runs" / f"{goal}.supervisor")[0]
    assert baseline["phase"] == "goal_baseline" and baseline["backend"] == "seatbelt"
    assert baseline["duration"] > 4


CLI_RUNNER = """
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
from agent_harness import cli, pipeline, testbox

testbox.pwd = SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_dir=sys.argv[2]))
calls = Path(sys.argv[3])

def role(settings, role, prompt, *, cwd, **kwargs):
    with calls.open("a") as log:
        print(role, file=log)
    if role != "reviewer":
        directory = cwd / "a"
        directory.mkdir()
        (directory / "mod.py").write_text("value = 1")
    text = '{"verdict": "approve", "issues": []}' if role == "reviewer" else "done"
    return SimpleNamespace(ok=True, usage={}, text=text, capped=False, model="fake", account="fake")

pipeline.run_role = role
raise SystemExit(cli.main(sys.argv[4:]))
"""


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGKILL], ids=["sigterm", "sigkill"])
def test_interrupted_seatbelt_merge_resumes_after_cleanup(repo, home, monkeypatch, tmp_path, capsys, signum):
    settings = reload(repo, tests="exec python3 probe.py", supervisor=(
        '[supervisor]\nlease_seconds = 4\nheartbeat_seconds = 1\nkeep_ignored = ["probe-control"]\n'))
    commit_ignore_rules(repo, "/data\nprobe-control/\n")
    commit_probe(repo, DETACH + """
if "." not in Path.cwd().name and Path("a/mod.py").is_file() and not Path("probe-control").exists():
    detach()
    time.sleep(120)
""")
    store = Supervisor(settings).store
    graph_file = put(tmp_path / "graph.json", json.dumps(GRAPH))
    calls = tmp_path / "calls"
    source = Path(__file__).resolve().parents[1] / "src"
    command = [sys.executable, "-I", "-S", "-c", CLI_RUNNER, str(source), str(home), str(calls),
               "orchestrate", "--graph", str(graph_file), "--approve", approve_hash(GRAPH, settings)]
    pids = []
    records_dir = home / testbox._RECORDS
    with (tmp_path / "owner.log").open("w+") as output:
        with subprocess.Popen(command, cwd=repo, stdout=output, stderr=subprocess.STDOUT) as owner:
            def started():
                for marker in (settings.state_dir / "wt").glob("g*/started"):
                    values = marker.read_text().split()
                    if len(values) == 2 and "." not in marker.parent.name:
                        return marker
                return None

            try:
                assert eventually(started, seconds=45), (tmp_path / "owner.log").read_text()
                marker = started()
                pids = [int(value) for value in marker.read_text().split()]
                assert all(_alive(pid) for pid in pids)
                tree, goal = marker.parent, marker.parent.name
                assert store.node(goal, "a")["status"] == g.MERGING
                assert store.attempt(goal, "a", 1)["status"] == "ready"
                owner.send_signal(signum)
                assert owner.wait(timeout=45) == -signum
                before = snapshot(store, goal)
                if signum == signal.SIGKILL:
                    assert eventually(lambda: time.time() >= before[0]["lease_until"], seconds=30)
                    record, = testbox.blocking_records(tree)
                    assert record.owner_pid == owner.pid
                    assert cli.main(["goal", "resume", goal]) == 2
                    message = capsys.readouterr().err
                    assert str(tree) in message and "ah quarantine" in message and f"ah goal resume {goal}" in message
                    assert snapshot(store, goal) == before

                    monkeypatch.setattr(hostexec, "tty_available", lambda: True)
                    assert cli.main(["quarantine", "stop", record.path.stem]) == 0
                    assert cli.main(["quarantine", "release", record.path.stem, "--note", "checked"]) == 0
                else:
                    assert before[0]["lease_owner"] is None
                    goal_records = audit(settings.state_dir / "runs" / f"{goal}.supervisor")
                    assert [(line["phase"], line["status"]) for line in goal_records] == [("integrate", "cancelled")]
                assert not _alive(owner.pid) and all(not _alive(pid) for pid in pids)
                assert not testbox.blocking_records(tree)

                put(tree / "probe-control/continue", "continue")
                monkeypatch.setattr(pipeline, "run_role", forbidden)
                assert cli.main(["goal", "resume", goal]) == 0
                assert store.goal(goal)["phase"] == g.READY
                assert store.node(goal, "a")["attempt"] == 1
                assert len(calls.read_text().splitlines()) == 2
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.wait(timeout=45)
                if not pids and (marker := started()) is not None:
                    pids = [int(value) for value in marker.read_text().split()]
                for pid in pids:
                    if _alive(pid):
                        kill_left_over(SimpleNamespace(records=records_dir), pid)
