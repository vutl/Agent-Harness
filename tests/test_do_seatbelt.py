"""Real pipeline probes. Only the model calls and the account's home are substituted."""

import contextlib
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_pipeline import fake_roles
from test_seatbelt import _alive, eventually, kill_left_over
from test_testbox import _DENIED, put, use_account_home

from agent_harness import jobs, pipeline, testbox
from agent_harness.core import quarantine, sandbox
from agent_harness.core.events import EventStore
from conftest import git

pytestmark = [pytest.mark.seatbelt, pytest.mark.skipif(sys.platform != "darwin", reason="requires Seatbelt")]


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path.resolve() / "home"
    home.mkdir()
    use_account_home(monkeypatch, home)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local/share"))
    return home


def run_project(settings, monkeypatch, command, worker, *, baseline=True):
    settings.data["tests"].update(command=command, baseline=baseline, timeout=30)
    seen = fake_roles(monkeypatch, executor_writes=worker)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True, max_rounds=0)
    meta = pipeline.load_run(settings, run.id)
    report = (run.dir / "report.md").read_text()
    assert meta["tests_location"] == "sandbox (seatbelt)" and "sandbox (seatbelt)" in report, report
    assert EventStore(settings.state_dir / "serve.db").approvals(None) == []
    assert seen == ["executor", "reviewer"], report
    return run, status, Path(meta["worktree"])


def test_mcp_denials_and_positive_control(settings, home, monkeypatch):
    monkeypatch.setenv("AGENT_HARNESS_SURFACE", "mcp")
    credential = put(home / ".aws/credentials", "planted")
    outside = put(settings.root.resolve() / "outside", "host")
    probe = _DENIED + f"""
from pathlib import Path
Path("inside").write_text("positive")
denied(Path({str(credential)!r}).read_bytes, "credential")
denied(lambda: Path({str(outside)!r}).write_text("changed"), "outside")
print("both denied")
"""
    put(settings.root / "probe.py", probe)
    git(settings.root, "add", "probe.py")
    git(settings.root, "commit", "-qm", "probe")
    run, status, tree = run_project(settings, monkeypatch, "python3 probe.py", lambda path: put(path / "feature"))
    assert status == "ready" and (tree / "inside").read_text() == "positive"
    assert outside.read_text() == "host" and credential.read_text() == "planted"
    for name in ("tests.base.log", "tests.r1.log"):
        assert "both denied" in (run.dir / name).read_text()
    record, = (home / testbox._RECORDS).glob("*.json")
    saved = quarantine._read(record)
    assert saved.state == "clean" and saved.worktree == tree.resolve()
    assert sandbox.EXECUTION_ID.fullmatch(record.stem) and len(saved.policy_hash) == 64


def test_baseline_failure_then_pass(settings, home, monkeypatch):
    run, status, tree = run_project(settings, monkeypatch, "test -f feature", lambda path: put(path / "feature"))
    meta = pipeline.load_run(settings, run.id)
    assert meta["baseline_outcome"] == "failed" and meta["tests_status"] == "passed"
    assert status == "ready" and (tree / "feature").is_file()


def test_worker_probe_cannot_reach_credentials_checkout_or_listener(settings, home, monkeypatch):
    credential = put(home / ".ssh/key", "planted")
    outside = put(settings.root.resolve() / "outside", "host")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        with socket.create_connection(address, timeout=2), listener.accept()[0]:
            pass
        source = _DENIED + f"""
import socket
from pathlib import Path
Path("inside").write_text("positive")
denied(Path({str(credential)!r}).read_bytes, "credential")
denied(lambda: Path({str(outside)!r}).write_text("changed"), "outside")
denied(lambda: socket.create_connection({address!r}, timeout=2), "listener")
print("all three denied")
raise SystemExit(7)
"""
        run, status, tree = run_project(settings, monkeypatch, "python3 probe.py",
                                        lambda path: put(path / "probe.py", source), baseline=False)
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    assert status == "changes" and (tree / "inside").read_text() == "positive"
    assert credential.read_text() == "planted" and outside.read_text() == "host"
    meta = pipeline.load_run(settings, run.id)
    assert meta["tests_status"] == "failed" and "exit code 7" in meta["tests_summary"]
    assert "all three denied" in (run.dir / "tests.r1.log").read_text()


def test_detached_child_gone_before_review(settings, home, monkeypatch):
    source = """
import os
import time
from pathlib import Path
if os.fork() == 0:
    os.setsid()
    Path("child.pid").write_text(str(os.getpid()))
    time.sleep(20)
    os._exit(0)
while not Path("child.pid").exists() or not Path("child.pid").stat().st_size:
    time.sleep(0.01)
"""
    run, status, tree = run_project(settings, monkeypatch, "python3 probe.py",
                                    lambda path: put(path / "probe.py", source), baseline=False)
    assert status == "ready" and not _alive(int((tree / "child.pid").read_text())), run.dir
    assert testbox.blocking_records(tree) == []


def test_offline_uv_with_pytest_bundle(settings, home, monkeypatch, capsys):
    bundle = Path(os.environ["AH_TESTBOX_BUNDLE"])
    assert (bundle / "bin/pytest").is_file()
    settings.data["tests"]["dependency_dir"] = str(bundle)
    source = """
from pathlib import Path
def test_project():
    Path("pytest-ran").touch()
"""
    run, status, tree = run_project(settings, monkeypatch, "uv run -q --with pytest python -m pytest -q",
                                    lambda path: put(path / "test_project.py", source), baseline=False)
    output = (run.dir / "tests.r1.log").read_text()
    if status == "ready":
        assert (tree / "pytest-ran").is_file() and "1 passed" in output
    else:
        assert status == "changes" and not (tree / "pytest-ran").exists(), output
        assert "offline" in output.lower() or "cache" in output.lower(), output
    with capsys.disabled():
        print(f"offline uv --with pytest: {status}\n{output}")


def test_killed_pipeline_blocks_new_process(settings, home):
    source = Path(__file__).resolve().parents[1] / "src"
    setup = """
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from agent_harness import config, gitops, pipeline, testbox
testbox.pwd = SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_dir=str(Path.home())))
settings = config.load()
tree = settings.state_dir / "wt/crashed"
"""
    start = setup + """
settings.data["tests"].update(command="exec python3 probe.py", timeout=30, baseline=False)
def role(settings, role, prompt, *, cwd, **kwargs):
    assert role == "executor"
    (cwd / "probe.py").write_text("import os, time; from pathlib import Path; "
                                  "Path('started').write_text(str(os.getpid())); time.sleep(20)")
    return SimpleNamespace(ok=True, usage={}, text="done", capped=False, model="fake", account="fake")
pipeline.run_role = role
pipeline.pipeline(settings, "task", plan_text="plan", run_id="crashed", sandbox_tests=True)
"""
    check = setup + """
branch = pipeline.load_run(settings, "crashed")["branch"]
for operation in (lambda: gitops.commit_if_staged(tree, "commit", settings),
                  lambda: gitops.remove_worktree(settings, tree, branch, force=True),
                  lambda: gitops.merge_locally(settings, branch),
                  lambda: gitops.validate_resume_worktree(settings, tree, branch)):
    try:
        operation()
    except gitops.SandboxQuarantineError:
        continue
    raise AssertionError("quarantined operation succeeded")
"""
    args = [sys.executable, "-I", "-S", "-c"]
    tree = settings.state_dir / "wt/crashed"
    marker = tree / "started"
    with subprocess.Popen([*args, start, str(source)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as owner:
        try:
            assert eventually(lambda: marker.exists() and marker.stat().st_size, seconds=12), (
                owner.communicate(timeout=1) if owner.poll() is not None else "test did not start")
            pid = int(marker.read_text())
            assert _alive(pid)
            owner.kill()
            assert owner.wait(timeout=5) == -signal.SIGKILL
            record, = testbox.blocking_records(tree)
            assert record.state == "quarantined" and record.owner_pid == owner.pid
            subprocess.run([*args, check, str(source)], check=True, timeout=10)
            assert tree.exists() and not (settings.root / "probe.py").exists()
        finally:
            if owner.poll() is None:
                owner.kill()
            if marker.exists() and marker.stat().st_size and _alive(int(marker.read_text())):
                kill_left_over(SimpleNamespace(records=home / testbox._RECORDS), int(marker.read_text()))


def test_cancel_job_cleans_up_sandbox_and_detached_child(settings, home):
    source = Path(__file__).resolve().parents[1] / "src"
    probe = """
import os
import time
from pathlib import Path
parent = os.getpid()
if os.fork() == 0:
    os.setsid()
    Path("started").write_text(f"{parent} {os.getpid()}")
time.sleep(60)
"""
    start = """
import os
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from agent_harness import cli, config, pipeline, testbox
testbox.pwd = SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_dir=str(Path.home())))
settings = config.load()
settings.data["tests"].update(command="exec python3 probe.py", timeout=60, baseline=False)
cli.load = lambda: settings

def role(settings, role, prompt, *, cwd, **kwargs):
    assert role == "executor"
    (cwd / "probe.py").write_text(sys.argv[2])
    return SimpleNamespace(ok=True, usage={}, text="done", capped=False, model="fake", account="fake")

pipeline.run_role = role
Path(sys.argv[3]).write_text(str(os.getpid()))
raise SystemExit(cli.main(sys.argv[4:]))
"""
    run_id = "cancel-sandbox"
    plan = put(home.parent / "plan.md", "plan")
    owner_file = home.parent / "owner.pid"
    tree = settings.state_dir / "wt" / run_id
    marker = tree / "started"
    command = [sys.executable, "-I", "-S", "-c", start, str(source), probe, str(owner_file),
               "do", "--run-id", run_id, "--plan", str(plan), "task"]
    jobs.start(settings, run_id, "do", command, cwd=settings.root)
    runner = jobs._children[run_id]
    try:
        assert eventually(lambda: marker.exists() and marker.stat().st_size, seconds=12), jobs.status(settings, run_id)
        owner = int(owner_file.read_text())
        pids = [int(pid) for pid in marker.read_text().split()]
        assert len(pids) == 2 and all(_alive(pid) for pid in pids)

        assert jobs.cancel(settings, run_id)
        assert jobs.status(settings, run_id)["state"] in ("cancelling", "cancelled")
        assert eventually(lambda: jobs.status(settings, run_id)["state"] == "cancelled", seconds=35)
        assert all(not _alive(pid) for pid in (owner, *pids))
        assert eventually(lambda: not _alive(runner.pid), seconds=5)
        meta = pipeline.load_run(settings, run_id)
        assert meta["status"] == "blocked" and meta["reason"] == "cancelled"
        assert tree.exists() and testbox.blocking_records(tree) == []
        assert jobs.running(settings) == []
    finally:
        if runner.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(runner.pid, signal.SIGKILL)
            runner.wait(timeout=5)
        if marker.exists():
            for pid in map(int, marker.read_text().split()):
                if _alive(pid):
                    kill_left_over(SimpleNamespace(records=home / testbox._RECORDS), pid)
