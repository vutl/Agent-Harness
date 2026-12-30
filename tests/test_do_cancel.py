import contextlib
import fcntl
import json
import os
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_pipeline import fake_roles

from agent_harness import cli, engines, jobs, mcp, pipeline, testbox
from agent_harness.core import sandbox, tools


@pytest.fixture
def scratch(settings, tmp_path, monkeypatch):
    paths = []
    settings.data["tests"] = {"command": "true", "timeout": 12}
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: "")
    records = tmp_path / "records"
    records.mkdir(mode=0o700)

    def prepare(settings, tree, command, *, log=None, execution_id=None, timeout=None, program_of=None):
        path = tmp_path / f"scratch-{len(paths)}"
        path.mkdir()
        paths.append(path)
        request = SimpleNamespace(record_directory=records, worktree=tree, execution_id=execution_id or path.name,
                                  policy=SimpleNamespace(write_roots=(tree, path)))
        return SimpleNamespace(scratch=path, request=request, verify=lambda: None,
                               unlock=lambda: None)

    monkeypatch.setattr(testbox, "prepare", prepare)
    return paths


@pytest.mark.parametrize("end", ["success", "error", "cancel"])
def test_sandbox_handlers_restored(settings, scratch, tmp_path, monkeypatch, end):
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    forwarded = []

    def outside(signum, frame):
        if end != "cancel":
            pytest.fail(f"signal {signum} escaped the sandbox call")
        assert len(scratch) == 1 and not scratch[0].exists()
        forwarded.append(signum)

    def backend(request, *, cancel, verify):
        assert all(signal.getsignal(sig) is not outside for sig in previous)
        if end == "error":
            raise RuntimeError("backend error")
        if end == "cancel":
            signal.raise_signal(signal.SIGTERM)
            assert cancel.is_set()
        return sandbox.ExecResult("completed", 0)

    monkeypatch.setattr(sandbox, "run", backend)
    try:
        for sig in previous:
            signal.signal(sig, outside)
        args = (settings, settings.root, tmp_path / "test.log")
        if end == "error":
            with pytest.raises(RuntimeError, match="backend error"):
                pipeline.run_tests(*args, sandbox_tests=True)
        else:
            result = pipeline.run_tests(*args, sandbox_tests=True)
            assert result.outcome == ("blocked" if end == "cancel" else "passed")
            if end == "cancel":
                assert forwarded == [signal.SIGTERM]
        assert all(signal.getsignal(sig) is outside for sig in previous)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    assert len(scratch) == 1 and not scratch[0].exists()


def test_sandbox_handlers_are_only_installed_in_the_main_thread(settings, scratch, tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("a worker tried to install a signal handler")

    monkeypatch.setattr(signal, "signal", unexpected)

    def backend(request, *, cancel, verify):
        assert not cancel.is_set()
        return sandbox.ExecResult("completed", 0)

    monkeypatch.setattr(sandbox, "run", backend)
    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(pipeline.run_tests, settings, settings.root, tmp_path / "test.log", sandbox_tests=True)
        assert call.result(timeout=5).outcome == "passed"


@pytest.mark.parametrize("baseline", [True, False])
def test_sigterm_blocks_the_pipeline_without_another_model_call(settings, scratch, monkeypatch, baseline):
    settings.data["tests"]["baseline"] = baseline
    roles = fake_roles(monkeypatch, executor_writes=lambda tree: (tree / "feature").touch())

    def backend(request, *, cancel, verify):
        signal.raise_signal(signal.SIGTERM)
        assert cancel.is_set()
        return sandbox.ExecResult("cancelled", reason="cancelled before release", admitted=True)

    finish = pipeline.Run.finish

    def retry_cancel(run, *args):
        signal.raise_signal(signal.SIGTERM)
        finish(run, *args)

    monkeypatch.setattr(sandbox, "run", backend)
    monkeypatch.setattr(pipeline.Run, "finish", retry_cancel)
    previous = signal.signal(signal.SIGTERM, lambda *_: pytest.fail("retried SIGTERM interrupted the pipeline"))
    try:
        run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True)
    finally:
        signal.signal(signal.SIGTERM, previous)
    meta = pipeline.load_run(settings, run.id)
    assert status == meta["status"] == meta["tests_status"] == "blocked"
    assert meta["reason"] == "cancelled" and Path(meta["worktree"]).is_dir() and not meta["sandbox_policy"]
    assert roles == ([] if baseline else ["executor"])
    assert scratch and not any(path.exists() for path in scratch)


def test_signal_during_preparation_cancels_before_launch(settings, scratch, tmp_path, monkeypatch):
    prepare = testbox.prepare

    def signal_during_prepare(*args, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        return prepare(*args, **kwargs)

    def backend(request, *, cancel, verify):
        assert cancel.is_set()
        return sandbox.ExecResult("cancelled")

    monkeypatch.setattr(testbox, "prepare", signal_during_prepare)
    monkeypatch.setattr(sandbox, "run", backend)
    result = pipeline.run_tests(settings, settings.root, tmp_path / "test.log", sandbox_tests=True)
    assert result.outcome == "blocked" and result[1] == "cancelled"


def test_ctrl_c_raises_after_sandbox_and_scratch_cleanup(settings, scratch, monkeypatch):
    roles = fake_roles(monkeypatch, executor_writes=lambda tree: pytest.fail("executor called after cancellation"))
    previous = signal.getsignal(signal.SIGINT)
    remove_scratch = testbox._remove_scratch
    cleaned = []

    def backend(request, *, cancel, verify):
        signal.raise_signal(signal.SIGINT)
        assert cancel.is_set()
        cleaned.append("sandbox")
        return sandbox.ExecResult("cancelled", admitted=True)

    def remove(path):
        assert cleaned == ["sandbox"]
        signal.raise_signal(signal.SIGINT)
        cleaned.append("scratch")
        return remove_scratch(path)

    settings.data["tests"]["baseline"] = True
    monkeypatch.setattr(sandbox, "run", backend)
    monkeypatch.setattr(testbox, "_remove_scratch", remove)
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        pipeline.pipeline(settings, "task", plan_text="plan", run_id="interrupt", sandbox_tests=True)
    meta = pipeline.load_run(settings, "interrupt")
    assert meta["status"] == meta["tests_status"] == "blocked" and meta["reason"] == "cancelled"
    assert Path(meta["worktree"]).is_dir() and roles == []
    assert cleaned == ["sandbox", "scratch"] and not scratch[0].exists()
    assert signal.getsignal(signal.SIGINT) is previous


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_scratch_removed_when_sandbox_raises(settings, scratch, monkeypatch, error):
    def backend(*args, **kwargs):
        raise error("sandbox raised")

    monkeypatch.setattr(sandbox, "run", backend)
    with pytest.raises(error, match="sandbox raised"):
        testbox.run(settings, settings.root, "true")
    assert len(scratch) == 1 and not scratch[0].exists()


def test_scratch_is_kept_if_a_raising_backend_left_its_record(settings, scratch, monkeypatch):
    def backend(request, **kwargs):
        record = SimpleNamespace(path=request.record_directory / f"{request.execution_id}.json")
        monkeypatch.setattr(testbox.quarantine, "check", lambda *args, **kwargs: [record])
        raise KeyboardInterrupt

    monkeypatch.setattr(sandbox, "run", backend)
    with pytest.raises(KeyboardInterrupt):
        testbox.run(settings, settings.root, "true")
    assert len(scratch) == 1 and scratch[0].is_dir()


def test_cancelled_sandbox_keeps_quarantined_scratch(settings, scratch, monkeypatch):
    roles = fake_roles(monkeypatch, executor_writes=lambda tree: pytest.fail("executor called after quarantine"))
    settings.data["tests"]["baseline"] = True

    def backend(request, *, cancel, verify):
        signal.raise_signal(signal.SIGTERM)
        assert cancel.is_set()
        return sandbox.ExecResult("blocked", reason="cleanup unconfirmed", quarantined=True, admitted=True)

    monkeypatch.setattr(sandbox, "run", backend)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True)
    meta = pipeline.load_run(settings, run.id)
    assert status == meta["tests_status"] == "blocked" and meta["reason"] == "cleanup unconfirmed"
    assert roles == [] and len(scratch) == 1 and scratch[0].is_dir()


@pytest.fixture
def job_record(settings):
    directory = jobs.jobs_dir(settings)
    path = directory / "old.json"
    path.write_text(json.dumps({"id": "old", "kind": "do", "pid": 123, "started": 1, "process_start": "start"}))
    return path


@pytest.mark.parametrize("exit_code", [None, 1])
def test_slow_cancel_holds_slot_until_runner_ends(settings, job_record, monkeypatch, exit_code):
    now = 1.0
    alive = True
    signals = []
    expired = []

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now, sleep=sleep))
    monkeypatch.setattr(jobs.quarantine, "process_start", lambda pid: "start" if alive else None)
    monkeypatch.setattr(jobs.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(jobs.hostexec, "expire_run_approvals", lambda settings, run_id: expired.append(run_id))
    monkeypatch.setattr(mcp, "_settings", lambda arguments: settings)
    monkeypatch.setattr(mcp, "_cli", lambda *args: "runs")
    job_record.with_suffix(".log").write_text("cleaning up\n")

    assert jobs.status(settings, "old")["state"] == "running"
    assert mcp.call_tool("harness_cancel", {"run_id": "old"}) == "cancelling"
    assert now == 1 + jobs._CANCEL_WAIT and expired == ["old"]
    assert mcp.call_tool("harness_cancel", {"run_id": "old"}) == "cancelling"
    assert signals == [(123, signal.SIGTERM)] and expired == ["old"]
    assert [job["state"] for job in jobs.running(settings, ("do",))] == ["cancelling"]
    assert "old (do) [cancelling]" in mcp.call_tool("harness_runs", {})
    report = mcp.call_tool("harness_run", {"run_id": "old"})
    assert "job: cancelling" in report and "--- progress\ncleaning up" in report
    with pytest.raises(mcp.ToolFailure, match="already running"):
        mcp.call_tool("harness_do", {"task": "t"})

    if exit_code is None:
        alive = False
    else:  # ended, and its process number was given to another process
        job_record.with_suffix(".exit").write_text(str(exit_code))
    status = jobs.status(settings, "old")
    assert status["state"] == "cancelled" and status.get("exit_code") == exit_code
    assert jobs.running(settings) == [] and not jobs.cancel(settings, "old")


def test_legacy_cancel_marker_is_recognized(settings, job_record, monkeypatch):
    stored = json.loads(job_record.read_text())
    job_record.write_text(json.dumps({**stored, "cancelled": 2}))
    monkeypatch.setattr(jobs.quarantine, "process_start", lambda pid: "replacement")
    assert jobs.status(settings, "old")["state"] == "cancelled" and jobs.running(settings) == []


@pytest.mark.parametrize("legacy", [False, True])
def test_job_cannot_signal_an_unverified_process(settings, job_record, monkeypatch, legacy):
    if legacy:
        meta = json.loads(job_record.read_text())
        del meta["process_start"]
        job_record.write_text(json.dumps(meta))
    monkeypatch.setattr(jobs.quarantine, "process_start", lambda pid: "replacement")
    monkeypatch.setattr(jobs.os, "kill", lambda *_: None)
    monkeypatch.setattr(jobs.os, "killpg", lambda *_: pytest.fail("signalled an unverified process"))
    assert jobs.status(settings, "old")["state"] == "lost"
    assert not jobs.cancel(settings, "old")


def test_job_identity_is_checked_again_before_signalling(settings, job_record, monkeypatch):
    starts = iter(("start", "replacement"))
    monkeypatch.setattr(jobs.quarantine, "process_start", lambda pid: next(starts, None))
    monkeypatch.setattr(jobs.os, "kill", lambda *_: None)
    monkeypatch.setattr(jobs.os, "killpg", lambda *_: pytest.fail("signalled a replaced process"))
    assert jobs.cancel(settings, "old")


def test_a_request_that_was_never_delivered_is_delivered_by_the_next_cancel(settings, job_record, monkeypatch):
    """The server stopped after it had stored the request, or the process could not be looked up for a moment."""
    meta = json.loads(job_record.read_text())
    job_record.write_text(json.dumps({**meta, "cancel_requested": 2}))
    alive, signals = True, []

    def killpg(pid, signum):
        nonlocal alive
        alive = False
        signals.append((pid, signum))

    monkeypatch.setattr(jobs.quarantine, "process_start", lambda pid: "start" if alive else None)
    monkeypatch.setattr(jobs.os, "killpg", killpg)
    assert jobs.status(settings, "old")["state"] == "cancelling"
    assert jobs.cancel(settings, "old") and signals == [(123, signal.SIGTERM)]
    alive = True  # it is still cleaning up
    assert jobs.cancel(settings, "old") and len(signals) == 1


def test_nobody_else_can_block_a_cancel_and_it_never_waits_forever(settings, job_record, monkeypatch):
    signals = []
    monkeypatch.setattr(jobs, "_CANCEL_WAIT", 0)
    monkeypatch.setattr(jobs.quarantine, "_LOCK_SECONDS", 0.2)
    monkeypatch.setattr(jobs.quarantine, "process_start", lambda pid: "start")
    monkeypatch.setattr(jobs.os, "killpg", lambda pid, signum: signals.append((pid, signum)))

    @contextlib.contextmanager
    def held(path):
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    with held(job_record.parent):  # another user can open a readable directory, and lock it
        assert jobs.cancel(settings, "old") and signals == [(123, signal.SIGTERM)]
    lock = job_record.parent / ".cancel.lock"
    assert lock.stat().st_mode & 0o777 == 0o600
    with held(lock), pytest.raises(TimeoutError, match="job cancellation lock"):
        jobs.cancel(settings, "old")
    assert len(signals) == 1


def test_old_job_can_still_cancel_its_own_child(settings, job_record, monkeypatch):
    meta = json.loads(job_record.read_text())
    del meta["process_start"]
    job_record.write_text(json.dumps(meta))
    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: child.returncode
    monkeypatch.setitem(jobs._children, "old", child)
    signals = []

    def killpg(pid, signum):
        signals.append((pid, signum))
        child.returncode = -signum

    monkeypatch.setattr(jobs.os, "killpg", killpg)
    assert jobs.cancel(settings, "old")
    assert signals == [(123, signal.SIGTERM)]


@pytest.mark.parametrize(("phase", "during_spawn", "api_shell"), [
    ("planner", True, False), ("executor", False, False), ("reviewer", False, False), ("executor", True, True),
    ("ship", False, False),
])
def test_sigterm_reaps_model_worker_before_the_pipeline_exits(settings, monkeypatch, phase, during_spawn, api_shell):
    settings.data["tests"] = {"command": ""}
    fake_roles(monkeypatch, executor_writes=lambda tree: (tree / "feature").touch())
    fake_role = pipeline.run_role
    popen, killpg = subprocess.Popen, os.killpg
    children, killed = [], []

    def spawn(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        if during_spawn:
            signal.raise_signal(signal.SIGTERM)
        return child

    def stop_when(_line):
        signal.raise_signal(signal.SIGTERM)

    def kill_worker(pid, signum):
        killed.append((pid, signum))
        signal.raise_signal(signal.SIGTERM)
        killpg(pid, signum)

    def run_role(settings, role, prompt, **kwargs):
        if role != phase:
            return fake_role(settings, role, prompt, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(engines.subprocess, "Popen", spawn)
            patch.setattr(engines.os, "killpg", kill_worker)
            if api_shell:
                patch.setattr(tools, "bash_environment", lambda root: dict(os.environ))  # it starts git
                tools.tool_bash(tools.Context(root=kwargs["cwd"]), "exec /bin/sleep 60")
            else:
                command = ["/bin/sh", "-c", "echo started; exec /bin/sleep 60"]
                engines.run_cli(command, "", timeout=5, stop_when=stop_when)
        pytest.fail("model call returned after SIGTERM")

    def outside(_signum, _frame):
        pytest.fail("the pipeline did not handle SIGTERM")

    monkeypatch.setattr(pipeline, "run_role", run_role)
    previous = signal.signal(signal.SIGTERM, outside)
    try:
        with pytest.raises(SystemExit) as stopped:
            if phase == "ship":
                run = SimpleNamespace(id="ship", dir=settings.state_dir / "runs" / "ship")
                monkeypatch.setattr(cli, "pipeline", lambda *args, **kwargs: (run, "ready"))
                monkeypatch.setattr(cli, "cmd_ship", lambda *args: run_role(settings, "ship", ""))
                cli.cmd_do(cli.build_parser().parse_args(["do", "--ship", "task"]), settings)
            else:
                pipeline.pipeline(settings, "task", sandbox_tests=True)
        child, = children
        assert stopped.value.code == 128 + signal.SIGTERM
        assert killed == [(child.pid, signal.SIGKILL)] and child.returncode == -signal.SIGKILL
        with pytest.raises(ChildProcessError):
            os.waitpid(child.pid, os.WNOHANG)
        assert signal.getsignal(signal.SIGTERM) is outside
    finally:
        signal.signal(signal.SIGTERM, previous)
        for child in children:
            if child.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
