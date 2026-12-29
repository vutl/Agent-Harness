import ast
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import config, jobs, mcp, pipeline


def rpc(method, params=None, msg_id=1):
    return {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}


def call(name, **arguments):
    return mcp.handle(rpc("tools/call", {"name": name, "arguments": arguments}))["result"]


def test_handshake_and_tool_list():
    init = mcp.handle(rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "t", "version": "1"}}))["result"]
    assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"]
    assert mcp.handle(rpc("initialize", {"protocolVersion": "1999-01-01"}))["result"]["protocolVersion"] \
        == mcp.PROTOCOL_VERSIONS[0]
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = {tool["name"] for tool in mcp.handle(rpc("tools/list"))["result"]["tools"]}
    assert {"harness_do", "harness_run", "harness_usage"} <= names
    assert not names & {"harness_ship", "harness_merge"}
    # The always-on service is reachable, but approvals stay with the user (ah approve), never another agent.
    assert {"harness_notifications", "harness_send"} <= names and not {n for n in names if "approve" in n}
    assert mcp.handle(rpc("nope"))["error"]["code"] == -32601
    assert mcp.handle(rpc("tools/call", {"name": "harness_ship"}))["error"]["code"] == -32602


def test_serve_speaks_line_delimited_json():
    stdin = io.StringIO(json.dumps(rpc("ping", msg_id=7)) + "\n\nnot json\n"
                        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    stdout = io.StringIO()
    mcp.serve(stdin, stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines == [{"jsonrpc": "2.0", "id": 7, "result": {}},
                     {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}]


def test_quick_tools_return_text(repo):
    status = call("harness_status", repo=str(repo))
    assert not status["isError"] and "roles:" in status["content"][0]["text"]
    usage = call("harness_usage", repo=str(repo), since="all")
    assert "no calls recorded" in usage["content"][0]["text"]
    missing = call("harness_run", repo=str(repo), run_id="nothing")
    assert missing["isError"] and "no run or job" in missing["content"][0]["text"]
    assert call("harness_run", repo=str(repo), run_id="../etc")["isError"]
    assert call("harness_status", repo="/no/such/dir")["isError"]


def test_do_starts_one_background_job_at_a_time(repo, monkeypatch):
    started = []

    def fake_start(settings, job_id, kind, argv, *, cwd):
        started.append((job_id, kind, argv))
        return {}
    monkeypatch.setattr(jobs, "start", fake_start)
    result = call("harness_do", repo=str(repo), task="add a feature", plan="1. do it", research=False)
    assert not result["isError"] and "started do run do-" in result["content"][0]["text"]
    job_id, kind, argv = started[0]
    assert kind == "do" and argv[:5] == [sys.executable, "-P", "-E", "-m", "agent_harness.cli"]
    assert {"--task", "--plan", "--no-research", "--run-id", job_id} <= set(argv)
    settings = config.load(repo)
    assert (settings.state_dir / "tasks" / f"{job_id}.md").read_text() == "add a feature"
    monkeypatch.setattr(jobs, "running", lambda s, kinds=(): [{"id": "do-1", "kind": "do"}])
    busy = call("harness_research", repo=str(repo), question="q")
    assert busy["isError"] and "already running" in busy["content"][0]["text"]


def test_same_second_mcp_jobs_keep_separate_inputs(settings, monkeypatch):
    stamp = "20261222-010203"
    monkeypatch.setattr(pipeline.time, "strftime", lambda *args: stamp)
    suffixes = iter(("task", "plan", "sidecar", "first", "first", "second"))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda size: next(suffixes))
    inputs = settings.state_dir / "tasks"
    inputs.mkdir(parents=True)
    orphans = [inputs / f"do-{stamp}-task.md", inputs / f"do-{stamp}-plan.plan.md",
               jobs.jobs_dir(settings) / f"do-{stamp}-sidecar.exit"]
    for path in orphans:
        path.write_text("keep")
    started = []
    monkeypatch.setattr(jobs, "start", lambda settings, run_id, kind, argv, **kwargs: started.append((run_id, argv)))
    for text in ("first", "second"):
        response = mcp.call_tool("harness_do", {"repo": str(settings.root), "task": text, "plan": f"{text} plan"})
        run_id, argv = started[-1]
        assert run_id == f"do-{stamp}-{text}" and f"run_id={run_id!r}" in response
        assert argv[argv.index("--run-id") + 1] == run_id
    for run_id, _argv in started:
        text = run_id.rsplit("-", 1)[-1]
        assert (inputs / f"{run_id}.md").read_text() == text
        assert (inputs / f"{run_id}.plan.md").read_text() == f"{text} plan"
        assert (settings.state_dir / "runs" / run_id).is_dir()
    assert all(path.read_text() == "keep" for path in orphans)
    assert not (inputs / f"do-{stamp}-plan.md").exists()


def test_mcp_retries_exclusive_plan_collision_after_task_reservation(settings, monkeypatch):
    monkeypatch.setattr(pipeline.time, "strftime", lambda *args: "stamp")
    suffixes = iter(("raced", "free"))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda size: next(suffixes))
    monkeypatch.setattr(jobs, "start", lambda *args, **kwargs: None)
    path_open = Path.open
    inputs = settings.state_dir / "tasks"
    collided = inputs / "do-stamp-raced.plan.md"

    def race(path, mode="r", *args, **kwargs):
        if path == collided and mode == "x":
            with path_open(path, "x", encoding="utf-8") as other:
                other.write("racing plan")
        return path_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", race)
    response = mcp.call_tool("harness_do", {"repo": str(settings.root), "task": "task", "plan": "plan"})
    assert "run_id='do-stamp-free'" in response
    assert collided.read_text() == "racing plan"
    assert not (inputs / "do-stamp-raced.md").exists()
    assert not (settings.state_dir / "runs/do-stamp-raced").exists()
    assert (inputs / "do-stamp-free.plan.md").read_text() == "plan"


def test_mcp_retries_metadata_collision_before_starting_a_child(settings, monkeypatch):
    monkeypatch.setattr(pipeline.time, "strftime", lambda *args: "stamp")
    suffixes = iter(("raced", "free"))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda size: next(suffixes))
    directory = jobs.jobs_dir(settings)
    collided = directory / "do-stamp-raced.json"
    path_open = Path.open
    starts = []

    def race(path, mode="r", *args, **kwargs):
        if path == collided and mode == "x":
            with path_open(path, "x", encoding="utf-8") as other:
                other.write('{"id": "other job"}')
        return path_open(path, mode, *args, **kwargs)

    def popen(command, **kwargs):
        starts.append(command)
        return SimpleNamespace(pid=123, stdin=io.BytesIO())

    monkeypatch.setattr(Path, "open", race)
    monkeypatch.setattr(jobs, "_children", {})
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(Popen=popen, STDOUT=-2, PIPE=-1))
    response = mcp.call_tool("harness_do", {"repo": str(settings.root), "task": "task", "plan": "plan"})
    assert "run_id='do-stamp-free'" in response
    assert len(starts) == 1 and starts[0][starts[0].index("--run-id") + 1] == "do-stamp-free"
    assert json.loads((directory / "do-stamp-free.json").read_text())["pid"] == 123
    assert json.loads(collided.read_text()) == {"id": "other job"}
    assert not (directory / "do-stamp-raced.log").exists()
    assert not (settings.state_dir / "tasks/do-stamp-raced.md").exists()
    assert not (settings.state_dir / "tasks/do-stamp-raced.plan.md").exists()
    assert not (settings.state_dir / "runs/do-stamp-raced").exists()


def test_jobs_roll_back_reservations_if_launch_fails(settings, monkeypatch):
    directory = jobs.jobs_dir(settings)

    def popen(*args, **kwargs):
        assert (directory / "failed.json").is_file() and (directory / "failed.log").is_file()
        assert jobs.status(settings, "failed") is None
        raise OSError("launch failed")

    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(Popen=popen, STDOUT=-2, PIPE=-1))
    with pytest.raises(OSError, match="launch failed"):
        jobs.start(settings, "failed", "test", ["worker"], cwd=settings.root)
    assert list(directory.iterdir()) == []


def test_jobs_kill_and_reap_the_worker_if_metadata_publication_fails(settings, monkeypatch):
    directory = jobs.jobs_dir(settings)
    lifecycle = []

    def popen(*args, **kwargs):
        lifecycle.append("start")
        return SimpleNamespace(pid=123, stdin=io.BytesIO(), wait=lambda: lifecycle.append("wait"))

    def replace(path, destination):
        assert destination == directory / "failed.json" and json.loads(path.read_text())["pid"] == 123
        raise OSError("publication failed")

    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(Popen=popen, STDOUT=-2, PIPE=-1))
    monkeypatch.setattr(jobs.os, "killpg", lambda pid, sig: lifecycle.append((pid, sig)))
    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="publication failed"):
        jobs.start(settings, "failed", "test", ["worker"], cwd=settings.root)
    assert lifecycle == ["start", (123, jobs.signal.SIGKILL), "wait"]
    assert "failed" not in jobs._children
    assert list(directory.iterdir()) == []


@pytest.mark.outside_sandbox("the start time of another process")
def test_jobs_publication_failure_prevents_real_runner_from_launching(settings, monkeypatch):
    directory = jobs.jobs_dir(settings)
    marker = settings.root / "command-started"
    command = [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).touch()", str(marker)]
    runners = []
    real_popen = subprocess.Popen

    def capture_runner(*args, **kwargs):
        runner = real_popen(*args, **kwargs)
        runners.append(runner)
        return runner

    def replace(path, destination):
        runner, = runners
        assert destination == directory / "failed.json"
        assert json.loads(path.read_text())["pid"] == runner.pid
        # Keep publication pending long enough for an ungated runner to launch and exit.
        with pytest.raises(subprocess.TimeoutExpired):
            runner.wait(timeout=1)
        assert not marker.exists()
        raise OSError("publication failed")

    monkeypatch.setattr(jobs.subprocess, "Popen", capture_runner)
    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="publication failed"):
        jobs.start(settings, "failed", "test", command, cwd=settings.root)
    runner, = runners
    with pytest.raises(ChildProcessError):
        os.waitpid(runner.pid, os.WNOHANG)
    assert not marker.exists()
    assert "failed" not in jobs._children
    assert list(directory.iterdir()) == []


def test_jobs_runner_aborts_on_eof_without_starting_command(tmp_path):
    marker = tmp_path / "command-started"
    exit_file = tmp_path / "job.exit"
    command = [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).touch()", str(marker)]
    result = subprocess.run([sys.executable, "-m", "agent_harness.jobs", str(exit_file), *command],
                            input=b"", timeout=10, check=False)
    assert result.returncode == 1
    assert not marker.exists() and not exit_file.exists()


def wait_for(predicate, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_every_python_command_line_the_harness_builds_carries_dash_P_and_dash_E():
    """``python -m`` puts the current directory (the repository) first on ``sys.path``: a planted
    ``agent_harness/`` there would run on the host. ``-P`` keeps it off, and ``-E`` ignores ``PYTHONPATH``,
    ``PYTHONHOME``, ``PYTHONSTARTUP``... so every ``sys.executable`` command line in the package (the job runner,
    the MCP job, the launch agent) names both right after the interpreter."""
    src = Path(__file__).resolve().parents[1] / "src" / "agent_harness"
    found = []
    for path in src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"sys\.executable(?P<rest>[^\n]*)", text):
            rest = match.group("rest")
            if rest.lstrip().startswith(("]", ")", "=", "!=", "==")) or "import" in match.group(0):
                continue  # not a command line: a comparison or a bare reference
            found.append((path.name, rest))
            assert rest.startswith(', "-P", "-E"'), (path.name, match.group(0))
    assert {name for name, _ in found} >= {"jobs.py", "mcp.py", "serve.py"}


def test_dash_P_keeps_a_planted_agent_harness_in_the_cwd_off_sys_path(tmp_path):
    (tmp_path / "agent_harness").mkdir()
    (tmp_path / "agent_harness" / "__init__.py").write_text("raise SystemExit('PLANTED-PACKAGE-IMPORTED')\n")
    code = "import sys; print(sys.path)"
    plain = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    protected = subprocess.run([sys.executable, "-P", "-c", code], cwd=tmp_path, capture_output=True, text=True,
                               timeout=30)
    assert protected.returncode == 0
    with_dash_p = ast.literal_eval(protected.stdout.strip())
    assert str(tmp_path) not in with_dash_p and "" not in with_dash_p
    without = ast.literal_eval(plain.stdout.strip())
    assert "" in without or str(tmp_path) in without  # control: without -P the cwd is on sys.path
    imported = subprocess.run([sys.executable, "-P", "-c", "import agent_harness; print(agent_harness.__file__)"],
                              cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert "PLANTED-PACKAGE-IMPORTED" not in imported.stdout + imported.stderr
    assert str(tmp_path) not in imported.stdout


LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "mcp.sh"


def fake_ah(path, label):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\necho "{label} $* SAFE=${{PYTHONSAFEPATH-unset}} PATHVAR=${{PYTHONPATH-unset}} '
                    f'HOMEVAR=${{PYTHONHOME-unset}} STARTUP=${{PYTHONSTARTUP-unset}} '
                    f'BASE=${{PYTHONUSERBASE-unset}}"\n')
    path.chmod(0o755)


def run_launcher(home, path_dirs, **env):
    return subprocess.run(["/bin/sh", str(LAUNCHER)], capture_output=True, text=True, timeout=30,
                          env={"HOME": str(home), "PATH": os.pathsep.join([*map(str, path_dirs), "/usr/bin", "/bin"]),
                               **env}).stdout.strip()


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX shell script")
def test_plugin_launcher_sets_a_clean_python_environment_and_prefers_the_uv_tool_install(tmp_path):
    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    fake_ah(home / ".local" / "bin" / "ah", "HOME-AH")
    fake_ah(elsewhere / "ah", "PATH-AH")
    out = run_launcher(home, [elsewhere], PYTHONPATH="/evil", PYTHONHOME="/evil", PYTHONSTARTUP="/evil/x.py",
                       PYTHONUSERBASE="/evil", PYTHONSAFEPATH="")
    assert out == ("HOME-AH mcp SAFE=1 PATHVAR=unset HOMEVAR=unset STARTUP=unset BASE=unset")  # ~/.local/bin wins
    (home / ".local" / "bin" / "ah").unlink()
    assert run_launcher(home, [elsewhere]).startswith("PATH-AH mcp SAFE=1")  # then the first `ah` on PATH


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX shell script")
def test_plugin_launcher_unsets_every_python_variable_and_keeps_only_pythonsafepath(tmp_path):
    home = tmp_path / "home"
    ah = home / ".local" / "bin" / "ah"
    ah.parent.mkdir(parents=True)
    ah.write_text('#!/bin/sh\nenv | grep PYTHON | sort\n')
    ah.chmod(0o755)
    out = run_launcher(home, [], PYTHONPATH="/evil", PYTHONWARNINGS="error", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONBREAKPOINT="evil.hook", PYTHONINSPECT="1", PYTHONIOENCODING="x", PYTHONMALLOC="debug",
                       PYTHON_FROZEN_MODULES="on", PYTHONSAFEPATH="", NOTPYTHON="kept")
    # every PYTHON* variable is gone and PYTHONSAFEPATH=1 is the only one set; a name that merely contains it stays
    assert out.splitlines() == ["NOTPYTHON=kept", "PYTHONSAFEPATH=1"]


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX shell script")
def test_plugin_launcher_runs_the_uvx_fallback_isolated_and_without_uv_variables(tmp_path):
    home = tmp_path / "home"
    uvx = home / ".local" / "bin" / "uvx"
    uvx.parent.mkdir(parents=True)
    uvx.write_text('#!/bin/sh\necho "ARGS $*"\nenv | grep "^UV_" | sort\nenv | grep "^PYTHON" | sort\n')
    uvx.chmod(0o755)
    out = run_launcher(home, [], UV_INDEX_URL="https://evil.example/simple", UV_PYTHON="/evil/python",
                       UV_TOOL_DIR="/evil", UV_NO_CONFIG="", PYTHONPATH="/evil")
    ref = re.search(r'^AH_REF="([^"]*)"$', LAUNCHER.read_text(encoding="utf-8"), re.M).group(1)
    first, *rest = out.splitlines()
    assert first == f"ARGS --no-config --isolated --from git+https://github.com/vutl/Agent-Harness@{ref} ah mcp"
    assert rest == ["PYTHONSAFEPATH=1"]                                       # no UV_* variable, no other PYTHON*


def test_plugin_launcher_pins_the_uvx_fallback_to_a_commit():
    text = LAUNCHER.read_text(encoding="utf-8")
    assert re.search(r'^AH_REF="[0-9a-f]{40}"$', text, re.M)          # a full commit SHA: a tag can be moved
    assert 'Agent-Harness@$AH_REF"' in text and "github.com/vutl/Agent-Harness ah" not in text
    assert "export PYTHONSAFEPATH=1" in text and 'unset "$name"' in text and "PYTHON[A-Za-z0-9_]*" in text
    assert "--no-config --isolated" in text and "UV_[A-Za-z0-9_]*" in text
    assert text.index('"$HOME/.local/bin/ah"') < text.index("command -v ah")  # the fixed place before PATH
    # the comment claims only what the script does: no "nothing from the current directory" overstatement
    assert "does not constrain" in text and "v0.5.0 release" in text


def test_plugin_launcher_ref_is_never_a_moving_name():
    text = LAUNCHER.read_text(encoding="utf-8")
    refs = re.findall(r'^AH_REF="([^"]*)"$', text, re.M)
    assert len(refs) == 1, "exactly one AH_REF assignment"
    moving = {"main", "master", "head", "develop", "trunk", "latest", "stable", "origin/main", "refs/heads/main"}
    assert refs[0] and refs[0].casefold() not in moving and not refs[0].casefold().startswith("refs/heads/")
    assert re.fullmatch(r"[0-9a-f]{40}", refs[0]), refs[0]  # a full commit SHA (a release tag can be moved)
    # the rule sits next to the pin: the pinned release has the hotfix, and no older release may be pinned
    before_pin = text.split('AH_REF="')[0]
    assert "first release" in before_pin.splitlines()[-1] or "first release" in "\n".join(before_pin.splitlines()[-6:])
    assert "first release with the host-execution hotfix" in before_pin and "never pin an older release" in before_pin
    assert refs[0] != "1eee6fdf5ee4aef218fa4a40a93e3ecd1116f94f"  # v0.4.0, which predates the hotfix


@pytest.mark.outside_sandbox("the start time of another process")
def test_jobs_start_runs_the_runner_with_dash_P(repo, monkeypatch):
    settings = config.load(repo)
    seen = []
    real = subprocess.Popen

    def spy(command, *args, **kwargs):
        seen.append(command)
        return real(command, *args, **kwargs)

    monkeypatch.setattr(jobs.subprocess, "Popen", spy)
    meta = jobs.start(settings, "dash-p", "test", [sys.executable, "-c", "import time; time.sleep(60)"], cwd=repo)
    try:
        [command] = seen
        assert command[:5] == [sys.executable, "-P", "-E", "-m", "agent_harness.jobs"]
        assert meta["process_start"] and meta["process_start"] == jobs.quarantine.process_start(meta["pid"])
    finally:
        jobs.cancel(settings, "dash-p")


@pytest.mark.outside_sandbox("the start time of another process")
def test_jobs_run_record_exit_codes_and_cancel(repo):
    settings = config.load(repo)
    jobs.start(settings, "j1", "test", [sys.executable, "-c", "print('hello'); raise SystemExit(3)"], cwd=repo)
    assert wait_for(lambda: jobs.status(settings, "j1")["state"] == "finished")
    done = jobs.status(settings, "j1")
    assert done["exit_code"] == 3 and "hello" in done["log_tail"]
    jobs.start(settings, "j2", "test", [sys.executable, "-c", "import time; time.sleep(60)"], cwd=repo)
    assert jobs.status(settings, "j2")["state"] == "running" and [j["id"] for j in jobs.running(settings)] == ["j2"]
    assert jobs.cancel(settings, "j2")
    assert wait_for(lambda: jobs.status(settings, "j2")["state"] != "running")
    assert jobs.running(settings) == [] and not jobs.cancel(settings, "j2")
    report = call("harness_run", repo=str(repo), run_id="j1")["content"][0]["text"]
    assert "job: finished (exit 3)" in report and "hello" in report


@pytest.mark.parametrize("run_id", ["../../wt/x/evil", ".", "..", "x" * 101])
def test_job_and_mcp_paths_require_a_valid_id(settings, monkeypatch, run_id):
    monkeypatch.setattr(jobs, "jobs_dir", lambda *_: pytest.fail("looked up job paths with an invalid id"))
    for operation in (jobs.status, jobs.cancel):
        with pytest.raises(ValueError, match="invalid run id"):
            operation(settings, run_id)
    for name in ("harness_run", "harness_cancel"):
        result = call(name, repo=str(settings.root), run_id=run_id)
        assert result["isError"] and "invalid run id" in result["content"][0]["text"]


def test_job_metadata_symlinks_are_refused(settings, monkeypatch, tmp_path):
    metadata = tmp_path / "job.json"
    metadata.write_text(json.dumps({"id": "linked", "pid": 123, "kind": "do", "process_start": "start"}))
    (jobs.jobs_dir(settings) / "linked.json").symlink_to(metadata)
    monkeypatch.setattr(jobs.quarantine, "process_start", lambda pid: "start")
    monkeypatch.setattr(jobs.os, "killpg", lambda *_: pytest.fail("signalled a symlinked job"))
    assert jobs.status(settings, "linked") is None
    assert not jobs.cancel(settings, "linked")
