import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import config, gitops
from agent_harness.core import hostexec


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "harness-home"
    monkeypatch.setenv("AGENT_HARNESS_HOME", str(home))
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    return home


@pytest.fixture(autouse=True)
def host_tests_opt_in(request, monkeypatch):
    """Stands in for the user-layer ``[projects."<id>".tests] unsandboxed = true`` opt-in. Only ``opt_in`` is
    patched: ``foreground`` is the real one, so a test command runs only where production would run it (inside
    ``hostexec.foreground_run()`` with a terminal) and is ``blocked`` everywhere else (serve, orchestrate, threads,
    MCP jobs). A test that needs the foreground context uses the explicit ``foreground`` fixture below (or enters
    ``foreground_run()`` itself with ``tty_available`` patched). Tests of the gate itself (the ``host_gate`` marker)
    use the real rules throughout."""
    if request.node.get_closest_marker("host_gate") is None:
        monkeypatch.setattr(hostexec, "opt_in", lambda settings: True)
        # The opt-in is also bound to one command (``opt_in_command_refusal``); the stand-in covers whatever command a
        # mechanics test uses. The binding itself is tested in test_host_gate.py with the real rules.
        monkeypatch.setattr(hostexec, "opt_in_command_refusal", lambda settings, command, *, record=True: "")


@pytest.fixture
def tty(monkeypatch):
    """A person at the terminal: ``tty_available`` is true (no real terminal is opened)."""
    monkeypatch.setattr(hostexec, "tty_available", lambda: True)


@pytest.fixture
def foreground(tty):
    """The calling test runs as a foreground ``ah do`` would (``foreground_run`` on this thread, a terminal present),
    so the opt-in is honoured and a test command runs. A stand-in for the real thing in tests of mechanics that
    production runs only in a foreground ``ah do`` (or, for orchestrate, once the S3 sandbox exists); what is
    blocked elsewhere is asserted in ``test_host_gate.py`` and wherever a test checks ``blocked`` itself."""
    with hostexec.foreground_run():
        yield


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "user.name", "Test")
    git(root, "config", "commit.gpgsign", "false")
    (root / "app.py").write_text("print('hi')\n")
    (root / ".gitignore").write_text("/data\n")
    git(root, "add", "app.py", ".gitignore")
    git(root, "commit", "-q", "-m", "init")
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def settings(repo):
    return config.load(repo)


def make_run(settings, name, **extra):
    worktree, base, branch = gitops.create_worktree(settings, name)
    run_dir = settings.state_dir / "runs" / name
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({
        "id": name, "worktree": str(worktree), "base": base, "branch": branch, **extra,
    }))
    return worktree, branch


def commit(worktree, filename):
    (worktree / filename).write_text(f"content of {filename}\n")
    git(worktree, "add", "--", filename)
    git(worktree, "commit", "-q", "-m", f"add {filename}")


@pytest.fixture
def git_spy(monkeypatch):
    calls = []
    failures = []

    def args(argv):
        offset = 1
        while argv[offset:offset + 1] == ["-c"]:
            offset += 2
        return tuple(argv[offset:])

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[0] == "git" and any(args(argv)[:len(prefix)] == prefix for prefix in failures):
            if kwargs.get("check"):
                raise subprocess.CalledProcessError(128, argv, output="", stderr="fatal: injected")
            return subprocess.CompletedProcess(argv, 128, "", "fatal: injected")
        return subprocess.run(argv, **kwargs)

    def ran(*prefix):
        return any(argv[0] == "git" and args(argv)[:len(prefix)] == prefix for argv in calls)

    # Isolate gitops from subprocess users in test setup and other harness modules.
    monkeypatch.setattr(gitops, "subprocess", SimpleNamespace(
        run=run, CalledProcessError=subprocess.CalledProcessError,
    ))
    return SimpleNamespace(calls=calls, args=args, fail=lambda *prefix: failures.append(prefix), ran=ran)


__all__ = ["git", "os", "Path"]
