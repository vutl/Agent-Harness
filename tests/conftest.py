import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import config, gitops, testbox
from agent_harness.core import hostexec, sandbox

# Where tests/own_suite.py reads what became of each test. Absolute now, because tests change the directory.
RESULTS = os.path.abspath(os.environ["AH_TEST_RESULTS"]) if os.environ.get("AH_TEST_RESULTS") else None

if os.environ.get("AH_TEST_IN_SANDBOX"):
    # Apple's /usr/bin/git only starts Xcode's, which it does not find there with the bare environment it is given.
    gitops._HOST_GIT = shutil.which("git")


def record_result(*line):
    if RESULTS:
        with open(RESULTS, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")


def pytest_collection_finish(session):
    for item in session.items:
        record_result(item.nodeid, "collected", item.get_closest_marker("outside_sandbox") is not None)


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":
        errors = [line[1:].strip() for line in report.longreprtext.splitlines() if line.startswith("E ")]
        record_result(report.nodeid, report.outcome, " ".join(errors)[:300])


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def use_account_home(monkeypatch, home):
    """``home`` is the home directory of the account and of HOME: the sandbox keeps its execution records there."""
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(testbox, "pwd", SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_dir=str(home))))


@pytest.fixture(autouse=True)
def account_home(tmp_path_factory, monkeypatch):
    """No test reads or writes the real home, nor depends on the git identity in it."""
    home = tmp_path_factory.mktemp("account").resolve()
    (home / ".gitconfig").write_text("[user]\n\tname = Test\n\temail = test@example.com\n")
    use_account_home(monkeypatch, home)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch, account_home):
    home = tmp_path / "harness-home"
    monkeypatch.setenv("AGENT_HARNESS_HOME", str(home))
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    return home


@pytest.fixture(autouse=True)
def fresh_git_trust():
    """Each test starts with no trusted repository (``gitops.trust_repository`` runs again when it loads its
    settings), so the registry does not grow with every tmp repository of the session."""
    gitops._TRUSTED.clear()
    gitops._EXTERNAL.clear()
    yield
    gitops._TRUSTED.clear()
    gitops._EXTERNAL.clear()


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
    so the opt-in is honoured and a test command runs. Tests of the gate itself live in ``test_host_gate.py``."""
    with hostexec.foreground_run():
        yield


@pytest.fixture
def no_sandbox(monkeypatch):
    monkeypatch.setattr(sandbox, "_backend", lambda: None)


@pytest.fixture
def stand_in_sandbox(monkeypatch):
    def run(settings, worktree, command, *, execution_id=None, cancel=None, log=None):
        if cancel is not None and cancel.is_set():
            return sandbox.ExecResult("cancelled", backend="stand-in")
        try:
            result = subprocess.run(command, shell=True, cwd=worktree, capture_output=True,
                                    env=hostexec.scrubbed_env(), timeout=config.tests_timeout(settings))
        except subprocess.TimeoutExpired:
            return sandbox.ExecResult("timeout", backend="stand-in", admitted=True)
        output = result.stdout + result.stderr
        return sandbox.ExecResult("completed", result.returncode, output, backend="stand-in", admitted=True,
                                  bytes_seen=len(output))

    monkeypatch.setattr(testbox, "run", run)
    monkeypatch.setattr(testbox, "preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: "")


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


TAMPER_MODES = ("pointer", "directory", "symlink")


def tamper_git_dir(worktree, sentinel, mode="pointer"):
    """What a worker that may write ``worktree`` can do to its ``.git``, aimed at a git directory of its own.

    ``pointer`` rewrites the ``gitdir:`` file to ``<worktree>/.x``, ``directory`` replaces ``.git`` with a whole
    repository, ``symlink`` makes it a link to one. The crafted configuration runs a script from a clean filter, a diff
    driver, a textconv, ``core.sshCommand`` and an ``include``/``includeIf``; the script only appends a line to
    ``sentinel`` (a file in the test's tmp directory), so "the attacker's command ran" is "``sentinel`` exists".
    Returns the crafted git directory."""
    worktree, sentinel = Path(worktree), Path(sentinel)
    script = sentinel.parent / f"{sentinel.name}.sh"
    script.write_text(f"#!/bin/sh\necho ran >> {shlex.quote(str(sentinel))}\n"
                      'if [ "$#" -eq 0 ]; then cat; elif [ "$#" -eq 1 ]; then cat "$1"; fi\n')
    script.chmod(0o755)
    extra = sentinel.parent / f"{sentinel.name}.include"
    extra.write_text(f"[crafted]\n\tmarker = included\n[core]\n\tsshCommand = {script}\n")
    crafted = (f"[core]\n\tbare = false\n\tsshCommand = {script}\n"
               f"[filter \"a\"]\n\tclean = {script}\n\tsmudge = cat\n"
               f"[diff \"d\"]\n\tcommand = {script}\n\ttextconv = {script}\n"
               f"[include]\n\tpath = {extra}\n"
               f"[includeIf \"gitdir:/\"]\n\tpath = {extra}\n")
    (worktree / ".gitattributes").write_text("* filter=a diff=d\n")
    dotgit = worktree / ".git"
    if mode == "directory":
        dotgit.unlink()
        subprocess.run(["git", "init", "-q", str(worktree)], check=True, capture_output=True)
        evil = dotgit
    else:
        evil = worktree / ".x" if mode == "pointer" else sentinel.parent / f"{sentinel.name}.evil.git"
        subprocess.run(["git", "init", "-q", "--bare", str(evil)], check=True, capture_output=True)
        dotgit.unlink()
        if mode == "pointer":
            dotgit.write_text(f"gitdir: {evil}\n")
        else:
            os.symlink(evil, dotgit)
    with (evil / "config").open("a", encoding="utf-8") as handle:
        handle.write(crafted)
    return evil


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
