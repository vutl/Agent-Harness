import json
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_orchestrate_sandbox import audit
from test_serve import chat_service, remote, remote_sha, service  # noqa: F401

from agent_harness import cli, pipeline, serve, testbox
from agent_harness.core import hostexec, sandbox
from conftest import git


def forbidden(*args, **kwargs):
    pytest.fail("unexpected host test or extra batch")


@pytest.fixture(params=["ci_fix", "ship"])
def queued(request):
    if request.param == "ci_fix":
        svc = request.getfixturevalue("service")
        assert svc.poll_github() == 1
    else:
        svc = request.getfixturevalue("chat_service")
        svc.settings.data["tests"] = {"command": "test -f feature.txt"}
        serve.send(svc.settings, "feature", "shipping")
        assert svc.tick()
        serve.request_ship(svc.settings, "shipping")
    return svc, request.param


@pytest.mark.parametrize("status,code", [("passed", 0), ("failed", 1), ("blocked", 127)])
def test_sandbox_result_in_approval(queued, remote, monkeypatch, stand_in_sandbox, status, code):  # noqa: F811
    svc, phase = queued
    if code:
        svc.settings.data["tests"] = {"command": f"exit {code}"}
    elif phase == "ci_fix":
        svc.settings.data["tests"] = {"command": "test -f app.py"}
    monkeypatch.setattr(hostexec, "permission", forbidden)
    monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(run=forbidden))
    before = remote_sha(remote)
    assert svc.tick()
    [approval] = svc.store.approvals()
    detail = approval["detail"]
    assert detail["tests_status"] == status and detail["tests_passed"] == (status == "passed")
    assert f"tests: {status}" in detail["summary"]
    if phase == "ci_fix":
        assert approval["action"] == "push" and remote_sha(remote) == before
    else:
        assert approval["action"] == "ship" and f"tests: {status}" in detail["body"]
        assert git(remote, "branch", "--list", detail["branch"]) == "" and not svc.created
    [record] = audit(svc.settings.state_dir / "runs" / detail["run"])
    assert record["phase"] == phase and record["backend"] == "stand-in"
    assert record["status"] == "completed" and record["exit_code"] == code


def test_the_ci_fix_offered_is_the_one_before_its_tests(service, monkeypatch, stand_in_sandbox):  # noqa: F811
    token = "ghp_" + "a1B2" * 9
    fixer = service.fixer

    def fix(worktree, task):
        (worktree / token).write_text("x")
        return fixer(worktree, task)

    monkeypatch.setattr(service, "fixer", fix)
    service.settings.data["tests"] = {"command": "echo 'VALUE = 3' > app.py; echo planted > planted.txt"}
    assert service.poll_github() == 1 and service.tick()
    [approval] = service.store.approvals()
    detail = approval["detail"]
    assert detail["tests_passed"] and "app.py" in detail["summary"] and token not in json.dumps(approval)
    assert git(service.root, "show", f"{detail['commit']}:app.py") == "VALUE = 2"
    assert git(service.root, "rev-parse", detail["branch"]) == detail["commit"]
    assert git(service.root, "ls-tree", "--name-only", detail["commit"], "planted.txt") == ""


def test_refused_files_are_named_without_secrets(queued, monkeypatch, stand_in_sandbox):
    svc, phase = queued
    token = "ghp_" + "a1B2" * 9
    svc.settings.data["safety"]["protect_extra"] = [f"{token}.txt"]
    if phase == "ci_fix":
        fixer = svc.fixer

        def fix(worktree, task):
            (worktree / f"{token}.txt").write_text("x")
            return f"{fixer(worktree, task)} {token}"

        monkeypatch.setattr(svc, "fixer", fix)
    else:
        (Path(svc.sessions.load("shipping")[1]["worktree"]) / f"{token}.txt").write_text("x")
    assert svc.tick()
    [approval] = svc.store.approvals()
    detail = approval["detail"]
    assert "Not staged: " in detail["body" if phase == "ship" else "summary"]
    assert token not in json.dumps(approval)
    assert token not in git(svc.root, "show", "--stat", detail["commit"])


def test_sigterm_while_the_wake_lock_is_held(service):  # noqa: F811
    with service._stop_on_sigterm() as stopped, service.wake._cond:
        assert not stopped()
        signal.raise_signal(signal.SIGTERM)
        assert stopped()


@pytest.mark.parametrize("once", [False, True])
def test_sigterm_finishes_only_the_current_batch(service, monkeypatch, capsys, once):  # noqa: F811
    finished = []
    finish = service.store.finish

    def record_finish(events, result):
        finish(events, result)
        finished.append(events[0].kind)

    def cancel(settings, tree, command, *, cancel, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        assert cancel.is_set()
        return sandbox.ExecResult("cancelled", backend="stand-in", admitted=True)

    monkeypatch.setattr(testbox, "run", cancel)
    monkeypatch.setattr(service.store, "finish", record_finish)
    assert service.poll_github() == 1
    serve.send(service.settings, "next", "later")
    monkeypatch.setattr(service, "on_message", forbidden)
    previous = signal.signal(signal.SIGTERM, forbidden)
    try:
        if once:
            monkeypatch.setattr(serve, "Service", lambda settings: service)
            args = SimpleNamespace(install=False, web=False, once=True, no_github=True)
            assert cli.cmd_serve(args, service.settings) == 0
            assert capsys.readouterr().out.endswith("0 new GitHub event(s); 1 batch(es) handled\n")
        else:
            service.run_forever(github=False)
        assert signal.getsignal(signal.SIGTERM) is forbidden
    finally:
        signal.signal(signal.SIGTERM, previous)

    [approval] = service.store.approvals()
    detail = approval["detail"]
    assert "tests: blocked — cancelled" in detail["summary"]
    run = pipeline.load_run(service.settings, detail["run"])
    assert run["tests_status"] == "blocked" and run["tests_summary"] == "cancelled"
    assert finished == ["ci_failed"]
    monkeypatch.setattr(service, "on_message", lambda events: "handled")
    assert service.run_once() == (0, 1)
    assert finished == ["ci_failed", "message"] and len(service.fixes) == 1


def test_quarantine_finishes_the_event_without_more_git(queued, remote, monkeypatch, git_spy):  # noqa: F811
    svc, _ = queued
    trees = []
    handled = []

    def quarantine(settings, tree, command, **kwargs):
        trees.append(tree)
        git_spy.calls.clear()
        return sandbox.ExecResult("blocked", reason="cleanup unconfirmed", quarantined=True, admitted=True)

    monkeypatch.setattr(testbox, "run", quarantine)
    monkeypatch.setattr(svc, "on_message", lambda events: handled.append(events[0].session))
    before = remote_sha(remote)
    assert svc.tick()
    [tree] = trees
    assert tree.is_dir() and not git_spy.calls
    assert not svc.store.approvals() and remote_sha(remote) == before
    [note] = [n for n in svc.store.notifications() if n["title"] == "Blocked: test processes may still run"]
    assert "cleanup unconfirmed" in note["body"] and "ah quarantine" in note["body"]
    serve.send(svc.settings, "next", "later")
    assert svc.tick() and handled == ["later"]
    assert not svc.tick()
