"""ah serve end to end, with a real git remote and a scripted `gh`.

Phase 2 is done when a failing CI run on a PR leads, with no command typed, to a fix pushed after
one approval, and an idle service makes no model calls.
"""

import json
import subprocess

import pytest

from agent_harness import serve, ship
from agent_harness.core.providers import Reply, ToolCall, Usage
from conftest import git


@pytest.fixture
def remote(repo, tmp_path):
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", str(bare))
    git(repo, "remote", "add", "origin", str(bare))
    (repo / "app.py").write_text("VALUE = 1\n")
    git(repo, "commit", "-q", "-am", "value")
    git(repo, "push", "-q", "origin", "main")
    git(repo, "checkout", "-q", "-b", "feature")
    (repo / "notes.txt").write_text("feature work\n")
    git(repo, "add", "notes.txt")
    git(repo, "commit", "-q", "-m", "feature")
    git(repo, "push", "-q", "origin", "feature")
    git(repo, "checkout", "-q", "main")
    return bare


def remote_sha(bare, branch="feature"):
    return git(bare, "rev-parse", branch)


class FakeGh:
    """`gh pr list` reports PR #7 on `feature` with failed checks; run logs say what failed."""

    def __init__(self, bare):
        self.bare, self.calls = bare, []

    def __call__(self, *args, cwd=None, check=True, timeout=600):
        self.calls.append(args)
        if args[:2] == ("pr", "list"):
            out = json.dumps([{"number": 7, "headRefName": "feature", "headRefOid": remote_sha(self.bare),
                               "isCrossRepository": False, "title": "Feature",
                               "statusCheckRollup": [{"name": "tests", "status": "COMPLETED",
                                                      "conclusion": "FAILURE"}]}])
        elif args[:2] == ("run", "list"):
            out = json.dumps([{"databaseId": 1, "conclusion": "failure"}])
        elif args[:2] == ("run", "view"):
            out = "AssertionError: VALUE should be 2"
        else:
            out = ""
        return subprocess.CompletedProcess(args, 0, out, "")


class NoModel:
    def __call__(self):
        raise AssertionError("the service called a model")


@pytest.fixture
def service(settings, remote, monkeypatch):
    fake = FakeGh(remote)
    monkeypatch.setattr(ship, "gh", fake)
    settings.data["tests"] = {"command": "python -c \"import app; assert app.VALUE == 2\""}
    fixes = []

    def fixer(worktree, task):
        fixes.append(task)
        (worktree / "app.py").write_text("VALUE = 2\n")
        return "VALUE must be 2: the test expects it."

    svc = serve.Service(settings, gh=fake, fixer=fixer, provider_factory=NoModel(), desktop=None, log=lambda _: None)
    svc.fixes = fixes
    return svc


def test_failed_ci_is_fixed_and_pushed_after_one_approval(service, remote):
    before = remote_sha(remote)
    assert service.poll_github() == 1
    assert service.poll_github() == 0                     # the same failure is one event
    assert service.tick()                                 # fix, test, commit, ask
    assert "AssertionError: VALUE should be 2" in service.fixes[0]
    assert remote_sha(remote) == before                   # nothing pushed without approval
    [approval] = service.store.approvals()
    assert approval["action"] == "push" and "PR #7" in approval["title"]
    assert "Tests: pass" in approval["detail"]["summary"] and "app.py" in approval["detail"]["summary"]
    assert service.store.decide(approval["id"], True)     # the one approval (ah approve)
    assert service.tick()
    after = remote_sha(remote)
    assert after != before and git(remote, "show", f"{after}:app.py") == "VALUE = 2"
    assert git(remote, "rev-parse", f"{after}^") == before  # a new commit on top, no force push
    outcomes = [n["title"] for n in service.store.notifications()]
    assert any("CI fix pushed" in title for title in outcomes)
    assert not service.tick()                             # idle: nothing to do, no model


def test_denied_fix_is_discarded(service, remote):
    before = remote_sha(remote)
    service.poll_github()
    service.tick()
    approval = service.store.approvals()[0]
    service.store.decide(approval["id"], False, "not like this")
    service.tick()
    assert remote_sha(remote) == before
    assert not (service.settings.state_dir / "wt").exists() or not any((service.settings.state_dir / "wt").iterdir())


def test_branch_moved_while_waiting_is_not_overwritten(service, remote, repo):
    service.poll_github()
    service.tick()
    git(repo, "fetch", "-q", "origin")
    git(repo, "checkout", "-q", "feature")
    git(repo, "reset", "-q", "--hard", "origin/feature")
    (repo / "other.txt").write_text("teammate\n")
    git(repo, "add", "other.txt")
    git(repo, "commit", "-q", "-m", "teammate")
    git(repo, "push", "-q", "origin", "feature")
    moved = remote_sha(remote)
    service.store.decide(service.store.approvals()[0]["id"], True)
    service.tick()
    assert remote_sha(remote) == moved
    assert any("meanwhile" in n["title"] for n in service.store.notifications())


def test_idle_service_makes_no_model_calls(service, remote, monkeypatch):
    monkeypatch.setattr(service, "gh", lambda *a, **k: subprocess.CompletedProcess(a, 0, "[]", ""))
    for _ in range(5):
        assert service.poll_github() == 0
        assert not service.tick()


class Scripted:
    def __init__(self):
        self.systems, self.turn = [], 0

    def complete(self, *, model, system, messages, tools, max_tokens, role=None, session=None):
        self.systems.append(system)
        self.turn += 1
        if self.turn == 1:
            step = ToolCall("b1", "bash", {"command": "echo approved-step"})
            return Reply("checking", [step], Usage(), "tool_use", "m")
        return Reply("All done: the step ran.", [], Usage(), "end", "m")


def test_chat_session_pauses_for_approval_and_resumes(settings, monkeypatch):
    settings.data["chat"] = {"permissions": {"bash(echo approved*)": "ask"}}
    provider = Scripted()
    svc = serve.Service(settings, provider_factory=lambda: (provider, "m"), desktop=None, log=lambda _: None,
                        gh=lambda *a, **k: subprocess.CompletedProcess(a, 0, "[]", ""))
    svc.memory.write("deploy-rule", "Deploys go through staging", "Always deploy to staging first.")
    session, _ = serve.send(settings, "run the step", "chat-1")
    assert svc.tick()
    [approval] = svc.store.approvals()
    assert approval["action"] == "tool" and "echo approved-step" in approval["title"]
    assert "deploy-rule — Deploys go through staging" in provider.systems[0]       # memory index in the prompt
    serve.send(settings, "also, hurry", "chat-1")                                  # arrives while waiting
    assert svc.tick() and provider.turn == 1                                        # waits, no model call
    svc.store.decide(approval["id"], True)
    while svc.tick():
        pass
    replies = [n for n in svc.store.notifications() if n["kind"] == "reply"]
    assert replies and "All done" in replies[0]["body"]
    messages, state = svc.sessions.load("chat-1")
    tool = [m for m in messages if m.role == "tool"][0]
    assert "approved-step" in tool.content and not tool.is_error and "waiting" not in state


def test_timer_message_reaches_its_session(settings):
    store = serve.store_for(settings)
    store.schedule("standup", "message", {"text": "summarise yesterday"}, at=0, session="timer-standup")
    assert store.fire_due() == 1
    event = store.claim("w")[0]
    assert event.kind == "message" and event.session == "timer-standup"


def test_durations_and_launch_agent(settings):
    assert serve.parse_duration("30m") == 1800 and serve.parse_duration("1d") == 86400
    with pytest.raises(ValueError):
        serve.parse_duration("soon")
    path, plist = serve.launch_agent(settings)
    assert path.endswith(".plist") and "<string>serve</string>" in plist and str(settings.root) in plist
