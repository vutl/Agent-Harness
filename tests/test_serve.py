"""ah serve end to end, with a real git remote and a scripted `gh`.

Phase 2 is done when a failing CI run on a PR leads, with no command typed, to a fix pushed after
one approval, and an idle service makes no model calls.
"""

import json
import subprocess
from pathlib import Path

import pytest

from agent_harness import gitops, pipeline, serve, ship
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
    # The service never runs host tests (only a foreground `ah do` does): the real outcome is `blocked`.
    assert "tests: blocked" in approval["detail"]["summary"] and "app.py" in approval["detail"]["summary"]
    assert approval["detail"]["tests_status"] == "blocked" and approval["detail"]["tests_passed"] is False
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


def test_ci_event_retry_reuses_run_after_failed_worktree_creation(service, remote, monkeypatch):
    assert service.poll_github() == 1
    event = service.store.claim("test-worker")
    create = gitops.create_worktree
    attempts = []

    def fail_once(settings, run_id, **kwargs):
        attempts.append(run_id)
        if len(attempts) == 1:
            raise gitops.GitError("worktree creation interrupted")
        return create(settings, run_id, **kwargs)

    monkeypatch.setattr(gitops, "create_worktree", fail_once)
    with pytest.raises(gitops.GitError, match="interrupted"):
        service.on_ci_failed(event)
    run_id = f"serve-ci-7-{remote_sha(remote)[:8]}"
    run_dir = service.settings.state_dir / "runs" / run_id
    (run_dir / "existing.txt").write_text("existing work")
    assert service.on_ci_failed(event).startswith("asked approval")
    assert attempts == [run_id, run_id]
    assert (run_dir / "existing.txt").read_text() == "existing work"
    assert service.store.approvals()[0]["detail"]["run"] == run_id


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
    # A shell command asked about in a serve chat is approved only from a terminal (`ah approve`: human=True).
    assert not svc.store.decide(approval["id"], True) and svc.store.approval(approval["id"])["status"] == "pending"
    assert approval["detail"]["tool"] == "bash"
    assert svc.store.decide(approval["id"], True, human=True)
    while svc.tick():
        pass
    replies = [n for n in svc.store.notifications() if n["kind"] == "reply"]
    assert replies and "All done" in replies[0]["body"]
    messages, state = svc.sessions.load("chat-1")
    tool = [m for m in messages if m.role == "tool"][0]
    assert "approved-step" in tool.content and not tool.is_error and "waiting" not in state


class Turns:
    """A provider that replays its replies in order, across turns and runs."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, *, model, system, messages, tools, max_tokens, role=None, session=None):
        return self.replies.pop(0)


def tool_reply(text, call_id, name, **arguments):
    return Reply(text, [ToolCall(call_id, name, arguments)], Usage(), "tool_use", "m")


def done_reply(text="done"):
    return Reply(text, [], Usage(), "end", "m")


def chat_with(settings, provider):
    return serve.Service(settings, provider_factory=lambda: (provider, "m"), desktop=None, log=lambda _: None,
                         gh=lambda *a, **k: subprocess.CompletedProcess(a, 0, "[]", ""))


def drain(svc):
    while svc.tick():
        pass


def bash_results(messages):
    """The session's bash tool results."""
    return [m for m in messages if m.role == "tool" and m.tool_name == "bash"]


def test_serve_chat_denies_pytest_and_creates_no_approval(settings):
    """Nobody is at a terminal in ``ah serve``: a test runner is denied outright (not asked about), from the first
    call and with no edit needed. No approval row is created, so nothing waits for an answer.
    (Replaces ``test_fresh_serve_chat_asks_before_running_pytest``, which asserted the old ask.)"""
    svc = chat_with(settings, Turns(tool_reply("testing", "b1", "bash", command="pytest -q"), done_reply()))
    serve.send(settings, "run the tests", "chat-fresh")
    drain(svc)
    assert svc.store.approvals(None) == []
    messages, state = svc.sessions.load("chat-fresh")
    [result] = bash_results(messages)
    assert result.is_error and result.content.startswith("denied by policy: bash pytest -q")
    assert "waiting" not in state


@pytest.mark.parametrize("command", [
    "python -c 'print(1)'", "python3 script.py", "/usr/bin/python3.12 -m pytest", "uv run pytest", "uv run python x.py",
    "node build.js", "npm test", "npm run build", "npx tsc", "yarn test", "pnpm exec x", "sh -c 'echo hi'",
    "bash -c 'echo hi'", "zsh -c 'echo hi'", "bash run.sh", "go test ./...", "go run .", "cargo test",
    "cargo run", "make test", "ruby x.rb", "perl -e 1", "php x.php", "deno run x.ts", "bun run x", "pytest",
    "python -m pytest -q", "env python x.py", "timeout 5 python x.py", "nohup node x.js", "git status && make"])
def test_serve_chat_denies_interpreters_script_runners_and_test_runners(settings, command):
    # Even a user rule that allows every command cannot override it: nobody is there to vouch for the code.
    settings.data["chat"] = {"permissions": {"bash": "allow"}}
    svc = chat_with(settings, Turns(tool_reply("running", "b1", "bash", command=command), done_reply()))
    serve.send(settings, "go", "chat-runner")
    drain(svc)
    assert svc.store.approvals(None) == []
    messages, _state = svc.sessions.load("chat-runner")
    [result] = bash_results(messages)
    assert result.is_error and result.content.startswith("denied by policy: bash")


def test_serve_chat_keeps_reading_commands_and_asks_for_other_shell_commands(settings):
    """Control: reading commands still run unasked, and a command that is not a runner asks, as before."""
    svc = chat_with(settings, Turns(tool_reply("looking", "b1", "bash", command="git status"),
                                    tool_reply("poking", "b2", "bash", command="touch marker.txt"), done_reply()))
    serve.send(settings, "look around", "chat-ordinary")
    drain(svc)
    [approval] = svc.store.approvals()
    assert approval["action"] == "tool" and approval["detail"]["tool"] == "bash"
    assert "touch marker.txt" in approval["title"]
    messages, state = svc.sessions.load("chat-ordinary")
    [ran] = bash_results(messages)
    assert not ran.is_error and state["waiting"] == approval["id"]


def test_serve_chat_bash_approval_is_terminal_only(settings):
    """An ``ask`` bash command in a serve chat can be approved only with ``human=True`` (``ah approve``); a decline
    needs no terminal. A non-bash approval (a file write) is unchanged."""
    settings.data["chat"] = {"permissions": {"write": "ask"}}
    svc = chat_with(settings, Turns(tool_reply("poking", "b1", "bash", command="touch marker.txt"),
                                    tool_reply("adding", "w1", "write", path="f.txt", content="x\n"), done_reply()))
    serve.send(settings, "do both", "chat-terminal")
    drain(svc)
    [bash_approval] = svc.store.approvals()
    assert not svc.store.decide(bash_approval["id"], True)
    assert not svc.store.decide(bash_approval["id"], True, "", human=False)
    assert svc.store.approval(bash_approval["id"])["status"] == "pending"
    assert svc.store.decide(bash_approval["id"], True, human=True)
    drain(svc)
    [write_approval] = svc.store.approvals()
    assert write_approval["detail"]["tool"] == "write"
    assert svc.store.decide(write_approval["id"], True)                 # no terminal needed for a file edit
    drain(svc)
    declined = svc.store.request_approval("chat-terminal", "tool", "bash: x", {"call_id": "c", "tool": "bash"})
    assert svc.store.decide(declined, False)                             # declining is always possible


def test_serve_chat_remembers_edits_across_turns(settings):
    """The ``edited`` flag is saved with the session, so a new run (turn 2) cannot forget it. The runner in the
    second turn is denied (a serve chat never runs one), edited or not."""
    allow = {"write": "allow", "bash(pytest)": "allow", "bash(pytest *)": "allow"}
    settings.data["chat"] = {"permissions": allow}
    provider = Turns(tool_reply("adding", "w1", "write", path="feature.txt", content="x = 1\n"), done_reply("added"),
                     tool_reply("testing", "b1", "bash", command="pytest -q"), done_reply("tested"))
    svc = chat_with(settings, provider)
    serve.send(settings, "add a feature", "chat-edit")
    drain(svc)
    _messages, state = svc.sessions.load("chat-edit")
    assert state["edited"] is True and not svc.store.approvals()
    serve.send(settings, "now run the tests", "chat-edit")
    drain(svc)
    assert svc.store.approvals(None) == []                              # denied, not asked
    messages, state = svc.sessions.load("chat-edit")
    assert state["edited"] is True and "waiting" not in state
    [result] = bash_results(messages)
    assert result.is_error and "denied by policy" in result.content    # pytest has not run


def test_serve_chat_without_an_edit_still_denies_an_allowed_runner(settings):
    """Control for the test above: the same user rule, no earlier edit: still denied."""
    settings.data["chat"] = {"permissions": {"bash(pytest)": "allow", "bash(pytest *)": "allow"}}
    svc = chat_with(settings, Turns(tool_reply("checking", "b1", "bash", command="pytest --version"),
                                    done_reply("ran it")))
    serve.send(settings, "which pytest?", "chat-clean")
    drain(svc)
    messages, state = svc.sessions.load("chat-clean")
    assert not svc.store.approvals(None) and state["edited"] is False
    [result] = bash_results(messages)
    assert result.is_error and result.content.startswith("denied by policy")


def test_edited_survives_an_approval_resume(settings):
    """The flag also survives the pause for an approval and the resume that follows it; the runner that comes
    next is denied rather than asked about."""
    settings.data["chat"] = {"permissions": {"write": "ask", "bash(pytest)": "allow", "bash(pytest *)": "allow"}}
    provider = Turns(tool_reply("adding", "w1", "write", path="feature.txt", content="x = 1\n"),
                     tool_reply("testing", "b1", "bash", command="pytest -q"), done_reply())
    svc = chat_with(settings, provider)
    serve.send(settings, "add a feature and test it", "chat-resume")
    drain(svc)
    [approval] = svc.store.approvals()
    assert approval["action"] == "tool" and approval["title"].startswith("write")
    assert svc.store.decide(approval["id"], True)
    drain(svc)
    assert svc.store.approvals() == []                     # the write ran; the runner was denied, nothing to answer
    messages, state = svc.sessions.load("chat-resume")
    assert state["edited"] is True and "waiting" not in state
    [result] = bash_results(messages)
    assert result.is_error and "denied by policy" in result.content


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
    # `python -P`: the agent runs with the repository as its working directory, which must stay off sys.path
    assert "<string>-P</string><string>-m</string><string>agent_harness.cli</string><string>serve</string>" in plist
    assert plist.index("<string>-P</string>") < plist.index("<string>-m</string>")


class Editor:
    """A provider whose agent writes a file, then answers."""

    def __init__(self, path="feature.txt", text="new behaviour\n"):
        self.turn, self.path, self.text = 0, path, text

    def complete(self, *, model, system, messages, tools, max_tokens, role=None, session=None):
        self.turn += 1
        if self.turn == 1:
            return Reply("adding it", [ToolCall("w1", "write", {"path": self.path, "content": self.text})], Usage(),
                         "tool_use", "m")
        return Reply("Added feature.txt with the new behaviour.", [], Usage(), "end", "m")


@pytest.fixture
def chat_service(settings, remote, monkeypatch):
    fake = FakeGh(remote)
    created = []

    def gh(*args, cwd=None, check=True, timeout=600):
        if args[:2] == ("pr", "create"):
            created.append(args)
            return subprocess.CompletedProcess(args, 0, "https://github.com/o/r/pull/9\n", "")
        if args[:2] == ("pr", "list"):
            return subprocess.CompletedProcess(args, 0, "[]", "")
        return fake(*args, cwd=cwd, check=check, timeout=timeout)
    monkeypatch.setattr(ship, "gh", gh)
    settings.data["chat"] = {"permissions": {"write": "allow"}}
    provider = Editor()
    svc = serve.Service(settings, provider_factory=lambda: (provider, "m"), desktop=None, log=lambda _: None,
                        gh=lambda *a, **k: subprocess.CompletedProcess(a, 0, "[]", ""))
    svc.created = created
    return svc


def test_chat_works_in_its_own_worktree_and_ships_a_pr_after_one_approval(chat_service, remote, repo):
    svc = chat_service
    serve.send(svc.settings, "add the new behaviour", "web-1")
    while svc.tick():
        pass
    assert not (repo / "feature.txt").exists()                    # the user's checkout is untouched
    _messages, state = svc.sessions.load("web-1")
    worktree = Path(state["worktree"])
    assert (worktree / "feature.txt").read_text() == "new behaviour\n"
    assert "+new behaviour" in svc.session_diff("web-1")
    serve.request_ship(svc.settings, "web-1")
    svc.tick()
    [approval] = svc.store.approvals()
    assert approval["action"] == "ship" and approval["title"] == "Open a PR: add the new behaviour"
    assert "feature.txt" in approval["detail"]["summary"]
    assert git(remote, "branch", "--list", state["branch"]) == ""   # nothing pushed before the approval
    svc.store.decide(approval["id"], True)
    svc.tick()
    assert git(remote, "show", f"{state['branch']}:feature.txt") == "new behaviour"
    assert svc.created and svc.created[0][svc.created[0].index("--title") + 1] == "add the new behaviour"
    assert any(n["title"].startswith("PR opened") and "pull/9" in n["body"] for n in svc.store.notifications())


def test_declined_ship_keeps_the_session_and_pushes_nothing(chat_service, remote):
    svc = chat_service
    serve.send(svc.settings, "add the new behaviour", "web-2")
    while svc.tick():
        pass
    serve.request_ship(svc.settings, "web-2", "My title")
    svc.tick()
    approval = svc.store.approvals()[0]
    svc.store.decide(approval["id"], False, "not yet")
    svc.tick()
    _messages, state = svc.sessions.load("web-2")
    assert Path(state["worktree"]).exists() and not svc.created
    assert git(remote, "branch", "--list", state["branch"]) == ""


def test_same_second_ship_approvals_keep_their_run(chat_service, monkeypatch):
    svc = chat_service
    serve.send(svc.settings, "feature", "same-second")
    while svc.tick():
        pass
    monkeypatch.setattr(pipeline.time, "strftime", lambda *args: "20261222-010203")
    suffixes = iter(("repeat", "repeat", "next"))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda size: next(suffixes))
    for title in ("First title", "Second title"):
        serve.request_ship(svc.settings, "same-second", title)
        assert svc.tick()
    approvals = svc.store.approvals()
    assert len(approvals) == 2
    assert len({approval["detail"]["run"] for approval in approvals}) == 2
    assert len({approval["detail"]["worktree"] for approval in approvals}) == 1
    for approval in approvals:
        assert svc.store.decide(approval["id"], True)
        assert svc.tick()
        detail = approval["detail"]
        body = svc.settings.state_dir / "runs" / detail["run"] / "pr-body.md"
        assert body.read_text() == detail["body"]
    assert {call[call.index("--title") + 1] for call in svc.created} == {"First title", "Second title"}


def test_nothing_to_ship_says_so(chat_service):
    svc = chat_service
    svc.provider_factory = lambda: (Scripted(), "m")
    svc.settings.data["chat"]["permissions"]["bash(echo approved*)"] = "allow"
    serve.send(svc.settings, "just look around", "web-3")
    while svc.tick():
        pass
    serve.request_ship(svc.settings, "web-3")
    svc.tick()
    assert not svc.store.approvals()
    assert any("nothing to ship" in n["title"] for n in svc.store.notifications())


def test_ci_fix_approval_reports_unconfigured_tests(service):
    service.settings.data["tests"] = {"command": ""}
    service.poll_github()
    service.tick()
    [approval] = service.store.approvals()
    detail = approval["detail"]
    assert detail["tests_passed"] is True
    assert detail["tests_status"] == "not configured"
    assert "tests: not configured" in detail["summary"]
    assert "Tests: pass" not in detail["summary"]


def test_ship_approval_and_body_report_unconfigured_tests(chat_service):
    svc = chat_service
    svc.settings.data["tests"] = {"command": ""}
    serve.send(svc.settings, "feature", "untested")
    while svc.tick():
        pass
    serve.request_ship(svc.settings, "untested")
    svc.tick()
    [approval] = svc.store.approvals()
    detail = approval["detail"]
    assert detail["tests_passed"] is True
    assert detail["tests_status"] == "not configured"
    assert "tests: not configured" in detail["summary"] and "tests: not configured" in detail["body"]
    assert "Tests: pass" not in detail["summary"] + detail["body"]
