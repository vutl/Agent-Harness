"""The host-test gate: a repository's test command runs on this machine only with the user-layer opt-in or
this run's approval (``ah do``), and never in orchestrate, serve or any thread.

No test here calls a model, waits on a real clock or opens a real terminal: ``run_role`` is faked, time is
a fake clock whose ``sleep`` can answer the approval, and tty presence is simulated.
"""

import json
import re
import shlex
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_serve import remote, service  # noqa: F401  (fixtures used by name)

from agent_harness import cli, config, engines, gitops, integrate, pipeline, web
from agent_harness.core import hostexec
from agent_harness.core.events import EventStore
from conftest import git

pytestmark = pytest.mark.host_gate  # no user-layer opt-in is assumed here

APPROVE = json.dumps({"verdict": "approve", "issues": []})
SRC = Path(__file__).resolve().parents[1] / "src" / "agent_harness"


@pytest.fixture
def gated(repo, isolated_home, tmp_path):
    """A repository whose test command (committed config) touches a sentinel file outside the worktrees."""
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text("[tests]\napproval_timeout = 5\napproval_poll = 1\n")
    sentinel = tmp_path / "ran-sentinel"
    command = f"touch {shlex.quote(str(sentinel))}"
    (repo / ".agent-harness").mkdir(exist_ok=True)
    (repo / ".agent-harness" / "config.toml").write_text(f"[tests]\ncommand = {json.dumps(command)}\n")
    return SimpleNamespace(settings=config.load(repo), sentinel=sentinel, command=command, repo=repo)


def store_of(settings):
    return EventStore(settings.state_dir / "serve.db")


def answer(settings, approve):
    """What ``ah approve`` / ``ah deny`` do: decide every pending host-test approval."""
    store = store_of(settings)
    ids = [a["id"] for a in store.approvals() if a["action"] == hostexec.ACTION]
    assert ids
    for approval in ids:
        assert store.decide(approval, approve, human=True)


class FakeTime:
    """Replaces ``hostexec.time``: ``sleep`` advances the clock and may answer the approval."""

    def __init__(self, on_sleep=None):
        self.now, self.sleeps, self.on_sleep = 0.0, [], on_sleep

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep:
            self.on_sleep()


def fake_time(monkeypatch, on_sleep=None):
    clock = FakeTime(on_sleep)
    monkeypatch.setattr(hostexec, "time", clock)
    return clock


def fake_roles(monkeypatch):
    calls = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        calls.append(role)
        if role == "executor":
            (cwd / "feature.py").write_text("value = 1\n")
        text = {"planner": "# Plan\nadd feature.py", "plan_review": APPROVE, "reviewer": APPROVE}.get(role, "done")
        return engines.CallResult(ok=True, text=text, role=role, model="fake", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    return calls


def approved_grant(gated, run_id, *, command=None):
    """An approved ``host_tests`` approval for ``run_id`` and the grant ``ah do`` would hold for it."""
    settings, command = gated.settings, command or gated.command
    project = hostexec.project_id(settings)
    store = store_of(settings)
    approval = store.request_approval(f"run:{run_id}", hostexec.ACTION, "t", {
        "root": str(settings.root), "project": project, "run": run_id, "base": "b", "command": command})
    assert store.decide(approval, True, human=True)
    return hostexec.HostGrant(approval, run_id, str(settings.root), project, "b", command)


def worktree_dir(settings, name="wt-x"):
    path = settings.state_dir / "wt" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def do(gated, run_id, **kwargs):
    return pipeline.pipeline(gated.settings, "task", plan_text="plan", run_id=run_id, max_rounds=0, **kwargs)


# --- ah do ---------------------------------------------------------------------------------------

def test_do_requests_approval_before_any_model_call(gated, monkeypatch, capsys):
    calls = fake_roles(monkeypatch)
    seen = {}

    def on_sleep():
        seen["calls"] = list(calls)
        seen["pending"] = store_of(gated.settings).approvals()
        answer(gated.settings, False)

    fake_time(monkeypatch, on_sleep)
    do(gated, "ask-first")
    assert seen["calls"] == []
    [approval] = seen["pending"]
    detail = approval["detail"]
    assert approval["action"] == "host_tests" and approval["session"] == "run:ask-first"
    assert detail["command"] == gated.command and detail["run"] == "ask-first"
    assert detail["base"] == git(gated.repo, "rev-parse", "HEAD") and detail["root"] == str(gated.settings.root)
    assert detail["project"] == hostexec.project_id(gated.settings)
    for text in (detail["root"], detail["project"], "ask-first", detail["base"], gated.command):
        assert text in detail["summary"]
    assert f"host tests need approval: ah approve {approval['id']}" in capsys.readouterr().out


def test_do_denied_blocks_with_zero_model_calls(gated, monkeypatch):
    calls = fake_roles(monkeypatch)
    fake_time(monkeypatch, lambda: answer(gated.settings, False))
    run, status = do(gated, "denied")
    assert status == "blocked" and calls == [] and not gated.sentinel.exists()
    meta = json.loads((run.dir / "run.json").read_text())
    assert meta["status"] == "blocked" and "denied" in meta["reason"]
    assert "denied" in (run.dir / "report.md").read_text()
    assert not (gated.settings.state_dir / "wt" / "denied").exists()  # no worktree was made either


def test_do_timeout_blocks_and_expires_approval(gated, monkeypatch):
    calls = fake_roles(monkeypatch)
    clock = fake_time(monkeypatch)
    run, status = do(gated, "timeout")
    assert status == "blocked" and calls == [] and not gated.sentinel.exists()
    assert len(clock.sleeps) == 5  # [tests] approval_timeout = 5 s, approval_poll = 1 s (user layer)
    [approval] = store_of(gated.settings).approvals(None)
    assert approval["status"] == "expired"
    assert not store_of(gated.settings).decide(approval["id"], True, human=True)  # too late
    assert "expired" in json.loads((run.dir / "run.json").read_text())["reason"]


def test_approval_poll_and_timeout_are_clamped(gated, isolated_home, monkeypatch):
    (isolated_home / "config.toml").write_text("[tests]\napproval_timeout = 2\napproval_poll = 0\n")
    settings = config.load(gated.repo)
    fake_roles(monkeypatch)
    clock = fake_time(monkeypatch)
    assert pipeline.pipeline(settings, "task", plan_text="plan", run_id="clamp")[1] == "blocked"
    assert clock.sleeps == [0.5] * 4  # a poll of 0 becomes 0.5 s
    (isolated_home / "config.toml").write_text("[tests]\napproval_timeout = -5\n")
    clock = fake_time(monkeypatch)
    assert pipeline.pipeline(config.load(gated.repo), "task", plan_text="plan", run_id="clamp0")[1] == "blocked"
    assert clock.sleeps == []  # a negative timeout becomes 0: refused at once


def test_do_approved_runs_rounds_and_reports(gated, monkeypatch):
    calls = fake_roles(monkeypatch)
    fake_time(monkeypatch, lambda: answer(gated.settings, True))
    run, status = do(gated, "approved")
    assert status == "ready" and calls == ["executor", "reviewer"]
    assert gated.sentinel.exists()
    [approval] = store_of(gated.settings).approvals(None)
    line = f"host tests ran unsandboxed, approved for this run (approval {approval['id']})"
    assert line in (run.dir / "report.md").read_text()
    meta = json.loads((run.dir / "run.json").read_text())
    assert meta["host_tests"] == "approved_ran" and meta["host_tests_approval"] == approval["id"]
    assert hostexec.current_grant() is None  # the grant ends with the run


def test_user_opt_in_needs_no_approval(gated, isolated_home, monkeypatch):
    settings_path = isolated_home / "config.toml"
    settings_path.write_text(f"[projects.{json.dumps(str(gated.repo.resolve()))}.tests]\nunsandboxed = true\n")
    settings = config.load(gated.repo)
    assert hostexec.opt_in(settings)
    calls = fake_roles(monkeypatch)
    fake_time(monkeypatch, lambda: pytest.fail("waited for an approval"))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="opt-in", max_rounds=0)
    assert status == "ready" and calls == ["executor", "reviewer"] and gated.sentinel.exists()
    assert store_of(settings).approvals(None) == []
    assert json.loads((run.dir / "run.json").read_text())["host_tests"] == "user_opt_in"
    assert "approved for this run" not in (run.dir / "report.md").read_text()


def test_repo_cannot_opt_in(gated, monkeypatch):
    project = f"[projects.{json.dumps(str(gated.repo.resolve()))}.tests]\nunsandboxed = true\n"
    path = gated.repo / ".agent-harness" / "config.toml"
    path.write_text(path.read_text() + project)
    settings = config.load(gated.repo)
    assert not hostexec.opt_in(settings)
    assert any("unsandboxed" in warning for warning in settings.warnings)
    result = pipeline.run_tests(settings, worktree_dir(settings), gated.settings.state_dir / "t.log")
    assert result.outcome == "blocked" and not gated.sentinel.exists()


# --- approvals are per run, per command, and human ----------------------------------------------

def test_approval_for_run_a_not_valid_for_run_b(gated, tmp_path):
    settings = gated.settings
    grant_a = approved_grant(gated, "run-a")
    cwd = worktree_dir(settings)
    with hostexec.run_grant(grant_a):
        assert hostexec.permission(settings, gated.command, cwd).mode == "approved"
        assert not hostexec.permission(settings, gated.command + " && true", cwd).allowed  # another command
        assert not hostexec.permission(settings, gated.command, tmp_path).allowed  # not one of the run's worktrees
    stolen = hostexec.HostGrant(grant_a.approval, "run-b", grant_a.root, grant_a.project, "b", gated.command)
    with hostexec.run_grant(stolen):
        assert not hostexec.permission(settings, gated.command, cwd).allowed
    store = store_of(settings)
    pending = store.request_approval("run:run-c", hostexec.ACTION, "t", {"command": gated.command})
    with hostexec.run_grant(hostexec.HostGrant(pending, "run-c", grant_a.root, grant_a.project, "b", gated.command)):
        assert not hostexec.permission(settings, gated.command, cwd).allowed  # still pending
    assert not hostexec.permission(settings, gated.command, cwd).allowed  # no grant at all


def test_decided_approval_cannot_be_redecided(gated):
    store = store_of(gated.settings)
    approval = store.request_approval("run:x", hostexec.ACTION, "t", {"command": "c"})
    assert not store.decide(approval, True)  # approving needs human=True
    assert not store.decide(approval, True, "", human=False)
    assert store.approval(approval)["status"] == "pending"
    assert store.decide(approval, True, human=True)
    assert not store.decide(approval, True, human=True) and not store.decide(approval, False)
    assert store.approval(approval)["status"] == "approved"
    denied = store.request_approval("run:y", hostexec.ACTION, "t", {})
    assert store.decide(denied, False)  # ah deny needs no terminal
    assert not store.decide(denied, True, human=True)
    assert store.approval(denied)["status"] == "denied"


def test_cancel_only_expires_pending(gated):
    store = store_of(gated.settings)
    pending = store.request_approval("run:x", hostexec.ACTION, "t", {})
    assert store.cancel(pending) and store.approval(pending)["status"] == "expired"
    assert not store.cancel(pending)
    done = store.request_approval("run:y", hostexec.ACTION, "t", {})
    store.decide(done, True, human=True)
    assert not store.cancel(done) and store.approval(done)["status"] == "approved"


def test_no_code_path_decides_host_tests():
    """Only the interactive CLI and the confirmed web action call ``decide``; the literal lives in two modules."""
    deciders, literal = set(), set()
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"\.decide\(", text):
            deciders.add(path.name)
        if '"host_tests"' in text or "'host_tests'" in text:
            literal.add(path.name)
    assert deciders == {"cli.py", "web.py"}
    assert literal == {"hostexec.py", "events.py"}
    for name in ("mcp.py", "jobs.py", "serve.py", "supervisor.py", "integrate.py"):
        assert ".decide(" not in (SRC / name).read_text(encoding="utf-8")


# --- nothing else holds a grant ------------------------------------------------------------------

def test_supervisor_serve_background_blocked_with_existing_approval(gated, monkeypatch, tmp_path):
    settings = gated.settings
    calls = fake_roles(monkeypatch)
    grant = approved_grant(gated, "run-held")
    cwd, _base, _branch = gitops.create_worktree(settings, "gate-wt")
    log = tmp_path / "t.log"
    result = {}
    with hostexec.run_grant(grant):
        thread = threading.Thread(target=lambda: result.update(run=pipeline.run_tests(settings, cwd, log)))
        thread.start()
        thread.join()
        assert result["run"].outcome == "blocked" and result["run"].policy  # a thread never inherits the grant
        assert not gated.sentinel.exists()
        assert pipeline.run_tests(settings, cwd, log).outcome == "passed"  # control: the owner thread does
    gated.sentinel.unlink()
    # With the approved row in the store but no grant: orchestrate's paths and a bare execute are blocked.
    assert pipeline.run_tests_outcome(settings, cwd, log).outcome == "blocked"
    assert integrate.goal_baseline(settings, cwd, "sha", tmp_path / "logs")["outcome"] == "blocked"
    settings.data["tests"]["baseline"] = False
    for stop_on_blocked in (True, False):
        run = pipeline.Run.new(settings, f"bare-{stop_on_blocked}")
        outcome = pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=2,
                                   stop_on_blocked=stop_on_blocked)
        assert outcome.status == "blocked" and outcome.executor_calls == 0 and outcome.tests_status == "blocked"
        assert json.loads((run.dir / "run.json").read_text())["tests_status"] == "blocked"
    assert calls == [] and not gated.sentinel.exists()


def test_orchestrate_blocked_no_model_calls(repo, isolated_home, monkeypatch):
    from test_supervisor import Roles, graph_of, node, run_goal, write_config, write_node_file

    sentinel = repo.parent / "orchestrate-sentinel"
    write_config(repo, isolated_home, tests=f"touch {shlex.quote(str(sentinel))}", baseline=True)
    settings = config.load(repo)
    roles = Roles(monkeypatch, write_node_file)
    other = store_of(settings).request_approval("run:other", hostexec.ACTION, "t", {})
    assert store_of(settings).decide(other, True, human=True)  # an approved approval exists for some other run
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert roles.calls == [] and not sentinel.exists()
    assert [n["status"] for n in supervisor.store.nodes(goal)] == ["env_blocked"]
    assert row["baseline"]["outcome"] == "blocked" and row["phase"] != "ready"


def test_serve_ci_fix_reports_tests_blocked(service, remote):  # noqa: F811
    store = service.store
    store.decide(store.request_approval("run:other", hostexec.ACTION, "t", {}), True, human=True)
    assert service.poll_github() == 1
    ticks = 0
    while service.tick():  # one batch per tick: the decided approval first, then ci_failed
        ticks += 1
        assert ticks < 10
    assert ticks >= 2
    [approval] = [a for a in store.approvals() if a["action"] == "push"]
    assert approval["detail"]["tests_status"] == "blocked" and "tests: blocked" in approval["detail"]["summary"]


def test_serve_ignores_host_tests_approval_event(service):  # noqa: F811
    store = service.store
    approval = store.request_approval("run:x", hostexec.ACTION, "t", {"summary": "s"})
    assert store.decide(approval, True, human=True)
    assert service.tick() and not service.tick()  # the event is consumed and does nothing
    assert [n for n in store.notifications() if n["kind"] == "outcome"] == []


# --- outcomes and secrets ------------------------------------------------------------------------

def test_policy_blocked_is_never_passed(gated, tmp_path):
    settings = gated.settings
    result = pipeline.run_tests(settings, worktree_dir(settings), tmp_path / "t.log")
    assert result.outcome == "blocked" and result.policy and result[0] is False
    assert "unsandboxed" in (tmp_path / "t.log").read_text() and not gated.sentinel.exists()
    assert pipeline.tests_state_of(settings, result) == "blocked"
    assert pipeline.tests_state_of(settings, pipeline.TestRun(False, "1 failed", "failed")) == "failed"
    assert pipeline.tests_state_of(settings, (True, "ok")) == "passed"
    assert pipeline.tests_state_of(settings, result, override="") == "blocked"  # the override ""-> the configured one
    settings.data["tests"]["command"] = ""
    assert pipeline.tests_state_of(settings, result) == "not configured"
    assert pipeline.TestOutcome("blocked", "x", policy=True) == pipeline.TestOutcome("blocked", "x")


def test_allowed_test_env_has_no_secrets(gated, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_API_KEY", "s3cret-value")
    monkeypatch.setenv("FAKE_PLAIN", "plain-value")
    monkeypatch.setattr(hostexec, "opt_in", lambda settings: True)
    log = tmp_path / "env.log"
    result = pipeline.run_tests(gated.settings, worktree_dir(gated.settings), log, override="env")
    assert result.outcome == "passed"
    output = log.read_text()
    assert "FAKE_PLAIN=plain-value" in output and "PATH=" in output
    assert "FAKE_API_KEY" not in output and "s3cret-value" not in output
    assert "FAKE_API_KEY" not in hostexec.scrubbed_env()


# --- who may approve -----------------------------------------------------------------------------

def host_approval(gated):
    return store_of(gated.settings).request_approval(
        "run:cli", hostexec.ACTION, "Run host tests for run cli",
        {"summary": "SUMMARY-LINE\n  command:    make-it-so", "command": "make-it-so"})


def test_cli_approve_requires_tty(gated, monkeypatch, capsys):
    store = store_of(gated.settings)
    approval = host_approval(gated)
    monkeypatch.setattr(hostexec, "read_tty_line", lambda prompt: pytest.fail("read a terminal that is not there"))
    monkeypatch.setattr(hostexec, "tty_available", lambda: False)
    with pytest.raises(SystemExit, match="interactive terminal"):
        cli.main(["approve", approval])
    monkeypatch.setattr(hostexec, "tty_available", lambda: True)
    monkeypatch.setenv("AGENT_HARNESS_SURFACE", "mcp")
    with pytest.raises(SystemExit, match="interactive terminal"):
        cli.main(["approve", approval])
    assert store.approval(approval)["status"] == "pending"
    monkeypatch.delenv("AGENT_HARNESS_SURFACE")
    monkeypatch.setattr(hostexec, "read_tty_line", lambda prompt: "yes")  # not the typed confirmation
    with pytest.raises(SystemExit, match="confirmation did not match"):
        cli.main(["approve", approval])
    assert store.approval(approval)["status"] == "pending"
    capsys.readouterr()
    monkeypatch.setattr(hostexec, "read_tty_line", lambda prompt: f"approve {approval}")
    assert cli.main(["approve", approval]) == 0
    assert "make-it-so" in capsys.readouterr().out  # the exact command was shown
    assert store.approval(approval)["status"] == "approved"


def test_cli_deny_needs_no_terminal(gated, monkeypatch):
    approval = host_approval(gated)
    monkeypatch.setattr(hostexec, "tty_available", lambda: False)
    assert cli.main(["deny", approval]) == 0
    assert store_of(gated.settings).approval(approval)["status"] == "denied"


def test_notifications_show_the_approval_summary(gated, capsys):
    approval = host_approval(gated)
    assert cli.main(["notifications"]) == 0
    out = capsys.readouterr().out
    assert f"[{approval}]" in out and "SUMMARY-LINE" in out and "make-it-so" in out


def test_web_decide_host_tests_needs_confirm(service):  # noqa: F811
    app = web.WebApp(service, list_models=lambda provider, key: [])
    store = service.store
    approval = store.request_approval("run:web", hostexec.ACTION, "Run host tests", {
        "summary": "SUM", "command": "make-it-so"})
    entry = next(a for a in app.state()["approvals"] if a["id"] == approval)
    assert entry["summary"] == "SUM" and entry["command"] == "make-it-so"
    for body in ({"approve": True}, {"approve": True, "confirm": "wrong"}):
        with pytest.raises(web.ApiError) as refused:
            app.decide(approval, body)
        assert refused.value.status == 400
    assert store.approval(approval)["status"] == "pending"
    assert app.decide(approval, {"approve": True, "confirm": approval}) == {"ok": True}
    assert store.approval(approval)["status"] == "approved"
    declined = store.request_approval("run:web2", hostexec.ACTION, "Run host tests", {})
    assert app.decide(declined, {"approve": False}) == {"ok": True}  # declining needs no confirmation
    assert store.approval(declined)["status"] == "denied"
    other = store.request_approval("s", "push", "Push", {})
    assert app.decide(other, {"approve": True}) == {"ok": True}  # other approvals are unchanged


def test_web_page_hides_diff_and_confirms_host_tests():
    page = (SRC / "web" / "app.js").read_text(encoding="utf-8")
    assert 'approval.action === "host_tests"' in page and "!hostTests" in page and "confirm" in page
