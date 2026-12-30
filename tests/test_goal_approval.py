"""A goal from a sentence to its start: who is asked, what the answer does, and who goes on without a terminal."""

import json
import re
import time

import pytest
from test_mcp import call
from test_planner import APPROVE, answer
from test_supervisor import Roles, graph_of, make_goal, node, reload, sup_settings, write_node_file  # noqa: F401

from agent_harness import approval, cli, config, engines, gitops, integrate, jobs, pipeline, serve, supervisor
from agent_harness.core import graph as g
from agent_harness.core import hostexec
from agent_harness.decompose import validate_graph
from agent_harness.supervisor import StartRefused, Supervisor
from conftest import commit, git

pytestmark = pytest.mark.usefixtures("stand_in_sandbox")

ONE = graph_of(node("a", ["src/a"]))
AUTO = '[supervisor]\napprove_plan = "risk_based"\nauto_approve = {{ write = {write}, max_nodes = 2 }}\n'


@pytest.fixture
def started(monkeypatch):
    """The background jobs that were started: (id, kind, command). None runs."""
    found = []
    monkeypatch.setattr(jobs, "start", lambda settings, name, kind, argv, *, cwd: found.append((name, kind, argv)))
    return found


@pytest.fixture(autouse=True)
def desktop(monkeypatch):
    shown = []
    monkeypatch.setattr(serve, "notify_desktop", lambda title, body: shown.append(title))
    return shown


def waiting(settings, graph=ONE):
    """A supervisor, a goal that waits for its approval, and the id of that approval."""
    boss = Supervisor(settings)
    goal = boss.submit(graph, spec="add a", summary="what it does")
    return boss, goal, boss.store.goal(goal)["approval_id"]


# --- who is asked ----------------------------------------------------------------------------------

def test_a_goal_waits_until_a_person_approved_its_graph(sup_settings, monkeypatch):  # noqa: F811
    roles = Roles(monkeypatch, write_node_file)
    boss, goal, asked = waiting(sup_settings)
    row, [question] = boss.store.goal(goal), boss.events.approvals()
    assert (row["phase"], row["approved_hash"], row["approval_mode"]) == ("approve", None, "approval")
    assert question["id"] == asked and question["action"] == "goal_plan" and question["session"] == f"goal:{goal}"
    assert question["detail"]["graph_hash"] == row["graph_hash"]
    assert question["detail"]["summary"] == 'what it does\nasked because: approve_plan is "always"'
    assert boss.status(goal)["approval"] == asked and boss.due() == []
    with pytest.raises(StartRefused, match=f"ah approve {asked}"):
        boss.resume(goal)
    assert roles.calls == [] and boss.store.nodes(goal) == []

    assert boss.events.decide(asked, True)
    assert boss.due() == [goal] and boss.status(goal)["approval"] is None
    boss.resume(goal)
    row = boss.store.goal(goal)
    assert (row["phase"], row["approved_hash"]) == ("ready", row["graph_hash"]) and boss.due() == []


def test_a_denied_goal_ends_without_a_model_call(sup_settings, monkeypatch, repo):  # noqa: F811
    roles = Roles(monkeypatch, write_node_file)
    boss, goal, asked = waiting(sup_settings)
    boss.events.decide(asked, False)
    assert boss.due() == [goal]
    with pytest.raises(StartRefused, match="not approved"):
        boss.resume(goal)
    assert boss.store.goal(goal)["phase"] == "cancelled" and boss.due() == [] and roles.calls == []
    assert not gitops.branch_exists(repo, integrate.integration_names(sup_settings, goal)[1])


def test_a_cancelled_goal_takes_its_question_back(sup_settings):  # noqa: F811
    boss, goal, asked = waiting(sup_settings)
    assert boss.cancel(goal)
    assert boss.events.approval(asked)["status"] == "expired" and not boss.events.decide(asked, True)


def test_an_answer_is_for_the_graph_that_was_shown(sup_settings, monkeypatch):  # noqa: F811
    roles = Roles(monkeypatch, write_node_file)
    boss, goal, asked = waiting(sup_settings)
    boss.events.decide(asked, True)
    other = validate_graph(graph_of(node("a", ["src/a"]), node("b", ["src/b"])), sup_settings)
    with boss.store._db() as db:
        db.execute("UPDATE goals SET graph=?, graph_hash=?", (json.dumps(other.graph), other.graph_hash))
    with pytest.raises(StartRefused, match="not approved"):
        boss.resume(goal)
    assert roles.calls == []


@pytest.mark.parametrize("write,nodes,reason", [
    (["src", "docs/"], [node("a", ["src/a", "docs"]), node("b", ["src"])], None),
    (["."], [node("a", ["app/x.py"])], None),
    ([], [node("a", ["src/a"])], "a writes src/a, outside [supervisor.auto_approve] write"),
    (["src"], [node("a", ["src/a", "srcs"])], "a writes srcs, outside [supervisor.auto_approve] write"),
    (["src/a"], [node("a", ["src"])], "a writes src, outside [supervisor.auto_approve] write"),
    (["src"], [node(name, [f"src/{name}"]) for name in "abc"],
     "3 tasks, more than [supervisor.auto_approve] max_nodes (2)"),
])
def test_risk_based_asks_only_outside_the_limits_of_the_user(repo, isolated_home, monkeypatch, write, nodes, reason):
    settings = reload(repo, supervisor=AUTO.format(write=json.dumps(write)))
    graph = graph_of(*nodes)
    assert approval.reasons(settings, validate_graph(graph, settings)) == ([reason] if reason else [])
    boss = Supervisor(settings)
    row = boss.store.goal(boss.submit(graph))
    assert row["approval_mode"] == ("approval" if reason else "risk_based")
    assert len(boss.events.approvals()) == bool(reason) and boss.due() == ([] if reason else [row["id"]])


def test_only_the_user_can_set_the_limits(repo, isolated_home):
    settings = reload(repo)
    with open(repo / ".agent-harness" / "config.toml", "a", encoding="utf-8") as handle:
        handle.write(AUTO.format(write='["."]'))
    assert config.load(repo).section("supervisor") == settings.section("supervisor")


@pytest.mark.parametrize("value", ['"src"', '{ write = "src" }', "{ all = 1 }", '{ write = ["/"] }',
                                   "{ max_nodes = true }", "{ max_nodes = 0 }"])
def test_a_wrong_limit_is_an_error(repo, isolated_home, value):
    with pytest.raises(config.ConfigError, match="auto_approve"):
        reload(repo, supervisor=f"[supervisor]\nauto_approve = {value}\n")


# --- a start that does not succeed -------------------------------------------------------------------

def test_a_start_that_fails_keeps_the_goal_and_can_be_repeated(sup_settings, monkeypatch):  # noqa: F811
    Roles(monkeypatch, write_node_file)
    boss, goal, asked = waiting(sup_settings)
    boss.events.decide(asked, True)
    real = gitops.create_worktree
    monkeypatch.setattr(gitops, "create_worktree", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        boss.resume(goal)
    row = boss.store.goal(goal)
    assert row["phase"] == "halted" and "disk full" in row["status"] and boss.due() == []
    assert boss.events.notifications()[0]["title"] == f"goal {goal}: halted"
    monkeypatch.setattr(gitops, "create_worktree", real)
    boss.resume(goal)
    assert boss.store.goal(goal)["phase"] == "ready"


def test_a_start_that_was_killed_is_made_again(sup_settings, monkeypatch, repo):  # noqa: F811
    Roles(monkeypatch, write_node_file)
    boss, goal, asked = waiting(sup_settings)
    boss.events.decide(asked, True)
    branch = integrate.integration_names(sup_settings, goal)[1]
    worktree, _base, _branch = gitops.create_worktree(sup_settings, goal, boss.store.goal(goal)["base_sha"],
                                                      branch=branch)  # and then the process died
    commit(worktree, "mine.py")
    with pytest.raises(StartRefused, match="is not at"):  # somebody worked there
        boss.resume(goal)
    assert (worktree / "mine.py").exists()
    git(worktree, "reset", "-q", "--hard", "HEAD~1")
    assert boss.store.goal(goal)["phase"] == "approve"
    boss.resume(goal)
    assert boss.store.goal(goal)["phase"] == "ready"


# --- without a terminal --------------------------------------------------------------------------------

@pytest.mark.parametrize("state,due", [
    ({"phase": "run", "lease_owner": "x", "lease_until": 900}, True),       # its process died
    ({"phase": "run", "lease_owner": "x", "lease_until": 1100}, False),
    ({"phase": "run", "lease_owner": None, "lease_until": None}, False),    # somebody stopped it
    ({"phase": "parked", "lease_owner": None, "wake_at": 999}, True),
    ({"phase": "parked", "lease_owner": None, "wake_at": 1001}, False),
    ({"phase": "halted", "lease_owner": None}, False),
    ({"phase": "halted", "lease_owner": "x", "lease_until": 900}, False),
    ({"phase": "parked", "lease_owner": None, "wake_at": 999, "cancel_requested": 1000}, False),
    ({"phase": "ready", "lease_owner": None}, False),
])
def test_due_goals_need_nobody(sup_settings, repo, state, due):  # noqa: F811
    store = g.GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: 1000.0)
    boss = Supervisor(sup_settings, store=store, clock=lambda: 1000.0)
    goal, *_rest = make_goal(boss, sup_settings, repo, ONE)
    with store._db() as db:
        db.execute(f"UPDATE goals SET {', '.join(f'{name}=?' for name in state)}", list(state.values()))
    assert boss.due() == [goal] * due


def test_wake_starts_one_job_and_gives_up_after_three(sup_settings, started, monkeypatch):  # noqa: F811
    known = {}
    monkeypatch.setattr(jobs, "status", lambda settings, name: known.get(name))
    assert supervisor.wake(sup_settings, "g1") == "g1.r1"
    [(name, kind, argv)] = started
    assert (name, kind) == ("g1.r1", "goal") and argv[3:] == [
        "-m", "agent_harness.cli", "goal", "resume", "g1", "--wait"]
    known["g1.r1"] = {"state": "running", "started": 0, "log": "x"}
    assert supervisor.wake(sup_settings, "g1") is None
    known["g1.r1"] = {"state": "lost", "started": time.time(), "log": "x"}
    assert supervisor.wake(sup_settings, "g1") is None  # not again at once
    known["g1.r1"]["started"] = 0
    assert supervisor.wake(sup_settings, "g1") == "g1.r2"
    known |= {f"g1.r{n}": {"state": "finished", "started": 0, "log": f"log{n}"} for n in (2, 3)}
    assert supervisor.wake(sup_settings, "g1") is None and supervisor.wake(sup_settings, "g1") is None
    [note] = serve.store_for(sup_settings).notifications()
    assert "does not go on" in note["title"] and "log3" in note["body"] and "ah goal resume g1" in note["body"]
    assert len(started) == 2


def test_the_service_goes_on_with_due_goals_only(sup_settings, started):  # noqa: F811
    boss, goal, asked = waiting(sup_settings)
    lines = []
    service = serve.Service(sup_settings, desktop=None, log=lines.append)
    service.run_once(github=False)
    assert started == []
    boss.events.decide(asked, True)
    service.run_once(github=False)
    assert [name for name, *_ in started] == [f"{goal}.r1"] and f"goal {goal} goes on" in lines[-1]


def test_a_goal_that_cannot_be_read_does_not_stop_the_service(sup_settings, monkeypatch):  # noqa: F811
    lines = []
    monkeypatch.setattr(Supervisor, "due", lambda self: 1 / 0)
    assert serve.Service(sup_settings, desktop=None, log=lines.append).run_once(github=False) == (0, 0)
    assert "ZeroDivisionError" in lines[-1]


def test_the_end_of_a_goal_is_a_notification(repo, isolated_home, monkeypatch, desktop):
    Roles(monkeypatch, write_node_file)
    settings = reload(repo, supervisor=AUTO.format(write='["src"]'))
    boss = Supervisor(settings)
    goal = boss.submit(ONE, spec="add a")
    assert cli.main(["goal", "resume", goal, "--wait"]) == 0
    assert desktop == [f"goal {goal}: ready"]
    [note] = boss.events.notifications()
    assert note["body"] == f"add a\nfinal tests passed\nNext: ah ship {goal}"


# --- the commands ---------------------------------------------------------------------------------------

@pytest.fixture
def planned(monkeypatch):
    """The planner answers with one task in ``src``, every other role works like in ``Roles``."""
    roles = Roles(monkeypatch, write_node_file)
    roles.asked = []

    def role(settings, name, prompt, **options):
        if name in ("planner", "plan_review"):
            roles.asked.append(name)
            return engines.CallResult(ok=True, text=json.dumps(answer() if name == "planner" else APPROVE), role=name,
                                      model="fake", account="t", seconds=0, log_path=None)
        return roles(settings, name, prompt, **options)

    monkeypatch.setattr(pipeline, "run_role", role)
    return roles


def the_goal(settings):
    [row] = g.GraphStore(settings.state_dir / "serve.db").unfinished()
    return row


def test_a_sentence_becomes_a_goal_that_runs_after_ah_approve(sup_settings, planned, started, capsys):  # noqa: F811
    assert cli.main(["orchestrate", "add one"]) == 2
    out = capsys.readouterr().out
    row = the_goal(sup_settings)
    goal, asked = row["id"], row["approval_id"]
    assert f"goal {goal} waits for your approval: ah approve {asked}" in out and row["spec"] == "add one"
    assert planned.asked == ["planner", "plan_review"] and planned.calls == []
    [run] = (sup_settings.state_dir / "runs").glob("plan-*/run.json")
    assert json.loads(run.read_text())["goal"] == goal
    assert cli.main(["goal", "status"]) == 0
    assert f"goal {goal}: approve" in (out := capsys.readouterr().out) and f"ah approve {asked}" in out

    assert cli.main(["approve", asked]) == 0
    out = capsys.readouterr().out
    assert f"graph {row['graph_hash']}" in out and "estimate: " in out and f"ah goal status {goal}" in out
    assert [name for name, *_ in started] == [f"{goal}.r1"]
    assert cli.main(started[0][2][5:]) == 0  # what the job runs
    assert f"goal {goal}: ready" in capsys.readouterr().out
    assert cli.main(["goal", "status"]) == 0 and "no unfinished goal" in capsys.readouterr().out


def test_ah_deny_drops_the_goal(sup_settings, planned, started, capsys):  # noqa: F811
    assert cli.main(["orchestrate", "add one"]) == 2
    row = the_goal(sup_settings)
    assert cli.main(["deny", row["approval_id"]]) == 0
    assert f"goal {row['id']} was dropped" in capsys.readouterr().out and started == []
    assert Supervisor(sup_settings).store.goal(row["id"])["phase"] == "cancelled"


@pytest.mark.parametrize("typed,code", [("yes", 0), ("y", 2), ("", 2)])
def test_a_person_at_the_terminal_is_asked_at_once(sup_settings, planned, started, tty, monkeypatch, capsys,  # noqa: F811
                                                   typed, code):
    monkeypatch.setattr(hostexec, "read_tty_line", lambda question: typed)
    assert cli.main(["orchestrate", "add one"]) == code
    assert ("ready" in capsys.readouterr().out) == (code == 0)
    assert len(planned.executors) == (code == 0) and started == []


def test_an_agent_is_never_asked_like_a_person(sup_settings, planned, tty, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AGENT_HARNESS_SURFACE", "mcp")
    monkeypatch.setattr(hostexec, "read_tty_line", lambda question: pytest.fail("asked"))
    assert cli.main(["orchestrate", "add one"]) == 2 and planned.executors == []


def test_with_limits_that_cover_the_graph_nobody_is_asked(repo, isolated_home, planned, started, tmp_path, capsys,
                                                          desktop):
    settings = reload(repo, supervisor=AUTO.format(write='["src"]'))
    assert cli.main(["orchestrate", "add one"]) == 0 and "ready" in capsys.readouterr().out
    file = tmp_path / "graph.json"
    file.write_text(json.dumps(ONE))
    assert cli.main(["orchestrate", "--graph", str(file)]) == 0 and "ready" in capsys.readouterr().out
    desktop.clear()
    task = tmp_path / "goal.md"
    task.write_text("add one")
    assert cli.main(["orchestrate", "--detach", "--task", str(task)]) == 0
    goal = the_goal(settings)["id"]
    assert f"goal {goal} runs in the background" in capsys.readouterr().out
    assert [name for name, *_ in started] == [f"{goal}.r1"]
    file.write_text(json.dumps(graph_of(node("a", ["lib"]))))
    assert cli.main(["orchestrate", "--graph", str(file)]) == 2  # outside the limits: with its hash, as before
    assert "--approve" in capsys.readouterr().err


def test_a_detached_goal_asks_through_the_notifications(sup_settings, planned, started, desktop, capsys):  # noqa: F811
    assert cli.main(["orchestrate", "--detach", "add one"]) == 0
    [title] = desktop
    assert the_goal(sup_settings)["approval_id"] in title and started == []


# --- other agents -----------------------------------------------------------------------------------------

def test_mcp_plans_a_goal_and_leaves_the_approval_to_the_user(sup_settings, repo, planned, started):  # noqa: F811
    for extra, option in (({}, "--detach"), ({"dry_run": True}, "--dry-run")):
        result = call("harness_goal", repo=str(repo), goal="add one", **extra)
        assert not result["isError"], result
        name, kind, argv = started.pop()
        assert kind == "plan" and re.fullmatch(r"plan-.+", name)
        assert argv[5:9] == ["orchestrate", option, "--run-id", name] and argv[9] == "--task"
    assert call("harness_goal", repo=str(repo), goal="add one", approve="yes")["isError"]
    assert cli.main(argv[5:]) == 0  # the dry run asks nothing
    assert Supervisor(sup_settings).store.unfinished() == [] and planned.executors == []


def test_mcp_shows_and_cancels_a_goal(sup_settings, repo):  # noqa: F811
    boss, goal, asked = waiting(sup_settings)
    for arguments in ({}, {"goal": goal}):
        text = call("harness_goal_status", repo=str(repo), **arguments)["content"][0]["text"]
        assert f"goal {goal}: approve" in text and asked in text
    assert "cancelled" in call("harness_cancel", repo=str(repo), run_id=goal)["content"][0]["text"]
    assert boss.store.goal(goal)["phase"] == "cancelled"
