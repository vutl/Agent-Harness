"""A goal from a sentence to its start: who is asked, what the answer does, and who goes on without a terminal."""

import json
import re
import subprocess
import time

import pytest
from test_mcp import call
from test_planner import APPROVE, answer
from test_supervisor import (  # noqa: F401
    Roles,
    Stops,
    graph_of,
    make_goal,
    no_waiting,
    node,
    node_of,
    quota,
    reload,
    sup_settings,
)

from agent_harness import (
    approval,
    cli,
    config,
    engines,
    gitops,
    integrate,
    jobs,
    pipeline,
    planner,
    serve,
    supervisor,
)
from agent_harness.core import graph as g
from agent_harness.core import hostexec
from agent_harness.decompose import validate_graph
from agent_harness.supervisor import StartRefused, Supervisor
from conftest import commit, git

pytestmark = pytest.mark.usefixtures("stand_in_sandbox")

ONE = graph_of(node("a", ["src/a.py"]))
NOTIFY = serve.notify_desktop  # the ``desktop`` fixture replaces it
AUTO = '[supervisor]\napprove_plan = "risk_based"\nauto_approve = {{ write = {write}, max_nodes = 2 }}\n'


def write_node_file(cwd):
    (cwd / "src").mkdir(exist_ok=True)
    (cwd / "src" / f"{node_of(cwd)}.py").write_text("VALUE = 1\n")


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
    row, [note, *_question] = boss.store.goal(goal), boss.events.notifications()
    assert row["phase"] == "halted" and "is not at" in row["status"] and "is not at" in note["body"]
    git(worktree, "reset", "-q", "--hard", "HEAD~1")
    boss.resume(goal)
    assert boss.store.goal(goal)["phase"] == "ready"


def test_a_goal_that_the_configuration_forbids_since_says_so(sup_settings, monkeypatch, desktop, capsys):  # noqa: F811
    roles = Roles(monkeypatch, write_node_file)
    boss, goal, asked = waiting(sup_settings)
    boss.events.decide(asked, True)
    (config.user_dir() / "config.toml").write_text('[models]\nallowed = ["haiku"]\n')
    assert cli.main(["goal", "resume", goal, "--wait"]) == 1
    assert f"ah goal resume {goal}" in (err := capsys.readouterr().err) and "outside [models] allowed" in err
    assert boss.store.goal(goal)["phase"] == "halted" and f"goal {goal}: halted" in desktop
    assert "outside [models] allowed" in boss.events.notifications()[0]["body"] and roles.calls == []


def test_a_refusal_that_nobody_sees_is_a_notification(sup_settings, repo, monkeypatch):  # noqa: F811
    Roles(monkeypatch, write_node_file)
    _boss, goal, asked = waiting(sup_settings)
    boss = Supervisor(reload(repo, supervisor="[supervisor]\nheartbeat_seconds = 0\n"))
    boss.events.decide(asked, True)
    for wait, notes in ((False, 0), (True, 1), (True, 1)):  # the same reason is told once
        with pytest.raises(StartRefused, match="heartbeat_seconds"):
            boss.resume(goal, wait=wait)
        told = [note for note in boss.events.notifications() if note["kind"] == "outcome"]
        assert len(told) == notes and boss.due() == [goal]
    assert told[0]["title"] == f"goal {goal} did not go on" and "heartbeat_seconds" in told[0]["body"]


def test_a_start_that_a_person_stopped_waits_for_a_person(sup_settings, monkeypatch):  # noqa: F811
    boss, goal, asked = waiting(sup_settings)
    boss.events.decide(asked, True)
    monkeypatch.setattr(gitops, "create_worktree", lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        boss.resume(goal)
    row = boss.store.goal(goal)
    assert (row["phase"], row["lease_owner"]) == ("approve", None) and boss.due() == []


# --- without a terminal --------------------------------------------------------------------------------

@pytest.mark.parametrize("state,due", [
    ({"phase": "run", "lease_owner": "x", "lease_until": 900}, True),       # its process died
    ({"phase": "run", "lease_owner": "x", "lease_until": 1100}, False),
    ({"phase": "run", "lease_owner": None, "lease_until": None}, False),    # somebody stopped it
    ({"phase": "parked", "lease_owner": None, "wake_at": 999}, True),
    ({"phase": "parked", "lease_owner": None, "wake_at": 1001}, False),
    ({"phase": "halted", "lease_owner": None}, False),
    ({"phase": "halted", "lease_owner": "x", "lease_until": 900}, False),
    ({"phase": "parked", "lease_owner": None, "wake_at": 1001, "cancel_requested": 1000}, True),  # nobody applied it
    ({"phase": "run", "lease_owner": "x", "lease_until": 900, "cancel_requested": 890}, True),
    ({"phase": "run", "lease_owner": "x", "lease_until": 1100, "cancel_requested": 890}, False),
    ({"phase": "halted", "lease_owner": None, "cancel_requested": 890}, False),
    ({"phase": "ready", "lease_owner": None}, False),
])
def test_due_goals_need_nobody(sup_settings, repo, state, due):  # noqa: F811
    store = g.GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: 1000.0)
    boss = Supervisor(sup_settings, store=store, clock=lambda: 1000.0)
    goal, *_rest = make_goal(boss, sup_settings, repo, ONE)
    with store._db() as db:
        db.execute(f"UPDATE goals SET {', '.join(f'{name}=?' for name in state)}", list(state.values()))
    assert boss.due() == [goal] * due


class Once(Roles):
    """``Roles`` whose first executor call runs ``event`` when its work is done."""

    def __init__(self, monkeypatch, event):
        def writer(cwd):
            write_node_file(cwd)
            if len(self.executors) == 1:
                event()

        super().__init__(monkeypatch, writer)


@pytest.mark.parametrize("wait,cut_off,calls", [(True, False, 1), (True, True, 2), (False, True, 1)])
def test_a_goal_in_the_background_goes_on_after_the_machine_slept(sup_settings, monkeypatch, wait, cut_off,  # noqa: F811
                                                                  calls):
    now = [1000.0]
    boss = Supervisor(sup_settings, clock=lambda: now[0])

    def sleep():
        now[0] += 10_000
        if cut_off:  # the heartbeat saw it before the call was over; else the finished work counts
            raise g.CallCancelled

    roles = Once(monkeypatch, sleep)
    goal = boss.submit(ONE, approve=validate_graph(ONE, sup_settings).graph_hash)
    if wait:
        boss.resume(goal, wait=True)
        assert boss.store.goal(goal)["phase"] == "ready"
    else:
        with pytest.raises(g.FenceLost):
            boss.resume(goal)
        assert boss.store.goal(goal)["phase"] == "run" and boss.due() == [goal]
    assert len(roles.executors) == calls


def test_a_lease_that_is_lost_each_time_is_for_a_person(sup_settings, monkeypatch):  # noqa: F811
    now, starts, real = [1000.0], [], gitops.create_worktree
    boss = Supervisor(sup_settings, clock=lambda: now[0])

    def slow(*args, **kwargs):
        now[0] += 10_000
        starts.append(now[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(gitops, "create_worktree", slow)
    goal = boss.submit(ONE, approve=validate_graph(ONE, sup_settings).graph_hash)
    with pytest.raises(g.FenceLost):
        boss.resume(goal, wait=True)
    assert len(starts) == supervisor.WAKES and boss.due() == [goal]
    assert f"ah goal resume {goal}" in boss.events.notifications()[0]["body"]


@pytest.mark.parametrize("wait", [True, False])
def test_a_shutdown_does_not_stop_a_goal_in_the_background(sup_settings, monkeypatch, wait):  # noqa: F811
    now = [1000.0]
    boss = Supervisor(sup_settings, clock=lambda: now[0])
    Once(monkeypatch, lambda: (_ for _ in ()).throw(SystemExit(143)))
    goal = boss.submit(ONE, approve=validate_graph(ONE, sup_settings).graph_hash)
    with pytest.raises(SystemExit):
        boss.resume(goal, wait=wait)
    assert boss.store.goal(goal)["phase"] == "run" and boss.due() == []
    now[0] += 10_000
    assert boss.due() == ([goal] if wait else [])  # a person who sends SIGTERM to a command stops the goal
    boss.resume(goal)
    assert boss.store.goal(goal)["phase"] == "ready"


def test_a_cancel_that_a_dead_process_did_not_apply_is_applied(sup_settings, monkeypatch, started):  # noqa: F811
    now = [1000.0]
    boss = Supervisor(sup_settings, clock=lambda: now[0])
    roles = Once(monkeypatch, lambda: (_ for _ in ()).throw(SystemExit(143)))
    goal = boss.submit(ONE, approve=validate_graph(ONE, sup_settings).graph_hash)
    with pytest.raises(SystemExit):
        boss.resume(goal, wait=True)
    assert boss.store.request_cancel(goal) and boss.due() == []  # the lease of the dead process still counts
    now[0] += 10_000
    assert boss.due() == [goal]
    job = {"state": "cancelled", "started": 0, "cancel_requested": time.time() + 60, "log": "x"}
    monkeypatch.setattr(jobs, "status", lambda settings, name: job if name.endswith(".r1") else None)
    assert supervisor.wake(sup_settings, goal) == f"{goal}.r2"
    boss.resume(goal, wait=True)
    assert boss.store.goal(goal)["phase"] == "cancelled" and boss.due() == [] and len(roles.executors) == 1


def test_what_counts_as_progress(repo, isolated_home, monkeypatch):
    settings, now, graph = no_waiting(repo), [1000.0], graph_of(node("a", ["a"]))
    boss = Supervisor(settings, clock=lambda: now[0])
    Stops(monkeypatch, {0: quota(1500.0)})
    goal = boss.submit(graph, approve=validate_graph(graph, settings).graph_hash)
    assert boss.store.progressed(goal) == 0
    boss.resume(goal)
    assert boss.store.goal(goal)["phase"] == "parked" and boss.store.progressed(goal) == 1000
    now[0] = 1501.0
    boss.resume(goal)
    assert boss.store.goal(goal)["phase"] == "ready" and boss.store.progressed(goal) == 1501


def test_a_goal_in_the_background_waits_for_the_quota_without_a_limit(repo, isolated_home, monkeypatch):
    settings, now = no_waiting(repo), [1000.0]
    boss = Supervisor(settings, clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    Stops(monkeypatch, {0: quota(1500.0)})
    goal = boss.submit(ONE, approve=validate_graph(ONE, settings).graph_hash)
    boss.resume(goal, wait=True)
    assert boss.store.goal(goal)["phase"] == "ready" and 1500 <= now[0] < 1502


def test_a_goal_that_gets_somewhere_is_woken_again(sup_settings, started, monkeypatch):  # noqa: F811
    known = {f"g1.r{n}": {"state": "lost", "started": 100 * n, "log": f"log{n}"} for n in (1, 2, 3)}
    monkeypatch.setattr(jobs, "status", lambda settings, name: known.get(name))
    monkeypatch.setattr(g.GraphStore, "progressed", lambda self, goal: 150)
    assert supervisor.wake(sup_settings, "g1") == "g1.r4"
    known["g1.r4"] = {"state": "lost", "started": 400, "log": "log4"}
    assert supervisor.wake(sup_settings, "g1") is None  # three since
    known["g1.r4"]["state"] = "cancelled"
    monkeypatch.setattr(g.GraphStore, "progressed", lambda self, goal: 500)
    assert supervisor.wake(sup_settings, "g1") is None and len(started) == 1


def test_a_cancelled_job_holds_its_goal_until_somebody_takes_it(sup_settings, started, monkeypatch):  # noqa: F811
    boss, goal, _asked = waiting(sup_settings)
    job = {"state": "cancelled", "started": 0, "cancel_requested": time.time(), "log": "x"}
    monkeypatch.setattr(jobs, "status", lambda settings, name: job if name.endswith(".r1") else None)
    assert supervisor.wake(sup_settings, goal) is None
    boss.store.release(boss.store.claim(goal, "a person", 60))
    assert supervisor.wake(sup_settings, goal) == f"{goal}.r2"


def test_a_job_that_never_got_a_process_is_passed_over(sup_settings, started):  # noqa: F811
    (jobs.jobs_dir(sup_settings) / "g1.r1.json").touch()
    assert supervisor.wake(sup_settings, "g1") == "g1.r2"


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


def test_the_service_shows_what_goals_say_and_no_answered_question(sup_settings, started, monkeypatch):  # noqa: F811
    boss, goal, asked = waiting(sup_settings)
    boss.events.decide(asked, True)
    monkeypatch.setattr(jobs, "status", lambda settings, name: {"state": "lost", "started": 0, "log": "x"}
                        if name[-1] in "123" else None)
    shown = []
    service = serve.Service(sup_settings, desktop=lambda title, body: shown.append(title), log=lambda line: None)
    for _round in range(2):
        service.run_once(github=False)
        assert shown == [f"goal {goal} does not go on by itself"] and started == []


def test_one_goal_that_fails_does_not_hold_up_the_others(sup_settings, monkeypatch):  # noqa: F811
    goals = []
    for _ in range(2):
        boss, goal, asked = waiting(sup_settings)
        boss.events.decide(asked, True)
        goals.append(goal)
    first, lines = boss.due()[0], []
    monkeypatch.setattr(supervisor, "wake", lambda settings, goal: 1 / 0 if goal == first else "job")
    serve.Service(sup_settings, desktop=None, log=lines.append).run_once(github=False)
    assert "ZeroDivisionError" in lines[0] and "goes on in the background (job job)" in lines[1] and len(goals) == 2


def test_a_desktop_text_is_never_a_part_of_the_script(monkeypatch):
    found = []
    monkeypatch.setattr(serve.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(serve.subprocess, "run", lambda command, **options: found.append(command))
    NOTIFY('kế hoạch "x"\u202e', "dòng một \\\ndòng hai\x1b[2J")
    [command] = found
    assert command[0] == "osascript" and command[-2:] == [
        'ah: kế hoạch "x"\\u202e', "dòng một \\\ndòng hai\\x1b[2J"]
    assert "kế" not in "".join(command[:-2])
    for error in (OSError("no osascript"), subprocess.TimeoutExpired("osascript", 10)):
        monkeypatch.setattr(serve.subprocess, "run", lambda *args, error=error, **options: (_ for _ in ()).throw(error))
        NOTIFY("title", "body")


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


def test_a_person_reads_the_whole_plan_before_the_answer(sup_settings, started, tty, monkeypatch, capsys):  # noqa: F811
    task = "đo tốc độ\u202e, rồi sửa"
    graph = graph_of(*({**node(name, [f"src/{name}"]), "task": task, "done_when": "xong"} for name in "abcd"))
    validated = validate_graph(graph, sup_settings)
    boss, goal, asked = waiting(sup_settings, graph)
    with boss.events._db() as db:
        detail = boss.events.approval(asked)["detail"] | {"summary": cli._graph_text(validated)}
        db.execute("UPDATE approvals SET detail=?", (json.dumps(detail),))
    lines = cli._graph_text(validated).splitlines()
    assert len(lines) > 12 and '    task: "đo tốc độ\\u202e, rồi sửa"' in lines
    assert cli.main(["notifications"]) == 0
    out = capsys.readouterr().out
    assert all(line in out for line in lines)

    for typed in ("", "y", "yes"):
        seen = []
        monkeypatch.setattr(hostexec, "read_tty_line", lambda question, typed=typed, seen=seen: seen.append(
            capsys.readouterr().out) or typed)
        if typed == "yes":
            assert cli.main(["approve", asked]) == 0
        else:
            with pytest.raises(SystemExit, match="still waits"):
                cli.main(["approve", asked])
            assert boss.events.approval(asked)["status"] == "pending" and started == []
        assert all(line in seen[0] for line in lines)  # before the question
    assert [name for name, *_ in started] == [f"{goal}.r1"]


def test_an_agent_cannot_approve_a_goal(sup_settings, started, monkeypatch):  # noqa: F811
    boss, _goal, asked = waiting(sup_settings)
    monkeypatch.setenv("AGENT_HARNESS_SURFACE", "mcp")
    with pytest.raises(SystemExit, match="for a person"):
        cli.main(["approve", asked])
    assert boss.events.approval(asked)["status"] == "pending" and started == []


@pytest.mark.parametrize("error,status", [(KeyboardInterrupt(), "cancelled"), (OSError("disk full"), "blocked")])
def test_a_planning_run_that_stops_says_so(sup_settings, monkeypatch, error, status):  # noqa: F811
    monkeypatch.setattr(planner, "propose", lambda *args, **kwargs: (_ for _ in ()).throw(error))
    with pytest.raises(type(error)):
        cli.cmd_orchestrate(cli.build_parser().parse_args(["orchestrate", "add one"]), sup_settings)
    [run] = (sup_settings.state_dir / "runs").glob("plan-*/run.json")
    assert json.loads(run.read_text())["status"] == status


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


def test_a_graph_with_its_hash_runs_in_the_background(sup_settings, started, tmp_path, capsys):  # noqa: F811
    file = tmp_path / "graph.json"
    file.write_text(json.dumps(ONE))
    for wrong in ([], ["--approve", "no"]):  # a graph file is approved with its hash, also here
        assert cli.main(["orchestrate", "--detach", "--graph", str(file), *wrong]) == 2
    boss = Supervisor(sup_settings)
    assert boss.store.unfinished() == [] and boss.events.approvals() == [] and started == []
    digest = capsys.readouterr().out.splitlines()[-1]
    assert cli.main(["orchestrate", "--detach", "--graph", str(file), "--approve", digest]) == 0
    row = the_goal(sup_settings)
    assert (row["approved_hash"], row["approval_mode"]) == (digest, "cli_flag")
    assert [name for name, *_ in started] == [f"{row['id']}.r1"]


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
