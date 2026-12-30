import json
import signal
import subprocess
import threading
from types import SimpleNamespace

import pytest
from test_supervisor import Roles, approve_hash, graph_of, node, reload, write_node_file

from agent_harness import cli, gitops, integrate, pipeline, testbox
from agent_harness import supervisor as supervisors
from agent_harness.core import graph as g
from agent_harness.core import hostexec, quarantine, sandbox
from conftest import git

pytestmark = pytest.mark.usefixtures("stand_in_sandbox")
GRAPH = graph_of(node("a", ["a"]))
TEST_PHASES = ("goal_baseline", "round", "integrate", "final")


def forbidden(*args, **kwargs):
    pytest.fail("goal reached a host test or approval path")


def audit(run_dir):
    return [json.loads(line) for line in (run_dir / "sandbox.jsonl").read_text().splitlines()]


def snapshot(store, goal):
    return (store.goal(goal), store.nodes(goal), store.attempts(goal), store.effects(goal), store.events(goal))


def released(before, now):
    """The same state after the runner gave up its lease, and nothing else."""
    goal, *rest = before
    assert goal["lease_owner"] is not None
    return ({**goal, "lease_owner": None, "lease_until": None, "idle_since": now}, *rest)


@pytest.fixture
def goal_case(repo, monkeypatch):
    settings = reload(repo, baseline=True)
    now = [1000.0]

    def clock():
        return now[0]

    runner = supervisors.Supervisor(settings, clock=clock, owner="first")
    roles = Roles(monkeypatch, write_node_file)
    return SimpleNamespace(settings=settings, now=now, runner=runner, store=runner.store, roles=roles,
                           start=lambda: runner.start(GRAPH, approve=approve_hash(GRAPH, settings)),
                           next_runner=lambda: supervisors.Supervisor(settings, clock=clock, owner="next"))


def phase_of(case, tree):
    goal = case.runner.last_goal
    if tree == integrate.integration_names(case.settings, goal)[0]:
        phase = case.store.goal(goal)["phase"]
        return {g.RUN: "goal_baseline", g.INTEGRATE: "integrate", g.FINAL_VERIFY: "final"}[phase]
    if tree.name == "wt":
        return "sample"
    return "round" if (tree / "a/mod.py").exists() or (tree / "a-fix/mod.py").exists() else "baseline"


def completed(output=b"", code=0):
    return sandbox.ExecResult("completed", code, output, backend="stand-in", admitted=True, bytes_seen=len(output))


def test_all_goal_tests_are_sandboxed_and_audited(goal_case, monkeypatch):
    case = goal_case
    seen = []
    secret = "planted-value-for-sandbox-log"
    monkeypatch.setenv("GITHUB_TOKEN", secret)
    monkeypatch.setattr(hostexec, "permission", forbidden)
    monkeypatch.setattr(hostexec, "request_run_approval", forbidden)
    monkeypatch.setattr(hostexec, "report_lines", forbidden)
    monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(run=forbidden))

    def run(settings, tree, command, *, cancel, **kwargs):
        phase = phase_of(case, tree)
        assert cancel is not None and not cancel.is_set()
        if phase == "sample":
            assert not (tree / "a/mod.py").exists()
        seen.append(phase)
        if phase == "integrate" and seen.count("integrate") == 1:
            return completed(f"FAILED t::test_a - {secret}\n".encode(), code=1)
        return completed(b"1 passed\n")

    monkeypatch.setattr(testbox, "run", run)
    goal = case.start()
    runs = case.settings.state_dir / "runs"
    goal_run = runs / f"{goal}.supervisor"
    assert case.store.goal(goal)["phase"] == g.READY
    assert seen == ["goal_baseline", "baseline", "round", "integrate", "sample", "round", "integrate", "final"]
    assert [line["phase"] for line in audit(goal_run)] == ["goal_baseline", "integrate", "integrate", "final"]
    for node_id in ("a", "a-fix"):
        assert [line["phase"] for line in audit(runs / g.attempt_name(goal, node_id, 1))] == ["baseline", "round"]
    assert not (goal_run / "run.json").exists()
    log = (goal_run / "integrate.a.a1.log").read_text()
    assert "FAILED t::test_a" in log and secret not in log


def test_unavailable_sandbox_with_baseline_disabled(repo, monkeypatch):
    settings = reload(repo, baseline=False)
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: "sandbox unavailable")
    monkeypatch.setattr(pipeline, "run_role", forbidden)
    monkeypatch.setattr(testbox, "run", forbidden)
    runner = supervisors.Supervisor(settings)
    goal = runner.start(GRAPH, approve=approve_hash(GRAPH, settings))
    assert runner.store.node(goal, "a")["status"] == g.ENV_BLOCKED
    attempt = settings.state_dir / "runs" / g.attempt_name(goal, "a", 1)
    assert [line["reason"] for line in audit(attempt)] == ["sandbox unavailable"]


def test_heartbeat_covers_the_goal_baseline(goal_case, monkeypatch):
    case = goal_case
    inside, renewed = threading.Event(), threading.Event()
    ttl = case.runner._ttl()
    lease_until = []

    def heartbeat(fence, stop):
        if inside.wait(30):
            case.now[0] += ttl / 2
            if case.runner._beat(fence):
                lease_until.append(case.store.goal(fence.goal)["lease_until"])
        renewed.set()
        stop.wait(30)

    def run(settings, tree, command, *, cancel, **kwargs):
        if phase_of(case, tree) == "goal_baseline":
            first_expiry = case.store.goal(case.runner.last_goal)["lease_until"]
            inside.set()
            assert renewed.wait(30)
            case.now[0] = first_expiry + 1
            assert lease_until and lease_until[0] > case.now[0] and not cancel.is_set()
        return completed()

    monkeypatch.setattr(case.runner, "_heartbeat", heartbeat)
    monkeypatch.setattr(testbox, "run", run)
    assert case.store.goal(case.start())["phase"] == g.READY


@pytest.mark.parametrize("phase", TEST_PHASES)
def test_lease_lost_during_tests_is_resumable(goal_case, monkeypatch, phase):
    case = goal_case
    at_cancel = []

    def run(settings, tree, command, *, cancel, **kwargs):
        if at_cancel or phase_of(case, tree) != phase:
            return completed()
        goal = case.runner.last_goal
        row = case.store.goal(goal)
        fence = g.Fence(goal, case.runner.owner, row["lease_token"])
        at_cancel.append(snapshot(case.store, goal))
        case.now[0] = row["lease_until"] + 1
        assert not case.runner._beat(fence)
        assert cancel.is_set()
        return sandbox.ExecResult("cancelled", backend="stand-in", admitted=True)

    monkeypatch.setattr(testbox, "run", run)
    with pytest.raises(g.LeaseLost):
        case.start()
    goal = case.runner.last_goal
    before, = at_cancel
    assert snapshot(case.store, goal) == before
    branch = integrate.integration_names(case.settings, goal)[1]
    assert git(case.settings.root, "rev-parse", branch) == before[0]["verified_head"]
    calls = len(case.roles.calls)
    assert case.next_runner().resume(goal) == goal
    assert case.store.goal(goal)["phase"] == g.READY
    if phase in ("integrate", "final"):
        assert len(case.roles.calls) == calls


@pytest.mark.parametrize("role", ["executor", "reviewer"])
def test_lease_lost_during_a_model_call_ends_the_attempt(goal_case, monkeypatch, role):
    case = goal_case
    call = pipeline.run_role

    def lose_lease(*args, **kwargs):
        result = call(*args, **kwargs)
        if (args[1] == "reviewer") != (role == "reviewer"):
            return result
        result.text = "not a verdict"
        monkeypatch.setattr(pipeline, "run_role", call)
        goal = case.runner.last_goal
        row = case.store.goal(goal)
        case.now[0] = row["lease_until"] + 1
        assert not case.runner._beat(g.Fence(goal, case.runner.owner, row["lease_token"]))
        return result

    monkeypatch.setattr(pipeline, "run_role", lose_lease)
    with pytest.raises(g.LeaseLost):
        case.start()
    goal = case.runner.last_goal
    [attempt] = case.store.attempts(goal)
    assert attempt["status"] == "running"
    assert len(case.roles.calls) == (1 if role == "executor" else 2)
    if role == "executor":  # nothing was committed
        assert git(case.settings.root, "rev-parse", attempt["branch"]) == attempt["base_sha"]
    assert case.next_runner().resume(goal) == goal
    row = case.store.goal(goal)
    assert row["phase"] == g.READY and row["usage"]["executor_calls"] == 2  # the discarded calls count
    assert row["usage"]["reviewer_calls"] == (1 if role == "executor" else 2)


def test_quarantine_found_after_the_claim_parks_the_goal(goal_case, monkeypatch):
    case = goal_case
    blocked = []

    def interrupt(settings, tree, command, **kwargs):
        if phase_of(case, tree) == "round":
            raise KeyboardInterrupt
        return completed()

    monkeypatch.setattr(testbox, "run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        case.start()
    goal = case.runner.last_goal
    assert case.store.goal(goal)["lease_owner"] is None
    runner = case.next_runner()
    claim, check = runner.store.claim, gitops.check_quarantine

    def claim_after_a_late_test(*args):
        fence = claim(*args)
        blocked.append(None)
        return fence

    def check_quarantine(tree):
        if blocked:
            raise gitops.SandboxQuarantineError("late test")
        return check(tree)

    monkeypatch.setattr(runner.store, "claim", claim_after_a_late_test)
    monkeypatch.setattr(gitops, "check_quarantine", check_quarantine)
    monkeypatch.setattr(testbox, "run", forbidden)
    before = case.store.nodes(goal), case.store.attempts(goal)
    assert runner.resume(goal) == goal
    row = case.store.goal(goal)
    assert row["phase"] == g.HALTED and "late test" in row["status"]
    assert (case.store.nodes(goal), case.store.attempts(goal)) == before


@pytest.mark.parametrize("phase", TEST_PHASES)
def test_goal_cli_forwards_sigterm_after_test_cleanup(goal_case, monkeypatch, tmp_path, phase):
    case = goal_case
    at_signal = []
    graph_file = tmp_path / "graph.json"
    graph_file.write_text(json.dumps(GRAPH))
    args = cli.build_parser().parse_args(
        ["orchestrate", "--graph", str(graph_file), "--approve", approve_hash(GRAPH, case.settings)])
    next_runner = case.next_runner()
    monkeypatch.setattr(supervisors, "Supervisor", lambda settings: case.runner)

    def run(settings, tree, command, *, cancel, **kwargs):
        if phase_of(case, tree) == phase:
            at_signal.append(snapshot(case.store, case.runner.last_goal))
            signal.raise_signal(signal.SIGTERM)
            assert cancel.is_set()
            return sandbox.ExecResult("cancelled", backend="stand-in", admitted=True)
        return completed()

    monkeypatch.setattr(testbox, "run", run)
    previous = signal.signal(signal.SIGTERM, forbidden)
    sigint = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(pipeline._PipelineTerminated) as stopped:
            args.func(args, case.settings)
        assert stopped.value.code == 128 + signal.SIGTERM
        assert signal.getsignal(signal.SIGTERM) is forbidden and signal.getsignal(signal.SIGINT) is sigint
    finally:
        signal.signal(signal.SIGTERM, previous)
    goal = case.runner.last_goal
    before, = at_signal
    branch = integrate.integration_names(case.settings, goal)[1]
    assert snapshot(case.store, goal) == released(before, case.now[0])
    assert git(case.settings.root, "rev-parse", branch) == before[0]["verified_head"]
    name = g.attempt_name(goal, "a", 1) if phase == "round" else f"{goal}.supervisor"
    run_dir = case.settings.state_dir / "runs" / name
    assert [(line["phase"], line["status"]) for line in audit(run_dir)][-1] == (phase, "cancelled")
    if phase == "round":
        assert json.loads((run_dir / "run.json").read_text())["tests_location"] == "sandbox (stand-in)"
    monkeypatch.setattr(testbox, "run", lambda *args, **kwargs: completed())
    assert next_runner.resume(goal) == goal
    row = case.store.goal(goal)
    assert row["phase"] == g.READY and row["baseline"]["outcome"] == "passed"


@pytest.mark.parametrize("backend_error", [False, True])
def test_sigterm_preserves_the_sandbox_exception(goal_case, monkeypatch, backend_error):
    case = goal_case
    forwarded = []

    def terminate(signum, frame):
        run_dir = case.settings.state_dir / "runs" / f"{case.runner.last_goal}.supervisor"
        forwarded.append((signum, len(audit(run_dir)), (run_dir / "baseline.tests.log").exists()))
        pipeline.stop_goal(signum, frame)

    def run(settings, tree, command, *, cancel, **kwargs):
        signal.raise_signal(signal.SIGTERM)
        assert cancel.is_set()
        if backend_error:
            raise RuntimeError("backend error")
        return sandbox.ExecResult("blocked", reason="cleanup unconfirmed", quarantined=True, admitted=True)

    monkeypatch.setattr(testbox, "run", run)
    previous = signal.signal(signal.SIGTERM, forbidden)
    sigint = signal.getsignal(signal.SIGINT)
    try:
        with pipeline.pipeline_sigterm(terminate):
            if backend_error:
                with pytest.raises(RuntimeError, match="backend error"):
                    case.start()
            else:
                with pytest.raises(gitops.SandboxQuarantineError, match="cleanup unconfirmed"):
                    case.start()
        assert forwarded == [(signal.SIGTERM, 1, True)]
        assert signal.getsignal(signal.SIGTERM) is forbidden and signal.getsignal(signal.SIGINT) is sigint
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_resume_cli_forwards_sigterm_while_merging(goal_case, monkeypatch):
    case = goal_case
    at_signal = []

    def run(settings, tree, command, *, cancel, **kwargs):
        if phase_of(case, tree) != "integrate":
            return completed()
        if not at_signal:
            at_signal.append(None)
            raise KeyboardInterrupt
        at_signal.append(snapshot(case.store, case.runner.last_goal))
        signal.raise_signal(signal.SIGTERM)
        assert cancel.is_set()
        return sandbox.ExecResult("cancelled", backend="stand-in", admitted=True)

    monkeypatch.setattr(testbox, "run", run)
    with pytest.raises(KeyboardInterrupt):
        case.start()
    goal = case.runner.last_goal
    assert case.store.goal(goal)["lease_owner"] is None
    next_runner = case.next_runner()
    monkeypatch.setattr(supervisors, "Supervisor", lambda settings: next_runner)
    args = cli.build_parser().parse_args(["goal", "resume", goal])
    previous = signal.signal(signal.SIGTERM, forbidden)
    try:
        with pytest.raises(pipeline._PipelineTerminated):
            args.func(args, case.settings)
        assert signal.getsignal(signal.SIGTERM) is forbidden
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert snapshot(case.store, goal) == released(at_signal[-1], case.now[0])
    assert case.store.node(goal, "a")["status"] == g.MERGING
    assert len(case.roles.calls) == 2


@pytest.mark.parametrize("phase", (*TEST_PHASES, "sample"))
def test_quarantine_parks_the_goal_until_release(goal_case, monkeypatch, tmp_path, phase):
    case = goal_case
    records = tmp_path / "records"
    records.mkdir(mode=0o700)
    blocked = []

    def blocking_records(tree=None):
        return quarantine.blocking_records(records) if tree is None else quarantine.check(records, tree)

    def git_run(argv, *, cwd, **kwargs):
        for tree in blocked:
            assert cwd != tree and str(tree) not in argv
        return subprocess.run(argv, cwd=cwd, **kwargs)

    def run(settings, tree, command, *, execution_id, **kwargs):
        current = phase_of(case, tree)
        if phase == "sample" and current == "integrate":
            if case.store.node(case.runner.last_goal, "a")["status"] == g.MERGING:
                return completed(b"FAILED t::test_a - failure\n", code=1)
        if not blocked and current == phase:
            record = quarantine.begin(records, tree, execution_id, "a" * 64, write_roots=(tree,))
            quarantine.finish(record, reason="cleanup unconfirmed")
            blocked.append(tree)
            return sandbox.ExecResult("blocked", reason="cleanup unconfirmed", quarantined=True, admitted=True)
        return completed()

    monkeypatch.setattr(testbox, "blocking_records", blocking_records)
    monkeypatch.setattr(gitops, "subprocess",
                        SimpleNamespace(run=git_run, CalledProcessError=subprocess.CalledProcessError))
    monkeypatch.setattr(testbox, "run", run)
    if phase == "goal_baseline":
        with pytest.raises(gitops.SandboxQuarantineError, match="cleanup unconfirmed") as caught:
            case.start()
        goal = case.runner.last_goal
        tree, = blocked
        assert str(tree) in str(caught.value) and tree.is_dir()
        assert case.store.goal(goal) is None and case.roles.calls == []
        branch = integrate.integration_names(case.settings, goal)[1]
        assert git(case.settings.root, "rev-parse", branch)
        with pytest.raises(supervisors.StartRefused, match="no goal"):
            case.next_runner().resume(goal)
        quarantine.release(blocking_records(tree)[0], "checked")
        monkeypatch.setattr(testbox, "run", lambda *args, **kwargs: completed())
        assert case.store.goal(case.start())["phase"] == g.READY
        return

    goal = case.start()
    row = case.store.goal(goal)
    assert row["phase"] == g.HALTED and row["status"].startswith("blocked:sandbox_quarantine: cleanup unconfirmed")
    node_id = "a-fix" if phase == "sample" else "a"
    statuses = {"round": g.PENDING, "sample": g.PENDING, "integrate": g.MERGING, "final": g.DONE}
    assert case.store.node(goal, node_id)["status"] == statuses[phase]
    attempt = case.store.attempt(goal, node_id, 1)
    assert attempt["status"] == ("blocked" if phase in ("round", "sample") else "ready")
    assert row["usage"]["executor_calls"] == 1
    assert attempt["usage"]["executor_calls"] == (0 if phase == "sample" else 1)
    assert row["lease_owner"] is None
    before = snapshot(case.store, goal)
    with pytest.raises(gitops.SandboxQuarantineError, match="cleanup unconfirmed"):
        case.next_runner().resume(goal)
    assert snapshot(case.store, goal) == before
    quarantine.release(blocking_records(blocked.pop())[0], "checked")
    monkeypatch.setattr(testbox, "run", lambda *args, **kwargs: completed())
    calls = len(case.roles.calls)
    assert case.next_runner().resume(goal) == goal
    assert case.store.goal(goal)["phase"] == g.READY
    if phase in ("integrate", "final"):
        assert len(case.roles.calls) == calls
