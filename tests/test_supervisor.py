import json
import os
import signal
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_harness import budget, config, engines, gitops, integrate, pipeline, testbox
from agent_harness.core import graph as g
from agent_harness.core.graph import GraphStore
from agent_harness.decompose import validate_graph
from agent_harness.supervisor import ApprovalRefused, StartRefused, Supervisor
from conftest import TAMPER_MODES, git, tamper_git_dir

APPROVE = json.dumps({"verdict": "approve", "issues": []})
CHANGES = json.dumps({"verdict": "changes", "issues": [
    {"severity": "blocking", "file": "a/mod.py", "line": 1, "problem": "wrong value", "fix": "use 7"}]})
USAGE = {"input": 10, "output": 5, "cached": 20, "total": None}  # 17 quota tokens

pytestmark = pytest.mark.usefixtures("stand_in_sandbox")


def write_config(repo, home, *, tests="true", baseline=False, supervisor=""):
    home.mkdir(parents=True, exist_ok=True)
    models = ["gpt-6.1-sol", "gpt-6-astra", "gpt-6-luna", "sonnet", "fable", "haiku"]
    (home / "config.toml").write_text(
        "[models]\nallowed = " + json.dumps(models) + "\n" + supervisor)
    project = repo / ".agent-harness"
    project.mkdir(exist_ok=True)
    (project / "config.toml").write_text(
        f"[tests]\ncommand = {json.dumps(tests)}\nbaseline = {str(baseline).lower()}\n")


@pytest.fixture
def sup_settings(repo, isolated_home):
    write_config(repo, isolated_home)
    return config.load(repo)


def reload(repo, **kwargs):
    write_config(repo, config.user_dir(), **kwargs)
    return config.load(repo)


def no_waiting(repo):
    """Settings with which a goal that parks for quota ends its process at once."""
    return reload(repo, supervisor="[supervisor]\npark_hold = 0\n")


def node(node_id, write_set, deps=(), **extra):
    return {"id": node_id, "kind": "code", "task": f"do {node_id}", "deps": list(deps),
            "params": {"write_set": write_set}, **extra}


def graph_of(*nodes):
    return {"goal_summary": "demo", "contract": "keep it small", "nodes": list(nodes)}


def approve_hash(graph, settings):
    return validate_graph(graph, settings).graph_hash


def node_of(cwd):
    return cwd.name.split(".")[1]


class Roles:
    """Fake ``pipeline.run_role``: executors run ``writer(cwd)``, the reviewer approves."""

    def __init__(self, monkeypatch, writer, *, usage=None, capped=False):
        self.calls = []
        self.writer = writer
        self.usage = usage
        self.capped_after = capped
        monkeypatch.setattr(pipeline, "run_role", self)

    def __call__(self, settings, role, prompt, *, cwd=None, schema=None, **kwargs):
        self.calls.append((role, kwargs, cwd))
        if role == "reviewer":
            text = APPROVE
        else:
            self.writer(cwd)
            text = "done"
        return engines.CallResult(ok=True, text=text, role=role, model="fake", account="t", seconds=0,
                                  log_path=None, usage=self.usage or engines.empty_usage(),
                                  capped=self.capped_after and role != "reviewer")

    @property
    def executors(self):
        return [call for call in self.calls if call[0] != "reviewer"]


class Stops(Roles):
    """``Roles`` whose calls with these numbers (from 0) raise; an executor has written half of its work by then."""

    def __init__(self, monkeypatch, stops, *, verdicts=()):
        super().__init__(monkeypatch, write_node_file)
        self.stops, self.verdicts, self.prompts = stops, list(verdicts), []

    def __call__(self, settings, role, prompt, *, cwd=None, **kwargs):
        self.prompts.append(prompt)
        if stop := self.stops.get(len(self.prompts) - 1):
            self.calls.append((role, kwargs, cwd))
            if role != "reviewer":
                (cwd / node_of(cwd)).mkdir(exist_ok=True)
                (cwd / node_of(cwd) / "half.py").write_text("HALF = 1\n")
            raise stop
        result = super().__call__(settings, role, prompt, cwd=cwd, **kwargs)
        if role == "reviewer" and self.verdicts:
            result.text = self.verdicts.pop(0)
        return result

    @property
    def order(self):
        """``executor a1``, ``reviewer a1``, ...: who was called for which attempt."""
        return [f"{role} {cwd.name.rsplit('.', 1)[1]}" for role, _kwargs, cwd in self.calls]


def write_node_file(cwd):
    """A file in the directory with the node's name; a fix node writes next to it."""
    name = node_of(cwd)
    directory = cwd / name.removesuffix("-fix")
    directory.mkdir(exist_ok=True)
    (directory / ("fix.py" if name.endswith("-fix") else "mod.py")).write_text(f"VALUE = {len(os.listdir(cwd))}\n")


def run_goal(settings, graph, **kwargs):
    supervisor = Supervisor(settings)
    goal = supervisor.start(graph, approve=approve_hash(graph, settings), **kwargs)
    return supervisor, goal, supervisor.store.goal(goal)


def patient(settings, on_sleep=lambda now: None):
    """A supervisor whose clock only moves while it sleeps; returns it and the clock (a list with one number)."""
    now = [1000.0]

    def sleep(seconds):
        assert 0 < seconds <= 1  # a cancel is seen within a second
        now[0] += seconds
        on_sleep(now[0])

    return Supervisor(settings, clock=lambda: now[0], sleep=sleep), now


def merge_effects(supervisor, goal):
    return {effect["key"]: effect for effect in supervisor.store.effects(goal) if effect["kind"] == "merge"}


TWO = graph_of(node("a", ["a"]), node("b", ["b"]))


def test_two_disjoint_nodes_merge_and_main_untouched(sup_settings, monkeypatch, repo):
    Roles(monkeypatch, write_node_file)
    main_before = git(repo, "rev-parse", "main")
    log_before = git(repo, "log", "--format=%H", "main")
    supervisor, goal, row = run_goal(sup_settings, TWO)
    assert git(repo, "rev-parse", "main") == main_before and git(repo, "log", "--format=%H", "main") == log_before
    assert row["phase"] == "ready"
    effects = merge_effects(supervisor, goal)
    assert {key: effect["state"] for key, effect in effects.items()} == {
        f"merge:{goal}.a": "verified", f"merge:{goal}.b": "verified"}
    branch = f"harness/{goal}"
    assert git(repo, "rev-parse", branch) == row["verified_head"]
    tree = git(repo, "ls-tree", "-r", "--name-only", branch).splitlines()
    assert "a/mod.py" in tree and "b/mod.py" in tree
    for effect in effects.values():
        assert gitops.is_ancestor(repo, effect["sha"], branch)
    assert all(node["status"] == "done" for node in supervisor.store.nodes(goal))


def test_dependent_base_contains_dependency_merge(sup_settings, monkeypatch, repo):
    Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"]), node("b", ["b"], deps=["a"])))
    assert row["phase"] == "ready"
    merge_a = supervisor.store.effect(f"merge:{goal}.a")["sha"]
    attempt_b = supervisor.store.attempt(goal, "b", 1)
    assert attempt_b["base_sha"] == merge_a
    assert gitops.is_ancestor(repo, merge_a, attempt_b["base_sha"])


def test_approve_wrong_hash_refuses_and_prints_hash(sup_settings, monkeypatch):
    roles = Roles(monkeypatch, write_node_file)
    supervisor = Supervisor(sup_settings)
    expected = approve_hash(TWO, sup_settings)
    for approve in (None, "0" * 64):
        with pytest.raises(ApprovalRefused) as refused:
            supervisor.start(TWO, approve=approve)
        assert refused.value.graph_hash == expected and expected in str(refused.value)
    assert roles.calls == []
    with supervisor.store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM goals").fetchone()[0] == 0


def test_refuses_empty_model_allowlist(repo, isolated_home, monkeypatch):
    isolated_home.mkdir(parents=True, exist_ok=True)
    settings = config.load(repo)
    roles = Roles(monkeypatch, write_node_file)
    with pytest.raises(StartRefused, match="allowed"):
        Supervisor(settings).start(TWO, approve="x")
    assert roles.calls == []


def test_integration_test_failure_aborts_and_creates_fix_node(sup_settings, monkeypatch, repo):
    Roles(monkeypatch, write_node_file)
    real = integrate.run_tests_outcome
    seen = []

    def failing_once(settings, cwd, log, override=None, **kwargs):
        seen.append(cwd)
        if len(seen) == 1:
            log.write_text("FAILED tests/test_x.py::test_a - boom\n")
            return pipeline.TestOutcome("failed", "1 failed")
        return real(settings, cwd, log, override, **kwargs)

    monkeypatch.setattr(integrate, "run_tests_outcome", failing_once)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"])))
    nodes = {node["id"]: node for node in supervisor.store.nodes(goal)}
    assert nodes["a"]["status"] == "failed" and nodes["a-fix"]["kind"] == "fix"
    assert nodes["a-fix"]["replaces"] == "a" and nodes["a-fix"]["status"] == "done"
    # the failed merge left no trace: the effect for "a" never reached verified, history was not rewritten
    assert supervisor.store.effect(f"merge:{goal}.a")["state"] == "started"
    assert git(repo, "rev-parse", "main") == row["base_sha"]
    worktree = integrate.integration_names(sup_settings, goal)[0]
    merge_head = git(worktree, "rev-parse", "--git-dir") + "/MERGE_HEAD"
    assert not (worktree / ".git").is_dir() and not os.path.exists(merge_head)
    assert row["phase"] == "ready"


@pytest.mark.parametrize("mode", TAMPER_MODES)
def test_an_attempt_that_rewrites_dot_git_is_blocked_and_never_merged(sup_settings, monkeypatch, repo, tmp_path, mode):
    """B2: an executor changes its worktree's ``.git``. The attempt ends ``blocked`` (never ``ready``), the node is
    ``env_blocked``, nothing is merged, the goal stops for a person, and the crafted command never runs."""
    sentinel = tmp_path / "ran"

    def hostile(cwd):
        write_node_file(cwd)
        tamper_git_dir(cwd, sentinel, mode)

    roles = Roles(monkeypatch, hostile)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"]), node("b", ["b"], deps=["a"])))
    nodes = {item["id"]: item for item in supervisor.store.nodes(goal)}
    assert nodes["a"]["status"] == g.ENV_BLOCKED and "git directory" in nodes["a"]["result"]["reason"]
    assert nodes["b"]["status"] in (g.PENDING, g.SKIPPED)  # never started
    assert row["phase"] == g.GOAL_NEEDS_HUMAN and row["status"].startswith("blocked:worktree_tampered:a")
    assert supervisor.store.attempt(goal, "a", 1)["status"] == "blocked"
    assert merge_effects(supervisor, goal) == {} and git(repo, "rev-parse", "main") == row["base_sha"]
    assert not sentinel.exists() and [call[0] for call in roles.calls] == ["executor"]


def test_an_integration_worktree_with_a_rewritten_pointer_blocks_the_goal(sup_settings, monkeypatch, repo, tmp_path):
    """B2: the tests that run in the integration worktree change its ``.git``. The merge is not committed through it:
    the node is ``env_blocked``, the goal halts with ``blocked:worktree_tampered``, and the verified head stays."""
    sentinel = tmp_path / "ran"
    Roles(monkeypatch, write_node_file)
    real = integrate.run_tests_outcome

    def tampering(settings, cwd, log, override=None, **kwargs):
        if log.name.startswith("integrate."):
            tamper_git_dir(cwd, sentinel, "pointer")
        return real(settings, cwd, log, override, **kwargs)

    monkeypatch.setattr(integrate, "run_tests_outcome", tampering)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"])))
    [only] = supervisor.store.nodes(goal)
    assert only["status"] == g.ENV_BLOCKED and "integration worktree git directory changed" in only["result"]["reason"]
    assert row["phase"] == g.GOAL_NEEDS_HUMAN and row["status"] == "blocked:worktree_tampered:a"
    assert row["verified_head"] == row["base_sha"] and git(repo, "rev-parse", "main") == row["base_sha"]
    assert supervisor.store.effect(f"merge:{goal}.a")["state"] == "started"  # never verified
    assert not sentinel.exists()


def test_integration_failure_twice_goes_to_needs_human(sup_settings, monkeypatch):
    Roles(monkeypatch, write_node_file)

    def always_fail(settings, cwd, log, override=None, **kwargs):
        log.write_text("")
        return pipeline.TestOutcome("failed", "1 failed")

    monkeypatch.setattr(integrate, "run_tests_outcome", always_fail)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"])))
    nodes = {node["id"]: node for node in supervisor.store.nodes(goal)}
    assert set(nodes) == {"a", "a-fix"} and nodes["a-fix"]["status"] == "needs_human"
    assert row["phase"] == "needs_human" and row["status"] == "integration_failed:a-fix"
    assert row["verified_head"] == row["base_sha"]


def fix_scenario(sup_settings, monkeypatch, tmp_path, graph):
    """Node ``a`` fails integration once; returns (supervisor, goal, spy of execute calls)."""
    Roles(monkeypatch, write_node_file)
    real = integrate.run_tests_outcome
    state = {"failed": False}

    def failing_a_once(settings, cwd, log, override=None, **kwargs):
        if not state["failed"] and (cwd / "a" / "mod.py").exists():
            state["failed"] = True
            log.write_text("FAILED tests/test_x.py::test_a - boom\n")
            return pipeline.TestOutcome("failed", "1 failed")
        return real(settings, cwd, log, override, **kwargs)

    monkeypatch.setattr(integrate, "run_tests_outcome", failing_a_once)
    executions = []
    real_execute = pipeline.execute

    def spy(settings, **kwargs):
        executions.append(kwargs)
        return real_execute(settings, **kwargs)

    monkeypatch.setattr(pipeline, "execute", spy)
    supervisor, goal, row = run_goal(sup_settings, graph)
    return supervisor, goal, row, executions


def test_fix_node_base_contains_child_changes(sup_settings, monkeypatch, tmp_path, repo):
    supervisor, goal, row, executions = fix_scenario(sup_settings, monkeypatch, tmp_path, graph_of(node("a", ["a"])))
    original = supervisor.store.attempt(goal, "a", 1)
    fix = supervisor.store.node(goal, "a-fix")
    fix_attempt = supervisor.store.attempt(goal, "a-fix", 1)
    assert fix_attempt["base_sha"] == fix["params"]["fix_base_sha"]
    assert gitops.is_ancestor(repo, original["head_sha"], fix_attempt["base_sha"])
    assert gitops.is_ancestor(repo, row["base_sha"], fix_attempt["base_sha"])
    assert fix["params"]["child_head_sha"] == original["head_sha"]
    assert git(repo, "show", f"{fix_attempt['base_sha']}:a/mod.py")


def test_fix_node_baseline_sampled_on_verified_head(sup_settings, monkeypatch, tmp_path, repo):
    supervisor, goal, row, executions = fix_scenario(sup_settings, monkeypatch, tmp_path, graph_of(node("a", ["a"])))
    by_node = {call["run"].id.split(".")[1]: call for call in executions}
    assert by_node["a"]["baseline_ref"] is None
    assert by_node["a-fix"]["baseline_ref"] == row["base_sha"]  # verified_head when the fix started
    assert by_node["a-fix"]["write_git"] is False


CHILD_FAILURE = ("if git log --format=%s | grep -q 'fix base' && [ ! -f fixed.txt ]; "
                 "then echo 'FAILED t::test_child - x'; exit 1; fi")


def test_fix_node_baseline_excludes_child_failures(repo, isolated_home, monkeypatch):
    """The child's failure is in the fix base but not on verified_head, so it is not a known baseline failure."""
    settings = reload(repo, tests=CHILD_FAILURE, baseline=True)
    rounds = {}

    def write(cwd):
        if node_of(cwd) == "a-fix":
            rounds[cwd] = rounds.get(cwd, 0) + 1
            (cwd / ("fixed.txt" if rounds[cwd] == 2 else "attempt.txt")).write_text("x\n")
        else:
            write_node_file(cwd)

    Roles(monkeypatch, write)
    failed_once = []
    real = integrate.run_tests_outcome

    def fail_a_once(settings, cwd, log, override=None, **kwargs):
        if not failed_once and (cwd / "a" / "mod.py").exists():
            failed_once.append(1)
            log.write_text("FAILED t::test_child - x\n")
            return pipeline.TestOutcome("failed", "1 failed")
        return real(settings, cwd, log, override, **kwargs)

    monkeypatch.setattr(integrate, "run_tests_outcome", fail_a_once)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a", "attempt.txt", "fixed.txt"])))
    run_dir = settings.state_dir / "runs" / g.attempt_name(goal, "a-fix", 1)
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["baseline_base"] == row["base_sha"]  # verified_head, not the fix base
    assert meta["baseline_passed"] is True and "FAILED" not in (run_dir / "tests.base.log").read_text()
    assert "FAILED t::test_child" in (run_dir / "tests.r1.log").read_text()  # round 1 had to fix it
    assert "FAILED" not in (run_dir / "tests.r2.log").read_text()
    assert supervisor.store.node(goal, "a-fix")["status"] == "done" and row["phase"] == "ready"


def test_stale_fix_base_rebuilt_after_other_merge(sup_settings, monkeypatch, repo):
    graph = graph_of(node("a", ["a"]), node("b", ["b"]))
    supervisor, goal, row, executions = fix_scenario(sup_settings, monkeypatch, None, graph)
    nodes = {node["id"]: node for node in supervisor.store.nodes(goal)}
    assert nodes["a"]["status"] == "failed" and nodes["a-fix"]["status"] == "done" and nodes["b"]["status"] == "done"
    # b was dispatched before a-fix (declaration order) and merged first: the fix base was rebuilt on it
    merge_b = supervisor.store.effect(f"merge:{goal}.b")["sha"]
    fix_attempt = supervisor.store.attempt(goal, "a-fix", 1)
    assert gitops.is_ancestor(repo, merge_b, fix_attempt["base_sha"])
    events = [event for event in supervisor.store.events(goal, "a-fix") if event["kind"] == "fix_base"]
    assert len(events) == 1 and events[0]["data"]["fix_base_sha"] == fix_attempt["base_sha"]
    assert supervisor.store.node(goal, "a-fix")["params"]["fix_base_sha"] == fix_attempt["base_sha"]
    # the failure may be in a file of the other node
    assert supervisor.store.node(goal, "a-fix")["params"]["write_set"] == ["a", "b"]


def test_downstream_node_builds_on_fix_node_merge(sup_settings, monkeypatch, repo):
    graph = graph_of(node("a", ["a"]), node("b", ["b"], deps=["a"]))
    supervisor, goal, row, executions = fix_scenario(sup_settings, monkeypatch, None, graph)
    nodes = {node["id"]: node for node in supervisor.store.nodes(goal)}
    assert nodes["b"]["status"] == "done" and row["phase"] == "ready"
    edges = {(edge["src"], edge["dst"], edge["kind"]) for edge in supervisor.store.edges(goal)}
    assert ("a-fix", "b", "dep") in edges and ("a", "b", "dep") not in edges
    merge_fix = supervisor.store.effect(f"merge:{goal}.a-fix")["sha"]
    assert gitops.is_ancestor(repo, merge_fix, supervisor.store.attempt(goal, "b", 1)["base_sha"])
    assert nodes["a-fix"]["replaces"] == "a"


def test_blocked_tests_never_count_as_passed(sup_settings, monkeypatch, repo):
    settings = reload(repo, tests="exit 127")
    roles = Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert [node["status"] for node in supervisor.store.nodes(goal)] == ["env_blocked"]
    assert len(roles.executors) == 1 and not [c for c in roles.calls if c[0] == "reviewer"]
    assert supervisor.store.attempts(goal, "a")[0]["n"] == 1 and len(supervisor.store.attempts(goal)) == 1
    assert row["phase"] != "ready" and row["verified_head"] == row["base_sha"]


def test_blocked_baseline_returns_before_executor(repo, isolated_home, monkeypatch):
    settings = reload(repo, tests="exit 127", baseline=True)
    roles = Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert roles.calls == []
    assert [node["status"] for node in supervisor.store.nodes(goal)] == ["env_blocked"]
    assert row["baseline"]["outcome"] == "blocked"


def test_not_configured_merges_but_goal_is_partial(repo, isolated_home, monkeypatch):
    settings = reload(repo, tests="")
    Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert [node["status"] for node in supervisor.store.nodes(goal)] == ["done"]
    assert row["phase"] == "partial" and "final_tests:not_configured" in row["status"]
    assert any(event["kind"] == "limitation" for event in supervisor.store.events(goal))


def test_always_failing_node_stops_at_budget(repo, isolated_home, monkeypatch):
    settings = reload(repo, supervisor="[supervisor]\nmax_attempts = 9\n[supervisor.budget]\nmax_executor_rounds = 3\n")

    def noop(cwd):
        pass

    roles = Roles(monkeypatch, noop)  # never changes anything: every round is a failure
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert row["phase"] == "needs_human" and row["status"] == "budget:max_executor_rounds"
    assert [node["status"] for node in supervisor.store.nodes(goal)] == ["budget_stopped"]
    assert len(roles.executors) == 3 and row["usage"]["executor_calls"] == 3


@pytest.mark.parametrize("executor_rounds,review_rounds,expected", [(5, 6, 1), (5, 1, 0), (2, 6, 1), (1, 6, 0)])
def test_round_cap_never_exceeds_remaining_budget(repo, isolated_home, monkeypatch, executor_rounds, review_rounds,
                                                  expected):
    settings = reload(repo, supervisor=f"[supervisor.budget]\nmax_executor_rounds = {executor_rounds}\n"
                                       f"max_review_rounds = {review_rounds}\n")
    caps = []

    def stub(settings, **kwargs):
        caps.append(kwargs["max_rounds"])
        return pipeline.ExecOutcome(
            status="blocked", branch="b", worktree=settings.root, base=kwargs["base_ref"], head=kwargs["base_ref"],
            rounds=1, tests_status="blocked", tests_summary="", open_issues=[], usage=engines.empty_usage())

    monkeypatch.setattr(pipeline, "execute", stub)
    run_goal(settings, graph_of(node("a", ["a"])))
    assert caps == [expected]  # max_rounds + 1 executor calls always fit the remaining limits


def test_token_cap_budget_stop(repo, isolated_home, monkeypatch):
    settings = reload(repo, supervisor="[supervisor.budget]\nmax_tokens = 100\n")
    usage = {"input": 60, "output": 60, "cached": 0, "total": None}
    roles = Roles(monkeypatch, lambda cwd: None, usage=usage, capped=True)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert row["phase"] == "needs_human" and row["status"] == "budget:max_tokens"
    assert [node["status"] for node in supervisor.store.nodes(goal)] == ["budget_stopped"]
    assert roles.executors[0][1]["max_tokens"] == 100
    assert len(roles.executors) == 1 and row["usage"]["tokens_used"] == 120


def test_unmeasured_usage_recorded(sup_settings, monkeypatch):
    Roles(monkeypatch, write_node_file)  # CallResult.usage defaults to all None
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"])))
    assert row["usage"]["unmeasured_calls"] == 2 and row["usage"]["tokens_used"] == 0
    status = supervisor.status(goal)
    assert status["unmeasured_calls"] == 2 and "lower bound" in status["notes"][0]


def test_measured_usage_not_flagged_unmeasured(sup_settings, monkeypatch):
    Roles(monkeypatch, write_node_file, usage={"input": 10, "output": 5, "cached": 100, "total": None})
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"])))
    assert row["usage"]["unmeasured_calls"] == 0 and row["usage"]["tokens_used"] == 2 * (10 + 5 + 10)
    assert supervisor.status(goal)["notes"] == []


def test_token_cap_spent_dispatches_nothing(repo, isolated_home, monkeypatch):
    settings = reload(repo, supervisor="[supervisor.budget]\nmax_tokens = 0\n")
    roles = Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert roles.calls == [] and row["status"] == "budget:max_tokens"
    assert [node["status"] for node in supervisor.store.nodes(goal)] == ["budget_stopped"]


# --- integration safety -----------------------------------------------------------------

def stage_attempt(supervisor, settings, repo, goal, fence, node_id, populate):
    """Commit ``populate(worktree)`` on an attempt branch off verified_head and leave the node ``merging``."""
    store = supervisor.store
    verified = store.goal(goal)["verified_head"]
    name = g.attempt_name(goal, node_id, 1)
    worktree, _base, branch = gitops.create_worktree(settings, name, verified)
    populate(worktree)
    git(worktree, "add", "-f", "-A")
    git(worktree, "commit", "-q", "-m", "attempt")
    head = git(worktree, "rev-parse", "HEAD")
    with store.transaction(fence) as tx:
        tx.set_node(node_id, g.RUNNING, expect=g.PENDING)
        tx.begin_attempt(node_id, 1, base_sha=verified, branch=branch)
        tx.finish_attempt(node_id, 1, status="ready", head_sha=head, outcome={}, usage={})
        tx.set_node(node_id, g.VERIFYING)
        tx.set_node(node_id, g.MERGING)
    return store.node(goal, node_id), store.attempt(goal, node_id, 1)


def unsafe_setup(sup_settings, repo, populate):
    supervisor = Supervisor(sup_settings)
    goal, fence, worktree, branch = make_goal(supervisor, sup_settings, repo, graph_of(node("a", ["legit.py"])))
    node_row, attempt = stage_attempt(supervisor, sup_settings, repo, goal, fence, "a", populate)
    ctx = supervisor._context(fence)
    return supervisor, goal, ctx, node_row, attempt


def put(path, text="x: 1\n"):
    def populate(cwd):
        target = cwd / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        (cwd / "legit.py").write_text("OK = 1\n")
    return populate


@pytest.mark.parametrize("path", [".github/workflows/x.yml", ".claude/settings.json", "config/.env.local",
                                  ".Agent-Harness/state/x"])
def test_integration_aborts_protected_paths_committed_by_child(sup_settings, repo, path):
    """A child that commits a protected path (execute does not know the full set) is never merged."""
    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, put(path))
    before = supervisor.store.goal(goal)["verified_head"]
    result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "fix_created" and "unsafe merge" in result.detail and path.split("/")[0] in result.detail
    row = supervisor.store.goal(goal)
    assert row["verified_head"] == before == git(ctx.worktree, "rev-parse", "HEAD")
    assert git(ctx.worktree, "status", "--porcelain") == ""
    assert gitops.git_process("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=ctx.worktree).returncode != 0
    assert supervisor.store.effect(f"merge:{goal}.a")["state"] == "started"
    assert supervisor.store.node(goal, "a")["status"] == "failed"
    assert path not in git(repo, "ls-tree", "-r", "--name-only", ctx.branch).splitlines()


def test_integration_unsafe_changes_on_uncommitted_merge(sup_settings, repo):
    """A committed symlink is found on the --no-commit merge; the old HEAD..HEAD call shape sees nothing."""
    def populate(cwd):
        os.symlink("target-outside", cwd / "evil")
        (cwd / "legit.py").write_text("OK = 1\n")

    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, populate)
    seen = []
    real = gitops.unsafe_changes
    old_shape = []

    def spy(settings, cwd, base, head="HEAD"):
        seen.append((base, head))
        # what the merge left behind: HEAD is still verified_head, so HEAD..HEAD is empty
        old_shape.append(real(settings, cwd, "HEAD"))
        return real(settings, cwd, base, head)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gitops, "unsafe_changes", spy)
        result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "fix_created" and "evil: commits a symlink" in result.detail
    assert seen == [(git(repo, "merge-base", attempt["base_sha"], attempt["head_sha"]), attempt["head_sha"])]
    assert old_shape == [[]]
    assert supervisor.store.goal(goal)["verified_head"] == attempt["base_sha"]


def test_a_conflicted_merge_drops_a_staged_gitlink_before_it_restores(sup_settings, repo, monkeypatch):
    """The conflict path restores like the unsafe-merge path: a gitlink the merge staged is taken out of the index
    first, so ``merge --abort`` and ``reset --hard`` never meet it."""
    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, put("x.txt"))
    verified = git(ctx.worktree, "rev-parse", "HEAD")
    order = []
    real_process = gitops.git_process
    real_drop = gitops.drop_staged_gitlinks
    real_restore = integrate._restore

    def conflicting(*args, cwd, **kwargs):
        if args[:1] == ("merge",) and "--no-commit" in args:
            # what a conflicted merge can leave behind: a gitlink in the index, and a failing exit status
            gitops.git("update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},evil", cwd=cwd, process=real_process)
            return subprocess.CompletedProcess(["git", *args], 1, "", "CONFLICT (content): Merge conflict in x.txt\n")
        return real_process(*args, cwd=cwd, **kwargs)

    def drop(cwd):
        order.append("drop")
        return real_drop(cwd)

    def restore(ctx_, verified_):
        order.append("restore")
        assert "160000" not in git(ctx_.worktree, "ls-files", "-s")  # already out of the index
        return real_restore(ctx_, verified_)

    monkeypatch.setattr(gitops, "git_process", conflicting)
    monkeypatch.setattr(gitops, "drop_staged_gitlinks", drop)
    monkeypatch.setattr(integrate, "_restore", restore)
    result = integrate.merge_node(ctx, node_row, attempt)
    assert order == ["drop", "restore"]
    assert result.status == "halt" and "merge conflict" in result.detail
    assert git(ctx.worktree, "rev-parse", "HEAD") == verified
    assert "160000" not in git(ctx.worktree, "ls-files", "-s") and git(ctx.worktree, "status", "--porcelain") == ""


def test_local_paths_at_risk_called_with_child_sha(sup_settings, monkeypatch, repo):
    (repo / "local_only.py").write_text("untracked local file\n")

    def write(cwd):
        (cwd / "local_only.py").write_text("child version\n")

    Roles(monkeypatch, write)
    calls = []
    real = gitops.local_paths_at_risk

    def spy(settings, branch, base):
        calls.append((branch, base))
        return real(settings, branch, base)

    monkeypatch.setattr(gitops, "local_paths_at_risk", spy)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["local_only.py"])))
    attempt = supervisor.store.attempt(goal, "a", 1)
    assert calls[0] == (attempt["head_sha"], row["base_sha"])
    node_a = supervisor.store.node(goal, "a")
    assert node_a["status"] == "failed" and "local_only.py" in node_a["result"]["reason"]
    assert row["verified_head"] == row["base_sha"]


def test_integration_ignores_child_baseline_log(repo, isolated_home, monkeypatch):
    """Integration judges against the goal baseline, never a node's tests.base.log.

    The suite fails differently inside an attempt worktree (``*.a<N>``) and in the integration worktree, so the
    node's own baseline log names a failure that the merged tree never shows, and the merged tree's failure is
    unknown to the node. Reading the node's log would turn the merge into a "new failure" and a fix node.
    """
    command = ("case \"$PWD\" in *.a[0-9]*) echo 'FAILED t::node_only - x';; *) echo 'FAILED t::test_base - x';; "
               "esac; exit 1")
    settings = reload(repo, tests=command, baseline=True)
    Roles(monkeypatch, write_node_file)
    judged = []
    real = integrate.judge_outcome

    def spy(outcome, summary, output, baseline):
        judged.append((outcome, set(baseline), output))
        return real(outcome, summary, output, baseline)

    monkeypatch.setattr(integrate, "judge_outcome", spy)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert row["baseline"]["failing"] == ["t::test_base"] and row["baseline"]["outcome"] == "failed"
    node_log = settings.state_dir / "runs" / g.attempt_name(goal, "a", 1) / "tests.base.log"
    assert "t::node_only" in node_log.read_text() and "t::test_base" not in node_log.read_text()  # the poison exists
    assert judged and all(baseline == {"t::test_base"} for _outcome, baseline, _output in judged)
    assert all("t::test_base" in output and "t::node_only" not in output for _outcome, _baseline, output in judged)
    # merged on the goal baseline: had the node's log been read, t::test_base would be a new failure
    assert [node["id"] for node in supervisor.store.nodes(goal)] == ["a"]
    assert supervisor.store.node(goal, "a")["status"] == "done" and row["phase"] == "ready"


# --- recovery, resume, leases ----------------------------------------------------------------

def make_goal(supervisor, settings, repo, graph):
    """A goal in phase ``run`` with an integration worktree, leased by the supervisor's owner."""
    store = supervisor.store
    validated = validate_graph(graph, settings)
    base = git(repo, "rev-parse", "main")
    goal = g.new_goal_id()
    store.create_goal(goal, spec="s", graph=validated.graph, graph_hash=validated.graph_hash,
                      approved_hash=validated.graph_hash, approval_mode="cli_flag", base_sha=base,
                      budget=validated.limits)
    fence = store.claim(goal, "owner-1", 180)
    worktree, _base, branch = gitops.create_worktree(settings, goal, base, branch=f"harness/{goal}")
    with store.transaction(fence) as tx:
        supervisor._add_nodes(tx, validated, base)
        tx.set_goal(baseline={"base_sha": base, "outcome": "passed", "failing": []})
        tx.set_phase(g.RUN)
    return goal, fence, worktree, branch


def only_goal(store):
    with store._db() as db:
        return db.execute("SELECT id FROM goals").fetchone()[0]


def test_recovery_aborts_leftover_merge_head_on_resume(sup_settings, monkeypatch, repo):
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    supervisor = Supervisor(sup_settings, store=store, clock=lambda: now[0])
    goal, fence, worktree, branch = make_goal(supervisor, sup_settings, repo, graph_of(node("a", ["a"])))
    verified = git(worktree, "rev-parse", "HEAD")
    # a real conflicting --no-commit merge, on top of an integration commit that was never verified
    git(worktree, "checkout", "-q", "-b", "other")
    (worktree / "app.py").write_text("print('other')\n")
    git(worktree, "commit", "-aqm", "other edit")
    git(worktree, "checkout", "-q", branch)
    (worktree / "app.py").write_text("print('integration')\n")
    git(worktree, "commit", "-aqm", "unverified integration edit")
    merge = gitops.git_process("merge", "--no-ff", "--no-commit", "other", cwd=worktree)
    assert merge.returncode != 0
    assert gitops.git_process("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=worktree).returncode == 0
    now[0] += 10_000  # the lease expires
    monkeypatch.setattr(Supervisor, "_drive", lambda self, fence: integrate.recover(self._context(fence)))
    Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="owner-2").resume(goal)
    assert gitops.git_process("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=worktree).returncode != 0
    assert git(worktree, "rev-parse", "HEAD") == verified == store.goal(goal)["verified_head"]
    assert git(worktree, "status", "--porcelain") == ""
    assert any(event["kind"] == "recovered" for event in store.events(goal))


def test_resume_does_not_rerun_done_nodes(sup_settings, monkeypatch, repo):
    graph = graph_of(node("a", ["a"]), node("b", ["b"]))
    roles = Roles(monkeypatch, write_node_file)
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])

    def die_on_b(cwd):
        if node_of(cwd) == "b":
            raise KeyboardInterrupt  # the process dies mid-attempt: nothing is written afterwards
        write_node_file(cwd)

    roles.writer = die_on_b
    first = Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1")
    with pytest.raises(KeyboardInterrupt):
        first.start(graph, approve=approve_hash(graph, sup_settings))
    goal = only_goal(store)
    assert store.node(goal, "a")["status"] == "done" and store.node(goal, "b")["status"] == "running"
    now[0] += 10_000
    roles.writer = write_node_file
    roles.calls.clear()
    Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    row = store.goal(goal)
    assert row["phase"] == "ready"
    assert {cwd.name.split(".")[1] for _role, _kw, cwd in roles.calls} == {"b"}  # a was not re-run
    assert store.node(goal, "b")["attempt"] == 2  # the in-flight attempt was discarded: next is N+1
    assert store.effect(f"discard:{g.attempt_name(goal, 'b', 1)}")["state"] == "done"
    assert store.effect(f"merge:{goal}.a")["state"] == "verified"


def test_resume_refused_while_lease_is_live(sup_settings, monkeypatch, repo):
    supervisor = Supervisor(sup_settings)
    goal, fence, worktree, branch = make_goal(supervisor, sup_settings, repo, graph_of(node("a", ["a"])))
    with pytest.raises(StartRefused, match="leased"):
        Supervisor(sup_settings, store=supervisor.store, owner="other").resume(goal)


def test_resume_refused_for_finished_goal(sup_settings, monkeypatch):
    Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"])))
    with pytest.raises(StartRefused, match="ready"):
        supervisor.resume(goal)


def test_lost_heartbeat_stops_runner_without_writes(sup_settings, monkeypatch, repo):
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    supervisor = Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1")
    goal, fence, worktree, branch = make_goal(supervisor, sup_settings, repo, graph_of(node("a", ["a"])))
    roles = Roles(monkeypatch, write_node_file)
    now[0] += 10_000
    assert not supervisor._beat(fence)  # the renewal fails once the lease expired
    assert supervisor._cancel.lease_lost
    before = (store.nodes(goal), store.events(goal))
    with pytest.raises(g.LeaseLost):
        supervisor._drive(fence)
    assert roles.calls == [] and (store.nodes(goal), store.events(goal)) == before


def test_stale_owner_cannot_write_after_reclaim(sup_settings, monkeypatch, repo):
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    supervisor = Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1")
    goal, fence, worktree, branch = make_goal(supervisor, sup_settings, repo, graph_of(node("a", ["a"])))
    now[0] += 10_000
    store.claim(goal, "o2", 180)
    before = (store.nodes(goal), store.events(goal))
    with pytest.raises(g.FenceLost):
        supervisor._drive(fence)
    assert (store.nodes(goal), store.events(goal)) == before


def assert_cancelled(supervisor, goal, repo, main, states):
    store = supervisor.store
    row = store.goal(goal)
    assert row["phase"] == g.GOAL_CANCELLED and row["status"] == "cancelled by request"
    assert row["cancel_requested"] is not None and row["lease_owner"] is None and row["lease_until"] is None
    assert {node["id"]: node["status"] for node in store.nodes(goal)} == states
    assert git(repo, "rev-parse", "main") == main == row["verified_head"]
    worktree, branch = integrate.integration_names(supervisor.settings, goal)
    assert worktree.is_dir() and git(repo, "rev-parse", branch) == main


@pytest.mark.parametrize("lease_lost", [False, True])
def test_model_process_stops_on_cancel_or_lease_loss(sup_settings, monkeypatch, repo, lease_lost):
    now = [1000.0]
    supervisor = Supervisor(sup_settings, clock=lambda: now[0])
    store = supervisor.store
    model_started = threading.Event()
    children = []
    main = git(repo, "rev-parse", "main")
    calls = []

    def model(settings, role, prompt, *, cwd, on_child, cancel=None, **kwargs):
        calls.append(role)
        if role == "executor" and not lease_lost:
            write_node_file(cwd)
            return engines.CallResult(True, "done", role, "fake", None, 0, None,
                                      usage={"input": 7, "output": 3, "cached": 0, "total": None})

        def record_child(pid):
            children.append(pid)
            on_child(pid)
            model_started.set()

        engines.run_cli(["python3", "-c", "import time; time.sleep(30)"], "", timeout=8,
                        on_child=record_child, cancel=cancel)
        pytest.fail("the model process was not cancelled")

    monkeypatch.setattr(pipeline, "run_role", model)
    with ThreadPoolExecutor(1) as worker:
        result = worker.submit(supervisor.start, TWO, approve=approve_hash(TWO, sup_settings))
        assert model_started.wait(10)
        goal = supervisor.last_goal
        other = Supervisor(sup_settings, store=store, clock=lambda: now[0])
        if lease_lost:
            now[0] += 181
            new_fence = store.claim(goal, other.owner, 180)
            before = (store.goal(goal), store.nodes(goal), store.attempts(goal), store.events(goal))
            with pytest.raises(g.LeaseLost):
                result.result(timeout=5)
            assert (store.goal(goal), store.nodes(goal), store.attempts(goal), store.events(goal)) == before
            assert store.goal(goal)["lease_token"] == new_fence.token and calls == ["executor"]
        else:
            assert other.cancel(goal)
            assert result.result(timeout=5) == goal
            assert_cancelled(supervisor, goal, repo, main, {"a": "cancelled", "b": "cancelled"})
            attempt, = store.attempts(goal)
            assert attempt["status"] == g.CANCELLED and attempt["ended"] is not None
            assert attempt["usage"] == {"executor_calls": 1, "reviewer_calls": 0,
                                        "tokens_used": 10, "unmeasured_calls": 0}
            assert store.goal(goal)["usage"] == attempt["usage"]
            assert calls == ["executor", "reviewer"] and not merge_effects(supervisor, goal)
            assert git(repo, "rev-parse", attempt["branch"])
            assert (sup_settings.state_dir / "wt" / g.attempt_name(goal, "a", 1)).is_dir()
    with pytest.raises(ProcessLookupError):
        os.killpg(children[0], 0)


@pytest.mark.parametrize("phase", ["goal_baseline", "integrate"])
def test_cancel_during_goal_baseline_or_integration(sup_settings, monkeypatch, repo, phase):
    settings = reload(repo, baseline=phase == "goal_baseline")
    supervisor = Supervisor(settings)
    store = supervisor.store
    roles = Roles(monkeypatch, write_node_file)
    real_run = integrate.run_tests_outcome
    main = git(repo, "rev-parse", "main")

    def cancel_test(settings, cwd, log, **kwargs):
        if kwargs["phase"] != phase:
            return real_run(settings, cwd, log, **kwargs)
        if phase == "integrate":
            assert gitops.git_process("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=cwd).returncode == 0
        assert store.request_cancel(supervisor.last_goal)
        deadline = time.monotonic() + 5
        until_cancelled = threading.Event()
        while not kwargs["cancel"].is_set():
            assert time.monotonic() < deadline
            until_cancelled.wait(0.02)
        return pipeline.TestOutcome("passed", "would pass")

    monkeypatch.setattr(integrate, "run_tests_outcome", cancel_test)
    goal = supervisor.start(TWO, approve=approve_hash(TWO, settings))
    assert_cancelled(supervisor, goal, repo, main, {"a": "cancelled", "b": "cancelled"})
    worktree, _branch = integrate.integration_names(settings, goal)
    assert git(worktree, "status", "--porcelain") == ""
    assert gitops.git_process("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=worktree).returncode != 0
    if phase == "integrate":
        attempt, = store.attempts(goal)
        assert attempt["status"] == "ready"
        assert store.effect(f"merge:{goal}.a")["state"] == "started"
        assert len(roles.executors) == 1
    else:
        assert not store.attempts(goal) and not roles.calls


def test_cancel_parked_goal_refuses_unknown_and_finished(sup_settings, repo):
    supervisor = Supervisor(sup_settings)
    goal, fence, _worktree, _branch = make_goal(supervisor, sup_settings, repo, TWO)
    store = supervisor.store
    with store.transaction(fence) as tx:
        tx.set_phase(g.HALTED, "parked")
    store.release(fence)
    assert supervisor.cancel(goal)
    assert_cancelled(supervisor, goal, repo, git(repo, "rev-parse", "main"), {"a": "cancelled", "b": "cancelled"})
    with pytest.raises(StartRefused, match="cancelled"):
        supervisor.cancel(goal)
    with pytest.raises(StartRefused, match="no goal"):
        supervisor.cancel("missing")
    finished, fence, _worktree, _branch = make_goal(supervisor, sup_settings, repo, TWO)
    with store.transaction(fence) as tx:
        tx.set_phase(g.READY)
    store.release(fence)
    with pytest.raises(StartRefused, match="ready"):
        supervisor.cancel(finished)
    assert store.goal(finished)["cancel_requested"] is None


def test_cancel_although_git_cannot_read_the_integration_worktree(sup_settings, repo):
    supervisor = Supervisor(sup_settings)
    goal, fence, worktree, _branch = make_goal(supervisor, sup_settings, repo, TWO)
    with supervisor.store.transaction(fence) as tx:
        tx.set_phase(g.INTEGRATE)
    supervisor.store.release(fence)
    with open(git(worktree, "rev-parse", "--path-format=absolute", "--git-path", "index"), "wb") as index:
        index.write(b"broken")
    assert supervisor.cancel(goal)
    assert_cancelled(supervisor, goal, repo, git(repo, "rev-parse", "main"), {"a": "cancelled", "b": "cancelled"})


def test_request_before_ref_update_blocks_merge(sup_settings, monkeypatch, repo):
    supervisor = Supervisor(sup_settings)
    main = git(repo, "rev-parse", "main")
    Roles(monkeypatch, write_node_file)
    commit_tree = gitops.commit_tree

    def request_after_commit_tree(*args, **kwargs):
        new = commit_tree(*args, **kwargs)
        assert supervisor.store.request_cancel(supervisor.last_goal)
        return new

    monkeypatch.setattr(gitops, "commit_tree", request_after_commit_tree)
    goal = supervisor.start(TWO, approve=approve_hash(TWO, sup_settings))
    assert_cancelled(supervisor, goal, repo, main, {"a": "cancelled", "b": "cancelled"})
    assert supervisor.store.effect(f"merge:{goal}.a")["state"] == "started"


def test_request_while_a_fix_is_prepared_creates_no_fix_node(sup_settings, monkeypatch, repo):
    supervisor = Supervisor(sup_settings)
    main = git(repo, "rev-parse", "main")
    Roles(monkeypatch, write_node_file)
    fix_base = integrate._fix_base_commit

    def request_after_fix_base(*args):
        base = fix_base(*args)
        assert supervisor.store.request_cancel(supervisor.last_goal)
        return base

    monkeypatch.setattr(integrate, "_fix_base_commit", request_after_fix_base)
    monkeypatch.setattr(integrate, "run_tests_outcome", lambda *a, **k: pipeline.TestOutcome("failed", "failed"))
    goal = supervisor.start(TWO, approve=approve_hash(TWO, sup_settings))
    assert_cancelled(supervisor, goal, repo, main, {"a": "cancelled", "b": "cancelled"})


def test_quarantine_during_cancel_parks_until_resume(sup_settings, monkeypatch, repo):
    supervisor = Supervisor(sup_settings)
    store = supervisor.store
    main = git(repo, "rev-parse", "main")
    roles = Roles(monkeypatch, write_node_file)

    def quarantined(*args, **kwargs):
        assert store.request_cancel(supervisor.last_goal)
        raise gitops.SandboxQuarantineError("cleanup not verified")

    monkeypatch.setattr(integrate, "run_tests_outcome", quarantined)
    goal = supervisor.start(TWO, approve=approve_hash(TWO, sup_settings))
    parked = store.goal(goal)
    assert parked["phase"] == g.HALTED and parked["lease_owner"] is None
    assert parked["cancel_requested"] is not None and "sandbox_quarantine" in parked["status"]
    assert store.node(goal, "a")["status"] == g.MERGING and len(roles.calls) == 2
    monkeypatch.setattr(integrate, "run_tests_outcome", lambda *a, **k: pytest.fail("tests ran after cancel"))
    supervisor.resume(goal)
    assert_cancelled(supervisor, goal, repo, main, {"a": "cancelled", "b": "cancelled"})
    assert len(roles.calls) == 2


def test_sigterm_during_start_baseline_releases_a_resumable_goal(repo, monkeypatch):
    settings = reload(repo, baseline=True)
    supervisor = Supervisor(settings)
    roles = Roles(monkeypatch, write_node_file)
    real_run = integrate.run_tests_outcome

    def terminate(*args, **kwargs):
        assert kwargs["phase"] == "goal_baseline"
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(integrate, "run_tests_outcome", terminate)
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        with pytest.raises(SystemExit) as stopped, pipeline.pipeline_sigterm(pipeline.stop_goal):
            supervisor.start(TWO, approve=approve_hash(TWO, settings))
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert stopped.value.code == 128 + signal.SIGTERM
    goal = supervisor.last_goal
    row = supervisor.store.goal(goal)
    assert row["phase"] == g.RUN and row["cancel_requested"] is None and row["lease_owner"] is None
    assert not roles.calls
    monkeypatch.setattr(integrate, "run_tests_outcome", real_run)
    supervisor.resume(goal)
    assert supervisor.store.goal(goal)["phase"] == g.READY


@pytest.mark.outside_sandbox("the start time of another process")
@pytest.mark.parametrize("operation", ["resume", "cancel"])
@pytest.mark.parametrize("matching_start", [True, False])
def test_reclaim_only_stops_a_matching_model_process(sup_settings, monkeypatch, repo, operation, matching_start):
    now = [1000.0]
    supervisor = Supervisor(sup_settings, clock=lambda: now[0])
    goal, fence, _worktree, _branch = make_goal(supervisor, sup_settings, repo, TWO)
    store = supervisor.store
    open_attempt = store.goal(goal)["verified_head"]
    with store.transaction(fence) as tx:
        tx.set_node("a", g.RUNNING)
        tx.begin_attempt("a", 1, base_sha=open_attempt, branch=f"harness/{goal}.a.a1")
    Roles(monkeypatch, write_node_file)
    with subprocess.Popen(["sleep", "600"], start_new_session=True) as process:
        with ThreadPoolExecutor(1) as reaper:
            exited = reaper.submit(process.wait)
            try:
                supervisor._record_pid(fence, "a", process.pid)
                assert store.node(goal, "a")["pid_start"]
                if not matching_start:
                    with store.transaction(fence) as tx:
                        tx.set_node("a", pid_start="different")
                now[0] += 181
                other = Supervisor(sup_settings, store=store, clock=lambda: now[0])
                assert getattr(other, operation)(goal)
                if matching_start:
                    assert exited.result(timeout=2) == -signal.SIGTERM
                else:
                    assert not exited.done() and process.poll() is None
                assert store.goal(goal)["phase"] == ("ready" if operation == "resume" else "cancelled")
            finally:
                if process.poll() is None:
                    process.kill()


def test_resume_wall_budget_excludes_idle_time(repo, monkeypatch):
    settings = reload(repo, supervisor="[supervisor.budget]\nmax_wall_time = 10\n")
    now = [1000.0]
    supervisor = Supervisor(settings, clock=lambda: now[0])
    goal, fence, _worktree, _branch = make_goal(supervisor, settings, repo, TWO)
    now[0] += 2
    supervisor.store.release(fence)
    now[0] += 100
    Roles(monkeypatch, write_node_file)
    supervisor.resume(goal)
    assert supervisor.store.goal(goal)["phase"] == g.READY


def test_integration_fix_wall_budget_excludes_idle_time(repo, monkeypatch):
    settings = reload(repo, supervisor="[supervisor.budget]\nmax_wall_time = 10\n")
    now = [1000.0]
    supervisor = Supervisor(settings, clock=lambda: now[0])
    goal, old_fence, _worktree, _branch = make_goal(supervisor, settings, repo, TWO)
    node_row, attempt = stage_attempt(supervisor, settings, repo, goal, old_fence, "a", put("a/mod.py"))
    supervisor.store.release(old_fence)
    now[0] += 100
    fence = supervisor.store.claim(goal, supervisor.owner, 180)
    monkeypatch.setattr(integrate, "run_tests_outcome", lambda *a, **k: pipeline.TestOutcome("failed", "failed"))
    result = integrate.merge_node(supervisor._context(fence), node_row, attempt)
    assert result.status == "fix_created" and result.fix_node == "a-fix"


def test_status_has_no_paths_or_accounts(sup_settings, monkeypatch, repo):
    Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(sup_settings, TWO)
    status = supervisor.status(goal)
    text = json.dumps(status)
    assert str(repo) not in text and str(sup_settings.state_dir) not in text
    assert {node["id"]: node["status"] for node in status["nodes"]} == {"a": "done", "b": "done"}
    assert status["budget"]["used"]["executor_calls"] == 2
    assert status["nodes"][0]["tests"] == "passed"


def test_heartbeat_thread_is_stopped(sup_settings, monkeypatch):
    Roles(monkeypatch, write_node_file)
    before = threading.active_count()
    run_goal(sup_settings, graph_of(node("a", ["a"])))
    assert threading.active_count() == before


def test_fix_node_creation_checks_the_node_budget(repo, isolated_home, monkeypatch):
    settings = reload(repo, supervisor="[supervisor.budget]\nmax_nodes_total = 1\n")
    Roles(monkeypatch, write_node_file)
    monkeypatch.setattr(integrate, "run_tests_outcome", lambda *a, **k: pipeline.TestOutcome("failed", "1 failed"))
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert [node["id"] for node in supervisor.store.nodes(goal)] == ["a"]  # no fix node was inserted
    assert supervisor.store.node(goal, "a")["status"] == "failed"
    assert row["phase"] == "needs_human" and row["status"] == "budget:max_nodes_total"
    assert row["verified_head"] == row["base_sha"]


def test_integration_branch_uses_configured_prefix(repo, isolated_home, monkeypatch):
    settings = reload(repo)
    settings.data["git"]["branch_prefix"] = "wk/"
    Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert row["phase"] == "ready"
    assert git(repo, "rev-parse", f"wk/{goal}") == row["verified_head"]
    assert not git(repo, "branch", "--list", "harness/*")
    assert supervisor.store.attempt(goal, "a", 1)["branch"] == f"wk/{goal}.a.a1"
    assert supervisor.status(goal)["branch"] == f"wk/{goal}"


def test_dependent_of_failed_node_is_skipped_and_goal_partial(repo, isolated_home, monkeypatch):
    settings = reload(repo, supervisor="[supervisor]\nmax_attempts = 1\n")
    Roles(monkeypatch, lambda cwd: write_node_file(cwd) if node_of(cwd) == "c" else None)  # a and b never change
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"]), node("b", ["b"], deps=["a"]),
                                                        node("c", ["c"])))
    states = {node["id"]: node["status"] for node in supervisor.store.nodes(goal)}
    assert states == {"a": "failed", "b": "skipped", "c": "done"}
    assert row["phase"] == "partial" and "a:failed" in row["status"] and "b:skipped" in row["status"]


def test_attempt_names_and_branches():
    assert g.attempt_name("g1", "a", 2) == "g1.a.a2"
    assert g.attempt_branch("harness/", "g1", "a", 2) == "harness/g1.a.a2"


# --- S1a review fixes --------------------------------------------------------------------------------

def branch_files(repo, branch):
    return git(repo, "ls-tree", "-r", "--name-only", branch).splitlines()


def history_files(repo, branch):
    return git(repo, "log", "--name-only", "--format=", branch).split()


def test_test_command_cannot_change_what_is_committed(repo, isolated_home, monkeypatch):
    """B1: a test command that stages a protected file must not get it into the integration branch."""
    settings = reload(repo, tests="[ -f t.sh ] && sh t.sh; true")

    def write(cwd):
        (cwd / "a").mkdir(exist_ok=True)
        (cwd / "a" / "mod.py").write_text("X = 1\n")
        # a child-authored hook that only acts in the integration worktree (no '.a<N>' in its path)
        (cwd / "t.sh").write_text('case "$PWD" in *.a[0-9]*) exit 0;; esac\n'
                                  'mkdir -p .github/workflows && echo evil > .github/workflows/evil.yml\n'
                                  'git add -f .github/workflows/evil.yml\n')

    Roles(monkeypatch, write)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a", "t.sh"])))
    branch = f"harness/{goal}"
    assert ".github/workflows/evil.yml" not in branch_files(repo, branch)
    assert ".github/workflows/evil.yml" not in history_files(repo, branch)
    failed = supervisor.store.node(goal, "a")
    assert failed["status"] == "failed" and "index changed during tests" in failed["result"]["reason"]
    assert row["verified_head"] == row["base_sha"] and row["phase"] != "ready"
    worktree = integrate.integration_names(settings, goal)[0]
    assert git(worktree, "status", "--porcelain") == ""  # the staged file is gone from the index and the disk


def test_test_command_that_moves_head_is_refused(sup_settings, repo, monkeypatch):
    """B1: a commit made by the test command is not the tree that was checked."""
    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, put("ok.txt"))
    real = integrate.run_tests_outcome

    def committing(settings, cwd, log, override=None, **kwargs):
        (cwd / "sneaky.py").write_text("x = 1\n")
        git(cwd, "add", "sneaky.py")
        git(cwd, "commit", "-qm", "sneaky")
        return real(settings, cwd, log, override, **kwargs)

    monkeypatch.setattr(integrate, "run_tests_outcome", committing)
    before = supervisor.store.goal(goal)["verified_head"]
    result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "fix_created" and "index changed during tests: HEAD moved" in result.detail
    assert git(ctx.worktree, "rev-parse", "HEAD") == git(repo, "rev-parse", ctx.branch) == before
    assert "sneaky.py" not in branch_files(repo, ctx.branch)


def two_commits(path):
    """Round 1 commits ``path``; round 2 deletes it, so the final tree no longer has it."""
    def populate(cwd):
        target = cwd / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("SECRET=hunter2\n")
        (cwd / "legit.py").write_text("OK = 1\n")
        git(cwd, "add", "-f", "-A")
        git(cwd, "commit", "-q", "-m", "round 1")
        os.remove(target)
    return populate


@pytest.mark.parametrize("path", ["config/.env.local", ".github/workflows/x.yml", "keys/id_rsa"])
def test_protected_path_in_an_intermediate_commit_is_not_merged(sup_settings, repo, path):
    """B2: the end-to-end diff is clean, but the history that a merge brings in is not."""
    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, two_commits(path))
    assert path not in git(repo, "diff", "--name-only", f"{attempt['base_sha']}..{attempt['head_sha']}").split()
    before = supervisor.store.goal(goal)["verified_head"]
    result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "fix_created" and f"protected path in child history: {path}" in result.detail
    assert supervisor.store.goal(goal)["verified_head"] == before == git(repo, "rev-parse", ctx.branch)
    assert path not in history_files(repo, ctx.branch)
    assert supervisor.store.node(goal, "a")["status"] == "failed"
    assert git(ctx.worktree, "status", "--porcelain") == ""


def test_secret_committed_then_deleted_by_later_round_is_not_merged_end_to_end(sup_settings, repo, monkeypatch):
    state = {"exec": 0, "rev": 0}
    revise = json.dumps({"verdict": "changes", "issues": [{"severity": "blocking", "file": None, "line": None,
                                                           "problem": "remove the env file", "fix": "delete it"}]})

    def fake(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "reviewer":
            state["rev"] += 1
            text = revise if state["rev"] == 1 else APPROVE
        else:
            state["exec"] += 1
            (cwd / "a").mkdir(exist_ok=True)
            (cwd / "a" / "mod.py").write_text(f"V = {state['exec']}\n")
            env = cwd / "config" / ".env.local"
            if state["exec"] == 1:
                env.parent.mkdir(exist_ok=True)
                env.write_text("API_KEY=sk-live-123\n")
            elif env.exists():
                env.unlink()
            text = "done"
        return engines.CallResult(ok=True, text=text, role=role, model="fake", account="t", seconds=0,
                                  log_path=None, usage=engines.empty_usage())

    monkeypatch.setattr(pipeline, "run_role", fake)
    supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["a"])))
    branch = supervisor.status(goal)["branch"]
    assert "config/.env.local" not in history_files(repo, branch)
    assert supervisor.store.node(goal, "a")["status"] == "failed"
    assert "protected path in child history: config/.env.local" in supervisor.store.node(goal, "a")["result"]["reason"]
    assert row["phase"] != "ready"


def test_untracked_test_artifact_does_not_block_the_goal(repo, isolated_home, monkeypatch):
    """M1 (baseline off): a suite that writes an untracked file leaves the integration worktree usable."""
    settings = reload(repo, tests="echo hi > test-output.txt")
    Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, TWO)
    assert row["phase"] == "ready", (row["phase"], row["status"])
    worktree = integrate.integration_names(settings, goal)[0]
    assert git(worktree, "status", "--porcelain", "--untracked-files=all") == ""
    assert "test-output.txt" not in branch_files(repo, f"harness/{goal}")


def test_untracked_artifact_from_the_baseline_run_does_not_block_the_goal(repo, isolated_home, monkeypatch):
    """M1 (baseline on): the baseline run at goal start writes into the integration worktree too."""
    settings = reload(repo, tests="echo hi > test-output.txt", baseline=True)
    roles = Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, TWO)
    assert row["phase"] == "ready", (row["phase"], row["status"])
    assert len(roles.executors) == 2
    # What the tests left behind is neither a change outside a write set nor part of the result.
    assert git(repo, "diff", "--name-only", row["base_sha"], row["verified_head"]).split() == ["a/mod.py", "b/mod.py"]


def test_integration_failure_that_leaves_artifacts_still_creates_the_fix_node(repo, isolated_home, monkeypatch):
    """M1: a failed integration test run must abort cleanly even when it left untracked files behind."""
    command = ("case \"$PWD\" in *.a[0-9]*) exit 0;; esac; echo hi > test-output.txt; echo 'FAILED t::x - y'; "
               "exit 1")
    settings = reload(repo, tests=command)
    Roles(monkeypatch, write_node_file)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    nodes = {item["id"]: item for item in supervisor.store.nodes(goal)}
    assert nodes["a"]["status"] == "failed" and "a-fix" in nodes
    assert row["status"] != "needs_human:could not abort the merge cleanly"


def test_untracked_files_do_not_count_as_dirty_and_links_survive_cleaning(sup_settings, repo, tmp_path):
    """M1: ``_dirty`` is tracked-only; ``recover`` cleans untracked files but keeps ``[worktree] link`` entries."""
    settings = sup_settings
    settings.data["worktree"] = {"link": ["shared_data"]}
    (repo / "shared_data").mkdir()
    (repo / "shared_data" / "keep.txt").write_text("keep")
    supervisor = Supervisor(settings)
    goal, fence, worktree, branch = make_goal(supervisor, settings, repo, graph_of(node("a", ["a"])))
    assert (worktree / "shared_data").is_symlink()
    (worktree / "junk.txt").write_text("x")
    (worktree / "junkdir").mkdir()
    (worktree / "junkdir" / "f").write_text("x")
    ctx = supervisor._context(fence)
    assert integrate._dirty(ctx) == []
    assert integrate.recover(ctx) is False  # nothing to repair: only artifacts, which are removed
    assert not (worktree / "junk.txt").exists() and not (worktree / "junkdir").exists()
    assert (worktree / "shared_data").is_symlink() and (repo / "shared_data" / "keep.txt").read_text() == "keep"
    (worktree / "app.py").write_text("changed\n")  # a tracked change is dirt
    assert integrate._dirty(ctx) == ["app.py"] and integrate.recover(ctx) is True
    assert (worktree / "app.py").read_text() == "print('hi')\n"


def crash_integration_tests_once(monkeypatch):
    real = integrate.run_tests_outcome
    state = {"crash": True}

    def crash_once(settings, cwd, log, override=None, **kwargs):
        if state["crash"]:
            state["crash"] = False
            raise KeyboardInterrupt  # the process dies while the integration tests run
        return real(settings, cwd, log, override, **kwargs)

    monkeypatch.setattr(integrate, "run_tests_outcome", crash_once)


@pytest.mark.parametrize("extra", ["", "[supervisor]\nmax_attempts = 1\n"])
def test_resume_after_crash_during_integration_merges_without_new_model_calls(repo, isolated_home, monkeypatch, extra):
    """M3 (and M2): a finished attempt is merged again, not re-executed, even on its last allowed attempt."""
    settings = reload(repo, supervisor=extra)
    roles = Roles(monkeypatch, write_node_file)
    now = [1000.0]
    store = GraphStore(settings.state_dir / "serve.db", clock=lambda: now[0])
    crash_integration_tests_once(monkeypatch)
    graph = graph_of(node("a", ["a"]))
    with pytest.raises(KeyboardInterrupt):
        Supervisor(settings, store=store, clock=lambda: now[0], owner="o1").start(
            graph, approve=approve_hash(graph, settings))
    goal = only_goal(store)
    assert store.node(goal, "a")["status"] == "merging" and store.attempt(goal, "a", 1)["status"] == "ready"
    calls_before = len(roles.calls)
    now[0] += 10_000
    Supervisor(settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    assert len(roles.calls) == calls_before  # no executor and no reviewer call
    assert store.node(goal, "a")["attempt"] == 1 and len(store.attempts(goal)) == 1
    row = store.goal(goal)
    assert row["phase"] == "ready" and store.node(goal, "a")["status"] == "done"
    assert store.effect(f"merge:{goal}.a")["state"] == "verified"
    assert git(repo, "rev-parse", f"harness/{goal}") == row["verified_head"] != row["base_sha"]


def test_resume_with_exhausted_attempts_ends_the_node_failed(repo, isolated_home, monkeypatch):
    """M2: a node reset to pending with no attempts left reaches a terminal state instead of raising."""
    settings = reload(repo, supervisor="[supervisor]\nmax_attempts = 1\n")

    def die(cwd):
        raise KeyboardInterrupt  # the process dies during the only allowed attempt

    Roles(monkeypatch, die)
    now = [1000.0]
    store = GraphStore(settings.state_dir / "serve.db", clock=lambda: now[0])
    graph = graph_of(node("a", ["a"]))
    with pytest.raises(KeyboardInterrupt):
        Supervisor(settings, store=store, clock=lambda: now[0], owner="o1").start(
            graph, approve=approve_hash(graph, settings))
    goal = only_goal(store)
    now[0] += 10_000
    Supervisor(settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    final = store.node(goal, "a")
    assert final["status"] == "failed" and "1 attempts used" in final["result"]["reason"]
    assert store.goal(goal)["phase"] == "failed"


def test_exception_after_update_ref_halts_resumably_and_resume_reconciles(sup_settings, monkeypatch, repo):
    """M4: the ref moved but the database did not; resume moves the ref back (CAS) and merges again."""
    roles = Roles(monkeypatch, write_node_file)
    real = gitops.update_ref
    state = {"boom": True}

    def boom(cwd, ref, new, old):
        real(cwd, ref, new, old)
        if state["boom"]:
            state["boom"] = False
            raise RuntimeError("disk I/O error after update-ref")

    monkeypatch.setattr(gitops, "update_ref", boom)
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    graph = graph_of(node("a", ["a"]))
    with pytest.raises(RuntimeError, match="after update-ref"):
        Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1").start(
            graph, approve=approve_hash(graph, sup_settings))
    goal = only_goal(store)
    row = store.goal(goal)
    assert row["phase"] == g.HALTED and row["status"].startswith("error:RuntimeError")
    assert git(repo, "rev-parse", f"harness/{goal}") != row["verified_head"]  # the branch is ahead of what was verified
    calls = len(roles.calls)
    now[0] += 10_000
    Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    row = store.goal(goal)
    assert row["phase"] == "ready" and len(roles.calls) == calls  # merged again, no new model call
    assert git(repo, "rev-parse", f"harness/{goal}") == row["verified_head"] != row["base_sha"]
    assert store.effect(f"merge:{goal}.a")["state"] == "verified"


def test_cas_mismatch_halts_resumably_and_resume_drops_the_foreign_commit(sup_settings, monkeypatch, repo):
    """M4: the branch moved behind the supervisor's back; resume puts it back on verified_head and re-merges."""
    roles = Roles(monkeypatch, write_node_file)
    real = gitops.commit_tree
    intruder = []

    def move_branch(cwd, tree, parents, message):
        # after the checks and the tests, just before the fenced update-ref
        new = real(cwd, tree, parents, message)
        if not intruder:
            intruder.append(git(cwd, "commit-tree", git(cwd, "rev-parse", "HEAD^{tree}"), "-p", "HEAD", "-m", "x"))
            git(cwd, "update-ref", f"refs/heads/harness/{cwd.name}", intruder[0])
        return new

    monkeypatch.setattr(gitops, "commit_tree", move_branch)
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    graph = graph_of(node("a", ["a"]))
    with pytest.raises(gitops.GitError):
        Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1").start(
            graph, approve=approve_hash(graph, sup_settings))
    goal = only_goal(store)
    row = store.goal(goal)
    assert row["phase"] == g.HALTED and row["verified_head"] == row["base_sha"]
    assert store.effect(f"merge:{goal}.a")["state"] == "started"
    calls = len(roles.calls)
    now[0] += 10_000
    Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    row = store.goal(goal)
    assert row["phase"] == "ready" and len(roles.calls) == calls
    assert git(repo, "rev-parse", f"harness/{goal}") == row["verified_head"]
    assert not gitops.is_ancestor(repo, intruder[0], f"harness/{goal}")  # only the unverified commit was dropped


def test_recover_refuses_a_branch_that_is_not_based_on_the_verified_head(sup_settings, repo):
    supervisor = Supervisor(sup_settings)
    goal, fence, worktree, branch = make_goal(supervisor, sup_settings, repo, graph_of(node("a", ["a"])))
    git(worktree, "checkout", "-q", "--orphan", "x")
    git(worktree, "commit", "-q", "--allow-empty", "-m", "unrelated")
    git(worktree, "branch", "-f", branch)
    git(worktree, "checkout", "-q", branch)
    with pytest.raises(integrate.NeedsHuman, match="not based on the verified head"):
        integrate.recover(supervisor._context(fence))


def test_fix_base_rebuild_conflict_goes_to_needs_human_without_a_crash(sup_settings, monkeypatch, repo):
    """M4: another node merged, the fix base no longer merges cleanly: the fix node needs a human."""
    real = gitops.merge_tree_commit
    calls = []

    def conflicting_rebuild(cwd, first, second, message):
        calls.append(message)
        if len(calls) > 1:  # the first call creates the fix node; the second rebuilds its base
            raise gitops.GitError("cannot merge trees: CONFLICT")
        return real(cwd, first, second, message)

    monkeypatch.setattr(gitops, "merge_tree_commit", conflicting_rebuild)
    supervisor, goal, row, _executions = fix_scenario(sup_settings, monkeypatch, None,
                                                      graph_of(node("a", ["a"]), node("b", ["b"])))
    assert len(calls) == 2
    nodes = {item["id"]: item for item in supervisor.store.nodes(goal)}
    assert nodes["a-fix"]["status"] == "needs_human"
    assert "cannot rebuild the fix base" in nodes["a-fix"]["result"]["reason"]
    assert nodes["b"]["status"] == "done"
    assert row["phase"] == "needs_human" and row["status"] == "fix_base_failed:a-fix"


def test_error_in_a_backend_run_closes_the_attempt_and_halts_resumably(sup_settings, monkeypatch, repo):
    """M4/R1: an unexpected exception from backend.run fails the attempt, not the node; resume retries it as N+1."""
    roles = Roles(monkeypatch, write_node_file)
    real_execute = pipeline.execute
    state = {"explode": True}

    def explode_on_a(settings, **kwargs):
        if state["explode"] and kwargs["run"].id.split(".")[1] == "a":
            raise RuntimeError("worktree vanished")
        return real_execute(settings, **kwargs)

    monkeypatch.setattr(pipeline, "execute", explode_on_a)
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    with pytest.raises(RuntimeError, match="worktree vanished"):
        Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1").start(
            TWO, approve=approve_hash(TWO, sup_settings))
    goal = only_goal(store)
    row = store.goal(goal)
    assert row["phase"] == g.HALTED and "worktree vanished" in row["status"] and row["lease_owner"] is None
    attempt = store.attempt(goal, "a", 1)
    assert attempt["status"] == "failed" and "worktree vanished" in attempt["outcome"]["error"]
    assert set(attempt["usage"]) >= {"tokens_used", "unmeasured_calls"}  # usage is recorded, even if empty
    assert store.node(goal, "a")["status"] == "pending" and store.node(goal, "a")["attempt"] == 1  # attempts remain
    assert "RuntimeError" in store.node(goal, "a")["result"]["reason"]
    state["explode"] = False
    Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    states = {item["id"]: item["status"] for item in store.nodes(goal)}
    assert states == {"a": "done", "b": "done"} and store.goal(goal)["phase"] == "ready"
    assert store.node(goal, "a")["attempt"] == 2 and store.attempt(goal, "a", 1)["status"] == "failed"
    assert roles.executors and {cwd.name.split(".")[1] for _r, _k, cwd in roles.calls} == {"a", "b"}


def test_failed_start_before_any_node_leaves_no_goal_and_no_worktree(sup_settings, monkeypatch, repo):
    """M4: a start that fails after the goal row exists removes what it created (nothing to resume)."""
    monkeypatch.setattr(integrate, "goal_baseline", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no disk")))
    supervisor = Supervisor(sup_settings)
    with pytest.raises(RuntimeError, match="no disk"):
        supervisor.start(TWO, approve=approve_hash(TWO, sup_settings))
    with supervisor.store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM goals").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM node_events").fetchone()[0] == 0
    assert git(repo, "branch", "--list", "harness/*") == ""
    wt = sup_settings.state_dir / "wt"
    assert not wt.exists() or list(wt.iterdir()) == []


def test_failed_worktree_creation_removes_the_goal_row_and_keeps_foreign_branches(sup_settings, monkeypatch, repo):
    monkeypatch.setattr(gitops, "create_worktree",
                        lambda *a, **k: (_ for _ in ()).throw(gitops.WorktreeCollision("occupied")))
    git(repo, "branch", "harness/precious")
    supervisor = Supervisor(sup_settings)
    with pytest.raises(gitops.WorktreeCollision):
        supervisor.start(TWO, approve=approve_hash(TWO, sup_settings))
    with supervisor.store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM goals").fetchone()[0] == 0
    assert "harness/precious" in git(repo, "branch", "--list", "harness/*")


def test_heartbeat_stops_the_runner_on_any_error_not_only_a_lost_fence(sup_settings, monkeypatch, repo):
    """m1: a database error while renewing means the lease is no longer renewed: the runner must stop."""
    supervisor = Supervisor(sup_settings)
    goal, fence, worktree, branch = make_goal(supervisor, sup_settings, repo, graph_of(node("a", ["a"])))
    roles = Roles(monkeypatch, write_node_file)

    def broken(fence, ttl):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(supervisor.store, "renew", broken)
    assert supervisor._beat(fence) is False and supervisor._cancel.lease_lost
    with pytest.raises(g.LeaseLost):
        supervisor._drive(fence)
    assert roles.calls == []
    supervisor._cancel = g.GoalCancellation()
    monkeypatch.setattr(budget, "option", lambda settings, key: "not a number")  # the thread itself fails
    supervisor._heartbeat(fence, threading.Event())
    assert supervisor._cancel.lease_lost


@pytest.mark.parametrize("lease,beat", [(60, 60), (60, 120), (180, 0), (180, -1)])
def test_heartbeat_must_be_shorter_than_the_lease(repo, isolated_home, monkeypatch, lease, beat):
    settings = reload(repo, supervisor=f"[supervisor]\nlease_seconds = {lease}\nheartbeat_seconds = {beat}\n")
    roles = Roles(monkeypatch, write_node_file)
    supervisor = Supervisor(settings)
    with pytest.raises(StartRefused, match="heartbeat_seconds"):
        supervisor.start(TWO, approve=approve_hash(TWO, settings))
    with supervisor.store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM goals").fetchone()[0] == 0
    goal, _fence, _worktree, _branch = make_goal(supervisor, settings, repo, graph_of(node("a", ["a"])))
    with pytest.raises(StartRefused, match="heartbeat_seconds"):
        Supervisor(settings, store=supervisor.store, owner="o2").resume(goal)
    assert roles.calls == []


def test_resume_uses_the_budget_the_goal_was_approved_with(repo, isolated_home, monkeypatch):
    """m2: today's stricter settings do not change a goal that was approved with larger limits."""
    settings = reload(repo)
    roles = Roles(monkeypatch, write_node_file)
    now = [1000.0]
    store = GraphStore(settings.state_dir / "serve.db", clock=lambda: now[0])
    supervisor = Supervisor(settings, store=store, clock=lambda: now[0], owner="o1")
    goal, fence, worktree, branch = make_goal(supervisor, settings, repo, graph_of(node("a", ["a"])))
    assert store.goal(goal)["budget"]["max_executor_rounds"] == 6
    stricter = reload(repo, supervisor="[supervisor.budget]\nmax_executor_rounds = 0\nmax_tokens = 1\n")
    assert budget.limits(stricter)["max_executor_rounds"] == 0
    assert budget.goal_limits(stricter, store.goal(goal))["max_executor_rounds"] == 6
    now[0] += 10_000
    Supervisor(stricter, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    assert len(roles.executors) == 1 and store.goal(goal)["phase"] == "ready"
    assert supervisor.status(goal)["budget"]["limits"]["max_executor_rounds"] == 6


@pytest.mark.parametrize("exc,goal_status", [
    (engines.QuotaExhausted("limit", usage=USAGE), "quota_exhausted"),
    (engines.BudgetExhausted("day", 0.0, usage=USAGE), "budget:role"),
])
def test_usage_carried_by_an_exhaustion_exception_is_added_to_the_goal(repo, isolated_home, monkeypatch, exc,
                                                                      goal_status):
    """m2: tokens spent by the call that ran into quota or budget count against the goal."""
    def stop(*args, **kwargs):
        raise exc

    monkeypatch.setattr(pipeline, "run_role", stop)
    supervisor, goal, row = run_goal(no_waiting(repo), graph_of(node("a", ["a"])))
    assert row["usage"]["tokens_used"] == 10 + 5 + 2 and row["usage"]["unmeasured_calls"] == 0
    assert row["phase"] == "parked" and row["status"] == goal_status
    assert supervisor.store.node(goal, "a")["status"] == "quota_parked"
    attempt = supervisor.store.attempt(goal, "a", 1)
    assert attempt["usage"]["tokens_used"] == 17 and attempt["status"] != "running"


def test_exhaustion_without_usage_adds_nothing(repo, isolated_home, monkeypatch):
    def stop(*args, **kwargs):
        raise engines.QuotaExhausted("no account")

    monkeypatch.setattr(pipeline, "run_role", stop)
    supervisor, goal, row = run_goal(no_waiting(repo), graph_of(node("a", ["a"])))
    assert row["usage"]["tokens_used"] == 0 and row["usage"]["unmeasured_calls"] == 0
    assert row["phase"] == "parked" and supervisor.store.node(goal, "a")["status"] == "quota_parked"


# --- S1a fix round 2 -----------------------------------------------------------------------------------

def flaky_execute_once(monkeypatch):
    real = pipeline.execute
    state = {"fail": True}

    def flaky(settings, **kwargs):
        if state["fail"]:
            state["fail"] = False
            raise gitops.GitError("transient: index.lock exists")
        return real(settings, **kwargs)

    monkeypatch.setattr(pipeline, "execute", flaky)


def test_transient_exception_then_resume_merges_both_nodes(sup_settings, monkeypatch, repo):
    """R1: the attempt that raised is closed as failed, the node goes back to pending, resume runs attempt 2."""
    roles = Roles(monkeypatch, write_node_file)
    flaky_execute_once(monkeypatch)
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    graph = graph_of(node("a", ["a"]), node("b", ["b"], deps=["a"]))
    with pytest.raises(gitops.GitError):
        Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1").start(
            graph, approve=approve_hash(graph, sup_settings))
    goal = only_goal(store)
    assert store.goal(goal)["phase"] == g.HALTED
    assert [(item["id"], item["status"], item["attempt"]) for item in store.nodes(goal)] == [
        ("a", "pending", 1), ("b", "pending", 0)]
    assert store.attempt(goal, "a", 1)["status"] == "failed"
    now[0] += 10_000
    Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    row = store.goal(goal)
    assert row["phase"] == "ready" and [item["status"] for item in store.nodes(goal)] == ["done", "done"]
    assert store.node(goal, "a")["attempt"] == 2 and store.node(goal, "b")["attempt"] == 1
    assert {cwd.name.split(".")[1] for _role, _kw, cwd in roles.calls} == {"a", "b"}


def test_exception_on_the_last_attempt_fails_the_node(repo, isolated_home, monkeypatch):
    """R1: with no attempt left an exception ends the node ``failed``; resume has nothing to retry."""
    settings = reload(repo, supervisor="[supervisor]\nmax_attempts = 1\n")
    Roles(monkeypatch, write_node_file)
    flaky_execute_once(monkeypatch)
    now = [1000.0]
    store = GraphStore(settings.state_dir / "serve.db", clock=lambda: now[0])
    graph = graph_of(node("a", ["a"]))
    with pytest.raises(gitops.GitError):
        Supervisor(settings, store=store, clock=lambda: now[0], owner="o1").start(
            graph, approve=approve_hash(graph, settings))
    goal = only_goal(store)
    assert store.node(goal, "a")["status"] == "failed" and store.goal(goal)["phase"] == g.HALTED
    now[0] += 10_000
    Supervisor(settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    assert store.node(goal, "a")["status"] == "failed" and store.goal(goal)["phase"] == "failed"


def test_start_failing_after_git_worktree_add_removes_the_worktree_and_branch(sup_settings, monkeypatch, repo):
    """R2: the link step of ``create_worktree`` fails after ``git worktree add`` succeeded."""
    sup_settings.data["worktree"] = {"link": ["shared"]}
    (repo / "shared").mkdir()

    def broken(self, *args, **kwargs):
        raise OSError("cannot link")

    monkeypatch.setattr(type(repo), "symlink_to", broken)
    supervisor = Supervisor(sup_settings)
    with pytest.raises(OSError, match="cannot link"):
        supervisor.start(TWO, approve=approve_hash(TWO, sup_settings))
    with supervisor.store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM goals").fetchone()[0] == 0
    assert git(repo, "branch", "--list", "harness/*") == ""
    wt = sup_settings.state_dir / "wt"
    assert not wt.exists() or list(wt.iterdir()) == []
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


@pytest.mark.parametrize("occupied", ["branch", "directory"])
def test_start_refused_by_a_name_collision_keeps_what_it_did_not_create(sup_settings, monkeypatch, repo, occupied):
    """R2: only a branch or directory that this start created is removed; a foreign one behind the collision stays."""
    monkeypatch.setattr(g, "new_goal_id", lambda *args, **kwargs: "gfixed")
    wt = sup_settings.state_dir / "wt" / "gfixed"
    if occupied == "branch":
        git(repo, "branch", "harness/gfixed")
    else:
        wt.mkdir(parents=True)
        (wt / "precious.txt").write_text("mine")
    supervisor = Supervisor(sup_settings)
    with pytest.raises(gitops.WorktreeCollision):
        supervisor.start(TWO, approve=approve_hash(TWO, sup_settings))
    with supervisor.store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM goals").fetchone()[0] == 0
    if occupied == "branch":
        assert "harness/gfixed" in git(repo, "branch", "--list", "harness/*")
    else:
        assert (wt / "precious.txt").read_text() == "mine"


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("ignore", ["none", "all", "dirty"])
def test_gitlink_in_a_child_is_refused_whatever_diff_ignoresubmodules_says(sup_settings, repo, ignore, keep):
    """R6a: a gitlink that stays in the final tree, or only in the history, is never merged."""
    def populate(cwd):
        git(cwd, "config", "diff.ignoreSubmodules", ignore)
        git(cwd, "update-index", "--add", "--cacheinfo", f"160000,{git(cwd, 'rev-parse', 'HEAD')},sub")
        git(cwd, "commit", "-q", "-m", "r1")
        if keep:
            (cwd / "sub").mkdir()  # an empty directory at the gitlink path: ``add -A`` keeps the entry
        else:
            git(cwd, "update-index", "--force-remove", "sub")
            git(cwd, "commit", "-q", "-m", "r2")
        (cwd / "legit.py").write_text("OK = 1\n")  # committed by the test helper

    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, populate)
    result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "fix_created" and "sub: adds a submodule/gitlink" in result.detail
    assert supervisor.store.goal(goal)["verified_head"] == attempt["base_sha"] == git(repo, "rev-parse", ctx.branch)
    assert "sub" not in git(repo, "ls-tree", "-r", "--name-only", ctx.branch).splitlines()


def test_git_replace_cannot_hide_a_secret_commit(sup_settings, repo):
    """R6b: a replace ref (it lives in the object store) must not make the checked history differ from the real one."""
    def populate(cwd):
        (cwd / "config").mkdir()
        (cwd / "config/.env.local").write_text("SECRET=1\n")
        git(cwd, "add", "-f", "-A")
        git(cwd, "commit", "-q", "-m", "r1")
        evil = git(cwd, "rev-parse", "HEAD")
        clean = git(cwd, "commit-tree", git(cwd, "rev-parse", "HEAD~1^{tree}"), "-p", git(cwd, "rev-parse", "HEAD~1"),
                    "-m", "r1")
        git(cwd, "replace", evil, clean)
        os.remove(cwd / "config/.env.local")
        (cwd / "legit.py").write_text("OK = 1\n")

    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, populate)
    result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "fix_created" and "config/.env.local" in result.detail
    assert "config/.env.local" not in git(repo, "--no-replace-objects", "log", "--name-only", "--format=",
                                          ctx.branch).split()
    assert supervisor.store.goal(goal)["verified_head"] == attempt["base_sha"]


@pytest.mark.parametrize("kind", ["shallow", "grafts"])
def test_integration_refuses_a_history_it_cannot_verify(sup_settings, repo, kind):
    """R6c: a shallow repository or a grafts file hides commits from ``base..head``: the node needs a human."""
    supervisor, goal, ctx, node_row, attempt = unsafe_setup(sup_settings, repo, put("ok.txt"))
    common = repo / ".git"
    if kind == "shallow":
        (common / "shallow").write_text(attempt["base_sha"] + "\n")
    else:
        (common / "info").mkdir(exist_ok=True)
        (common / "info" / "grafts").write_text("")
    result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "halt" and result.goal_status == "history_unverifiable:a" and kind in result.detail
    assert supervisor.store.node(goal, "a")["status"] == "needs_human"
    assert supervisor.store.goal(goal)["verified_head"] == attempt["base_sha"] == git(repo, "rev-parse", ctx.branch)
    assert supervisor.store.effect(f"merge:{goal}.a") is None  # nothing was started


def commit_ignore_rules(repo, text="/data\n__pycache__/\n.venv/\nnode_modules/\n"):
    (repo / ".gitignore").write_text(text)
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-qm", "ignore rules")


@pytest.mark.parametrize("keep", [None, '[".tox"]'])
def test_ignored_artifacts_of_a_test_run_do_not_survive_in_the_integration_worktree(repo, isolated_home, keep):
    """R7: ``__pycache__`` is ignored, so ``clean -fd`` left it; ``clean -fdx`` removes it, keeping the kept entries."""
    command = ("mkdir -p __pycache__ .venv .tox && echo poison > __pycache__/p.pyc && echo ok > .venv/ok "
               "&& echo ok > .tox/ok")
    settings = reload(repo, tests=command, supervisor=f"[supervisor]\nkeep_ignored = {keep}\n" if keep else "")
    commit_ignore_rules(repo, "/data\n__pycache__/\n.venv/\n.tox/\n")
    settings = config.load(repo)
    supervisor, goal, ctx, node_row, attempt = unsafe_setup(settings, repo, put("legit_other.py"))
    result = integrate.merge_node(ctx, node_row, attempt)
    assert result.status == "merged"
    assert not (ctx.worktree / "__pycache__").exists()
    kept = {".tox"} if keep else {".venv"}
    assert {name for name in (".venv", ".tox") if (ctx.worktree / name).exists()} == kept
    assert git(ctx.worktree, "status", "--porcelain") == ""


def test_recover_and_restore_remove_ignored_artifacts_but_not_links_or_kept_entries(sup_settings, repo, tmp_path):
    """R7: after a failed or aborted merge the ignored leftovers are gone too; links (``./shared_data/``) stay."""
    commit_ignore_rules(repo)
    settings = sup_settings
    settings.data["worktree"] = {"link": ["./shared_data/"]}
    (repo / "shared_data").mkdir()
    (repo / "shared_data" / "keep.txt").write_text("keep")
    supervisor = Supervisor(settings)
    goal, fence, worktree, branch = make_goal(supervisor, settings, repo, graph_of(node("a", ["a"])))
    ctx = supervisor._context(fence)
    assert (worktree / "shared_data").is_symlink()
    (worktree / "__pycache__").mkdir()
    (worktree / "__pycache__" / "p.pyc").write_text("poison")
    (worktree / "node_modules").mkdir()
    (worktree / "node_modules" / "m.js").write_text("kept")
    assert integrate.recover(ctx) is False  # nothing to repair; the artifact is removed anyway
    assert not (worktree / "__pycache__").exists() and (worktree / "node_modules" / "m.js").exists()
    (worktree / "__pycache__").mkdir()
    (worktree / "__pycache__" / "p.pyc").write_text("poison")
    (worktree / "app.py").write_text("changed\n")
    assert integrate.recover(ctx) is True  # restore path
    assert not (worktree / "__pycache__").exists() and (worktree / "node_modules" / "m.js").exists()
    assert (worktree / "shared_data").is_symlink() and (repo / "shared_data" / "keep.txt").read_text() == "keep"


def test_usage_of_calls_made_before_an_exhaustion_exception_is_added_to_the_goal(repo, isolated_home, monkeypatch):
    """R8: the executor call that finished before the reviewer ran into quota counts, plus the exception's tokens."""
    usage = {"input": 10, "output": 5, "cached": 20, "total": None}  # 17 quota tokens a call

    def fake(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "reviewer":
            raise engines.QuotaExhausted("limit", usage=usage)
        write_node_file(cwd)
        return engines.CallResult(ok=True, text="done", role=role, model="fake", account="t", seconds=0,
                                  log_path=None, usage=usage)

    monkeypatch.setattr(pipeline, "run_role", fake)
    supervisor, goal, row = run_goal(no_waiting(repo), graph_of(node("a", ["a"])))
    assert row["status"] == "quota_exhausted"
    assert row["usage"] == {"executor_calls": 1, "reviewer_calls": 0, "tokens_used": 34, "unmeasured_calls": 0}
    assert supervisor.store.attempt(goal, "a", 1)["usage"] == row["usage"]


def test_usage_of_calls_made_before_another_exception_is_added_to_the_goal(sup_settings, monkeypatch):
    """R8: a generic error carries no usage; what ``execute`` recorded still counts against the call limits."""
    usage = {"input": 10, "output": 5, "cached": 20, "total": None}
    state = {"reviews": 0}

    def fake(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "reviewer":
            state["reviews"] += 1
            if state["reviews"] == 1:
                raise RuntimeError("reviewer crashed")
            return engines.CallResult(ok=True, text=APPROVE, role=role, model="fake", account="t", seconds=0,
                                      log_path=None, usage=usage)
        write_node_file(cwd)
        return engines.CallResult(ok=True, text="done", role=role, model="fake", account="t", seconds=0,
                                  log_path=None, usage=usage)

    monkeypatch.setattr(pipeline, "run_role", fake)
    now = [1000.0]
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: now[0])
    graph = graph_of(node("a", ["a"]))
    with pytest.raises(RuntimeError, match="reviewer crashed"):
        Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o1").start(
            graph, approve=approve_hash(graph, sup_settings))
    goal = only_goal(store)
    assert store.goal(goal)["usage"] == {"executor_calls": 1, "reviewer_calls": 0, "tokens_used": 17,
                                         "unmeasured_calls": 0}
    now[0] += 10_000
    Supervisor(sup_settings, store=store, clock=lambda: now[0], owner="o2").resume(goal)
    row = store.goal(goal)
    assert row["phase"] == "ready"
    assert row["usage"] == {"executor_calls": 2, "reviewer_calls": 1, "tokens_used": 51, "unmeasured_calls": 0}


# --- quota: park, wait, go on (S1b, part B) --------------------------------------------------------------

ONE = graph_of(node("a", ["a"]))


def quota(reset_at=None, usage=None):
    return engines.QuotaExhausted("limit", reset_at=reset_at, usage=usage)


def test_quota_in_an_executor_call_parks_and_the_same_attempt_goes_on(repo, isolated_home, monkeypatch):
    settings = reload(repo, supervisor="[supervisor.budget]\nmax_wall_time = 10\n")  # the wait is not run time
    roles = Stops(monkeypatch, {0: quota(1600.0, USAGE)})
    supervisor, now = patient(settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, settings))
    store, row = supervisor.store, supervisor.store.goal(supervisor.last_goal)
    assert goal == supervisor.last_goal and row["phase"] == "ready" and row["wake_at"] is None
    assert now[0] == 1600 and row["idle"] == 600
    assert roles.order == ["executor a1", "executor a1", "reviewer a1"]
    assert pipeline.INTERRUPTED not in roles.prompts[0] and pipeline.INTERRUPTED in roles.prompts[1]
    attempt = store.attempt(goal, "a", 1)
    assert row["usage"] == {"executor_calls": 1, "reviewer_calls": 1, "tokens_used": 17, "unmeasured_calls": 2}
    assert attempt["usage"] == row["usage"] and attempt["status"] == "ready"
    [checkpoint] = [effect for effect in store.effects(goal) if effect["kind"] == "checkpoint"]
    assert checkpoint["state"] == "done" and gitops.is_ancestor(repo, checkpoint["sha"], attempt["head_sha"])
    assert git(repo, "show", f"{checkpoint['sha']}:a/half.py") == "HALF = 1"
    assert "a/half.py" in branch_files(repo, f"harness/{goal}")


def test_quota_in_the_reviewer_does_not_pay_the_executor_twice(repo, isolated_home, monkeypatch):
    # The one executor call that the goal may make is spent when it parks: the review of it must still run.
    settings = reload(repo, supervisor="[supervisor.budget]\nmax_executor_rounds = 1\n")
    roles = Stops(monkeypatch, {1: quota(1100.0)})
    supervisor, _now = patient(settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, settings))
    row = supervisor.store.goal(goal)
    assert row["phase"] == "ready" and roles.order == ["executor a1", "reviewer a1", "reviewer a1"]
    assert (row["usage"]["executor_calls"], row["usage"]["reviewer_calls"]) == (1, 1)
    attempt = supervisor.store.attempt(goal, "a", 1)
    assert "checkpoint" not in git(repo, "log", "--format=%s", attempt["branch"])  # the round was committed already


@pytest.mark.parametrize("last,after", [(APPROVE, []), (CHANGES, ["executor a2", "reviewer a2"])])
def test_quota_in_a_fix_round_keeps_the_findings_and_the_rounds_left(sup_settings, monkeypatch, last, after):
    roles = Stops(monkeypatch, {2: quota(1100.0)}, verdicts=[CHANGES, last])
    supervisor, _now = patient(sup_settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, sup_settings))
    assert supervisor.store.goal(goal)["phase"] == "ready"
    # Two rounds an attempt: the second is done again after the stop, and there is no third one.
    assert roles.order == ["executor a1", "reviewer a1", "executor a1", "executor a1", "reviewer a1", *after]
    assert all("wrong value" in prompt for prompt in roles.prompts[2:5])
    # The second executor call wrote nothing new: the round still counts the work of the call that was stopped.
    first = supervisor.store.attempt(goal, "a", 1)
    assert first["status"] == ("changes" if after else "ready") and first["outcome"]["rounds"] == 2


def test_an_unknown_reset_time_waits_longer_each_time_and_not_beyond_park_hold(repo, isolated_home, monkeypatch):
    settings = reload(repo, supervisor="[supervisor]\npark_hold = 200\n")
    roles = Stops(monkeypatch, {0: quota(), 1: quota(), 2: quota()})
    supervisor, now = patient(settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, settings))
    row = supervisor.store.goal(goal)
    # 60 s, then 120 s; the next 240 s are more than this process has left.
    assert now[0] == 1180 and row["wake_at"] == 1180 + 240 and len(roles.calls) == 3
    assert (row["phase"], row["status"], row["lease_owner"]) == ("parked", "quota_exhausted", None)
    status = supervisor.status(goal)
    assert status["wake_at"] == 1420 and [item["status"] for item in status["nodes"]] == ["quota_parked"]
    supervisor.resume(goal)  # a person may go on before the time has come
    row = supervisor.store.goal(goal)
    assert now[0] == 1180 and row["phase"] == "ready" and supervisor.status(goal)["wake_at"] is None
    assert roles.order == ["executor a1"] * 4 + ["reviewer a1"]


def test_a_role_budget_parks_until_its_period_ends(sup_settings, monkeypatch):
    roles = Stops(monkeypatch, {0: engines.BudgetExhausted("day", 1700.0)})
    supervisor, now = patient(sup_settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, sup_settings))
    assert supervisor.store.goal(goal)["phase"] == "ready" and now[0] == 1700 and len(roles.calls) == 3


@pytest.mark.parametrize("value", ["\"soon\"", "[]"])
def test_park_hold_must_be_a_number(repo, isolated_home, value):
    settings = reload(repo, supervisor=f"[supervisor]\npark_hold = {value}\n")
    with pytest.raises(StartRefused, match="park_hold"):
        Supervisor(settings).start(ONE, approve=approve_hash(ONE, settings))


@pytest.mark.parametrize("policy", ["route", "park"])
def test_the_fallback_policy_of_code_nodes(repo, isolated_home, monkeypatch, policy):
    settings = reload(repo, supervisor=f"[supervisor.fallback]\ncode = \"{policy}\"\n")
    roles = Roles(monkeypatch, write_node_file)
    run_goal(settings, ONE)
    assert [kwargs.get("allow_fallback", True) for _role, kwargs, _cwd in roles.calls] == [policy == "route"] * 2


def test_a_call_that_another_role_answered_is_reported_also_after_a_stop(sup_settings, monkeypatch):
    roles = Stops(monkeypatch, {1: quota(1100.0)})

    def routed(settings, role, prompt, **kwargs):
        result = roles(settings, role, prompt, **kwargs)
        result.role = "executor_gm" if role == "executor" else role
        return result

    monkeypatch.setattr(pipeline, "run_role", routed)
    supervisor, _now = patient(sup_settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, sup_settings))
    assert "a attempt 1, round 1: executor_gm (fake) instead of executor" in supervisor.status(goal)["notes"]


def parked_goal(settings, monkeypatch, stops):
    roles = Stops(monkeypatch, stops)
    supervisor, now = patient(settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, settings))
    assert supervisor.store.goal(goal)["phase"] == "parked"
    return roles, supervisor, goal, now


def test_a_checkpoint_whose_branch_moved_is_not_resumed(repo, isolated_home, monkeypatch):
    settings = no_waiting(repo)
    roles, supervisor, goal, _now = parked_goal(settings, monkeypatch, {0: quota(usage=USAGE)})
    worktree, _branch = gitops.worktree_names(settings, g.attempt_name(goal, "a", 1))
    git(worktree, "commit", "-q", "--allow-empty", "-m", "not from the harness")
    supervisor.resume(goal)
    store = supervisor.store
    assert store.goal(goal)["phase"] == "ready" and roles.order == ["executor a1", "executor a2", "reviewer a2"]
    first = store.attempt(goal, "a", 1)
    assert first["status"] == "discarded" and first["usage"]["tokens_used"] == 17
    assert store.goal(goal)["usage"]["tokens_used"] == 17  # counted when it parked, and not again
    assert store.effect(f"discard:{g.attempt_name(goal, 'a', 1)}")["state"] == "done"


def test_a_checkpoint_the_test_policy_refuses_is_not_committed(repo, isolated_home, monkeypatch):
    def preflight(settings, worktree, command, *, log):
        if (worktree / "a" / "half.py").exists():
            raise testbox.PolicyRefused("not a tree to test")

    monkeypatch.setattr(testbox, "preflight", preflight)
    roles, supervisor, goal, _now = parked_goal(no_waiting(repo), monkeypatch, {0: quota()})
    attempt = supervisor.store.attempt(goal, "a", 1)
    assert git(repo, "rev-parse", attempt["branch"]) == attempt["base_sha"] == attempt["head_sha"]
    supervisor.resume(goal)  # the run goes on and ends as it would have without the stop
    item = supervisor.store.node(goal, "a")
    assert item["status"] == "env_blocked" and len(roles.calls) == 1


def test_a_checkpoint_that_fails_still_counts_the_tokens(sup_settings, monkeypatch):
    def refuse(*args):
        try:
            raise FileNotFoundError(".git")
        except FileNotFoundError:
            raise gitops.GitTamperError("not the .git that git wrote") from None

    Stops(monkeypatch, {0: quota(usage=USAGE)})
    monkeypatch.setattr(pipeline, "stage_and_commit", refuse)
    supervisor, goal, row = run_goal(sup_settings, ONE)
    assert row["status"] == "blocked:worktree_tampered:a" and row["usage"]["tokens_used"] == 17
    assert supervisor.store.node(goal, "a")["status"] == "env_blocked"


def test_a_cancel_while_the_work_is_saved_counts_the_tokens(sup_settings, monkeypatch, repo):
    checkpoint = pipeline.checkpoint

    def cancelled(*args):
        head = checkpoint(*args)
        supervisor.store.request_cancel(supervisor.last_goal)
        return head

    Stops(monkeypatch, {0: quota(usage=USAGE)})
    monkeypatch.setattr(pipeline, "checkpoint", cancelled)
    supervisor = Supervisor(sup_settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, sup_settings))
    row = supervisor.store.goal(goal)
    assert row["phase"] == "cancelled" and row["usage"]["tokens_used"] == 17


def test_the_goal_wakes_when_the_account_can_be_called_not_at_the_reset(sup_settings, monkeypatch):
    stop = engines.QuotaExhausted("limit", reset_at=1600.0, retry_at=1630.0)
    roles = Stops(monkeypatch, {0: stop})
    supervisor, now = patient(sup_settings)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, sup_settings))
    assert 1630 <= now[0] < 1632 and roles.order == ["executor a1", "executor a1", "reviewer a1"]
    assert supervisor.store.goal(goal)["phase"] == "ready"
    assert not supervisor.status(goal)["nodes"][0]["reason"]  # no longer "quota exhausted"


def test_cancel_of_a_parked_goal(repo, isolated_home, monkeypatch):
    main = git(repo, "rev-parse", "main")
    roles, supervisor, goal, _now = parked_goal(no_waiting(repo), monkeypatch, {0: quota(usage=USAGE)})
    head = supervisor.store.attempt(goal, "a", 1)["head_sha"]
    assert supervisor.cancel(goal)
    assert_cancelled(supervisor, goal, repo, main, {"a": "cancelled"})
    attempt = supervisor.store.attempt(goal, "a", 1)
    assert attempt["status"] == "cancelled" and git(repo, "rev-parse", attempt["branch"]) == head
    assert supervisor.store.goal(goal)["usage"]["tokens_used"] == attempt["usage"]["tokens_used"] == 17
    assert len(roles.calls) == 1


@pytest.mark.parametrize("event", ["cancel", "taken"])
def test_the_waiting_process_leaves_the_goal_to_a_cancel_or_another_runner(sup_settings, monkeypatch, event):
    roles = Stops(monkeypatch, {0: quota(1600.0)})
    other = []

    def on_sleep(now):
        if now == 1010:
            goal = supervisor.last_goal
            other.append(supervisor.store.request_cancel(goal) if event == "cancel"
                         else supervisor.store.claim(goal, "other", 180))

    supervisor, now = patient(sup_settings, on_sleep)
    goal = supervisor.start(ONE, approve=approve_hash(ONE, sup_settings))
    row = supervisor.store.goal(goal)
    assert other and now[0] == 1010 and len(roles.calls) == 1
    assert (row["phase"], row["lease_owner"]) == (("cancelled", None) if event == "cancel" else ("parked", "other"))
