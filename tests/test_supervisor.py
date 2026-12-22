import json
import os
import threading

import pytest

from agent_harness import config, engines, gitops, integrate, pipeline
from agent_harness.core import graph as g
from agent_harness.core.graph import GraphStore
from agent_harness.decompose import validate_graph
from agent_harness.supervisor import ApprovalRefused, StartRefused, Supervisor
from conftest import git

APPROVE = json.dumps({"verdict": "approve", "issues": []})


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


def write_node_file(cwd):
    directory = cwd / node_of(cwd)
    directory.mkdir(exist_ok=True)
    (directory / "mod.py").write_text(f"VALUE = {len(os.listdir(cwd))}\n")


def run_goal(settings, graph, **kwargs):
    supervisor = Supervisor(settings)
    goal = supervisor.start(graph, approve=approve_hash(graph, settings), **kwargs)
    return supervisor, goal, supervisor.store.goal(goal)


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

    def failing_once(settings, cwd, log, override=None):
        seen.append(cwd)
        if len(seen) == 1:
            log.write_text("FAILED tests/test_x.py::test_a - boom\n")
            return pipeline.TestOutcome("failed", "1 failed")
        return real(settings, cwd, log, override)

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


def test_integration_failure_twice_goes_to_needs_human(sup_settings, monkeypatch):
    Roles(monkeypatch, write_node_file)

    def always_fail(settings, cwd, log, override=None):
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

    def failing_a_once(settings, cwd, log, override=None):
        if not state["failed"] and (cwd / "a" / "mod.py").exists():
            state["failed"] = True
            log.write_text("FAILED tests/test_x.py::test_a - boom\n")
            return pipeline.TestOutcome("failed", "1 failed")
        return real(settings, cwd, log, override)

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

    def fail_a_once(settings, cwd, log, override=None):
        if not failed_once and (cwd / "a" / "mod.py").exists():
            failed_once.append(1)
            log.write_text("FAILED t::test_child - x\n")
            return pipeline.TestOutcome("failed", "1 failed")
        return real(settings, cwd, log, override)

    monkeypatch.setattr(integrate, "run_tests_outcome", fail_a_once)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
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
    """Integration judges against the goal baseline, never a node's tests.base.log."""
    settings = reload(repo, tests="echo 'FAILED t::test_base - x'; exit 1", baseline=True)
    Roles(monkeypatch, write_node_file)
    goal_baselines = []
    real = integrate.judge_outcome

    def spy(outcome, summary, output, baseline):
        goal_baselines.append(set(baseline))
        return real(outcome, summary, output, baseline)

    monkeypatch.setattr(integrate, "judge_outcome", spy)
    supervisor, goal, row = run_goal(settings, graph_of(node("a", ["a"])))
    assert row["baseline"]["failing"] == ["t::test_base"] and row["baseline"]["outcome"] == "failed"
    assert goal_baselines and all(item == {"t::test_base"} for item in goal_baselines)
    # a poisoned node baseline log has no effect
    log = settings.state_dir / "runs" / g.attempt_name(goal, "a", 1) / "tests.base.log"
    log.write_text("FAILED t::something_else - y\n")
    assert integrate.goal_baseline  # baseline is stored on the goal, not read from the node
    assert row["baseline"]["failing"] == ["t::test_base"]
    assert supervisor.store.node(goal, "a")["status"] == "done"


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
    assert supervisor._lost.is_set()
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
