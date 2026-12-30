"""A finished goal as a pull request (``ah ship``), a local merge (``ah merge``) and nothing (``ah clean``)."""

import json
import sqlite3

import pytest
from test_integrity import GOOD, WEAK, Reviewer
from test_ship import URL, Github, sent
from test_supervisor import (  # noqa: F401  (sup_settings: a fixture used by name)
    Roles,
    graph_of,
    node,
    reload,
    run_goal,
    sup_settings,
    write_node_file,
)

from agent_harness import cli, engines, integrate, pipeline, ship
from agent_harness.supervisor import Supervisor
from conftest import commit, git

pytestmark = pytest.mark.usefixtures("stand_in_sandbox")

GRAPH = graph_of(node("a", ["a"]), node("b", ["b"], deps=["a"]))


@pytest.fixture
def github(repo, tmp_path, monkeypatch):
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", str(bare))
    git(repo, "remote", "add", "origin", str(bare))
    git(repo, "push", "-q", "origin", "main")
    fake = Github("")
    monkeypatch.setattr(ship, "gh", fake)

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            (cwd / "ci.py").write_text("FIXED = 1\n")
            fake.ci = "pass"
        return engines.CallResult(True, json.dumps({"verdict": "approve", "issues": []}), role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "run_role", role)
    monkeypatch.setattr(ship, "failed_log", lambda worktree, branch: "FAILED")
    fake.remote = bare
    return fake


@pytest.fixture
def finished(repo, sup_settings, github, monkeypatch):  # noqa: F811
    """``finished()`` runs the goal to its end and returns its id, integration worktree and branch."""
    def run(**config):
        settings = reload(repo, **config) if config else sup_settings
        Roles(monkeypatch, write_node_file)
        _supervisor, goal, row = run_goal(settings, GRAPH)
        assert row["phase"] == ("partial" if config else "ready")
        return goal, *integrate.integration_names(settings, goal)
    return run


def pushed(github):
    return [ref for ref in git(github.remote, "for-each-ref", "--format=%(refname:short)").split() if ref != "main"]


def test_a_ready_goal_becomes_a_pull_request(finished, github, repo, capsys):
    goal, worktree, branch = finished()
    main = git(repo, "rev-parse", "main")
    assert cli.main(["ship", goal]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == URL
    assert pushed(github) == [branch]
    assert git(github.remote, "rev-parse", branch) == git(repo, "rev-parse", branch) != main
    [create] = [call for call in github.calls if call[:2] == ("pr", "create")]
    assert create[create.index("--base") + 1] == "main" and create[create.index("--head") + 1] == branch
    title, body, _review = sent(github)
    assert title == "demo"
    assert body == ("demo\n\n- tests: passed — exit code 0\n"
                    "- a (code): done, tests: passed\n  - review: approve\n"
                    "- b (code): done, tests: passed\n  - review: approve\n\n"
                    f"Prepared with agent-harness, run {goal}\n")
    assert git(repo, "rev-parse", "main") == main and github.count("pr", "merge") == 0
    assert cli.main(["runs"]) == 0
    assert any(line.startswith(goal + " ") and URL in line for line in capsys.readouterr().out.splitlines())
    assert cli.main(["clean", goal]) == 0
    assert not worktree.exists() and git(repo, "branch", "--list", branch)


@pytest.mark.parametrize("tests,merges", [("true", 1), ("", 0)])
def test_only_a_ready_goal_is_merged_by_policy(finished, github, tests, merges):
    goal, _worktree, _branch = finished(**({} if tests else {"tests": tests}))
    assert cli.main(["ship", goal, "--merge", "auto"]) == 0
    assert github.count("pr", "merge") == merges
    _title, body, _review = sent(github)
    assert ("**Not finished:** final_tests:not_configured" in body) == (not merges)


@pytest.mark.parametrize("phase,says", [
    ("run", "ah goal resume"), ("halted", "ah goal resume"), ("parked", "ah goal cancel"),
    ("cancelled", "not ready"), ("failed", "not ready"), ("needs_human", "not ready")])
def test_a_goal_that_did_not_finish_is_refused(finished, github, repo, sup_settings, capsys, phase, says):  # noqa: F811
    goal, worktree, _branch = finished()
    main = git(repo, "rev-parse", "main")
    with sqlite3.connect(sup_settings.state_dir / "serve.db") as db:
        db.execute("UPDATE goals SET phase = ? WHERE id = ?", (phase, goal))
    for command in ("ship", "merge"):
        assert cli.main([command, goal]) == 1
        assert says in capsys.readouterr().err
    assert pushed(github) == [] and not github.calls and git(repo, "rev-parse", "main") == main
    if "ah goal" in says:  # it still needs its worktree
        assert cli.main(["clean", goal]) == 1 and worktree.exists()


def test_a_branch_that_moved_after_the_final_tests_is_refused(finished, github, repo, capsys):
    goal, worktree, _branch = finished()
    commit(worktree, "late.py")
    for command in ("ship", "merge"):
        assert cli.main([command, goal]) == 1
        assert "not at the verified head" in capsys.readouterr().err
    assert pushed(github) == [] and not (repo / "late.py").exists()


def test_a_ci_fix_belongs_to_the_goal_when_it_is_shipped_again(finished, github, sup_settings, capsys):  # noqa: F811
    goal, worktree, branch = finished()
    github.ci = "fail"
    assert cli.main(["ship", goal]) == 0
    fixed = git(worktree, "rev-parse", "HEAD")
    assert git(github.remote, "rev-parse", branch) == fixed and (worktree / "ci.py").exists()
    assert pipeline.load_run(sup_settings, goal)["shipped_head"] == fixed
    assert cli.main(["ship", goal]) == 0 and github.count("pr", "create") == 1
    capsys.readouterr()
    assert cli.main(["merge", goal]) == 1  # the final tests of the goal never saw the fix
    assert "not at the verified head" in capsys.readouterr().err
    commit(worktree, "late.py")
    assert cli.main(["ship", goal]) == 1
    assert git(github.remote, "rev-parse", branch) == fixed


def test_agent_configuration_that_appeared_during_the_goal_is_not_shipped(finished, github, capsys):
    goal, worktree, _branch = finished()
    (worktree / ".mcp.json").write_text("{}")
    assert cli.main(["ship", goal]) == 1
    assert ".mcp.json" in capsys.readouterr().err and pushed(github) == []


@pytest.mark.parametrize("known", [True, False])
def test_a_changed_test_reaches_the_pull_request_with_its_reason(repo, sup_settings, github, monkeypatch,  # noqa: F811
                                                                 known):
    """``known`` is false when no node's review can be found that accepted the change."""
    (repo / "test_value.py").write_text(GOOD)
    git(repo, "add", "test_value.py")
    git(repo, "commit", "-qm", "test")
    Reviewer(monkeypatch, [{"test_value.py": WEAK}], lambda ids: [
        {"id": each, "accepted": True, "reason": "the task sets VALUE to 2"} for each in ids])
    if not known:
        monkeypatch.setattr(Supervisor, "_attempt_meta", lambda *args: {})
    _supervisor, goal, row = run_goal(sup_settings, graph_of(node("a", ["test_value.py"])))
    assert (row["phase"], row["status"]) == (("ready", "final tests passed") if known else
                                             ("partial", "tests_changed:1"))
    assert cli.main(["ship", goal, "--merge", "auto"]) == 0
    _title, body, _review = sent(github)
    assert "`assert VALUE == 1` → `assert VALUE == 2`. Reviewer: " + (
        "the task sets VALUE to 2\n" if known else "**not accepted**\n") in body
    assert ("**Not finished:** tests_changed:1" in body) is not known
    assert github.count("pr", "merge") == int(known)


def test_each_node_answers_for_its_own_changes(repo, sup_settings, github, monkeypatch):  # noqa: F811
    """One node renames a test, the next one changes it: over the whole goal that is a deleted test."""
    (repo / "test_value.py").write_text(GOOD)
    git(repo, "add", "test_value.py")
    git(repo, "commit", "-qm", "test")
    renamed = GOOD.replace("test_value", "test_number")
    roles = Reviewer(monkeypatch, [{"test_value.py": renamed}, {"test_value.py": renamed.replace("== 1", "== 2")}],
                     lambda ids: [{"id": each, "accepted": True, "reason": "asked for"} for each in ids])
    graph = graph_of(node("a", ["test_value.py"]), node("b", ["test_value.py"], deps=["a"]))
    supervisor, goal, row = run_goal(sup_settings, graph)
    assert (row["phase"], row["status"]) == ("ready", "final tests passed") and len(roles.prompts) == 2
    [item] = supervisor.record(goal)["changed_tests"]
    assert (item["test"], item["accepted"], item["reason"]) == ("test_number", True, "asked for")
    assert cli.main(["ship", goal, "--merge", "auto"]) == 0 and github.count("pr", "merge") == 1


def test_a_ci_fix_that_weakens_a_test_leaves_the_goal_to_a_person(repo, finished, github, monkeypatch, capsys):
    (repo / "test_value.py").write_text(GOOD)
    git(repo, "add", "test_value.py")
    git(repo, "commit", "-qm", "test")
    goal, _worktree, _branch = finished()
    github.ci = "fail"

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            (cwd / "test_value.py").write_text(WEAK)
            github.ci = "pass"
        return engines.CallResult(True, '{"verdict": "approve", "issues": []}', role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "run_role", role)
    for _again in range(2):  # the second time the fix is already there
        assert cli.main(["ship", goal, "--merge", "auto"]) == 0
        assert "without an accepted reason: `test_value.py::test_value`" in capsys.readouterr().out
    assert github.count("pr", "merge") == 0


def test_a_ready_goal_is_merged_locally(finished, repo):
    goal, _worktree, branch = finished()
    assert cli.main(["merge", goal]) == 0
    assert (repo / "a" / "mod.py").exists() and (repo / "b" / "mod.py").exists()
    assert git(repo, "log", "-1", "--format=%s") == f"Merge {branch}"


def test_a_partial_goal_is_not_merged_locally(finished, repo, capsys):
    goal, _worktree, _branch = finished(tests="")
    main = git(repo, "rev-parse", "main")
    assert cli.main(["merge", goal]) == 1
    assert f"`ah ship {goal}`" in capsys.readouterr().err and git(repo, "rev-parse", "main") == main


def test_a_goal_is_not_merged_into_a_rewritten_base(finished, repo, capsys):
    goal, _worktree, _branch = finished()
    git(repo, "commit", "-q", "--amend", "-m", "rewritten")
    main = git(repo, "rev-parse", "main")
    assert cli.main(["merge", goal]) == 1
    assert "main no longer contains" in capsys.readouterr().err and git(repo, "rev-parse", "main") == main
