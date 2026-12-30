import json
import re
from types import SimpleNamespace

import pytest
from test_supervisor import Roles, graph_of, make_goal, node, reload, write_node_file

from agent_harness import cli, config, supervisor
from conftest import git

pytestmark = pytest.mark.usefixtures("stand_in_sandbox")


def write_graph(tmp_path, graph):
    path = tmp_path / "g.json"
    path.write_text(json.dumps(graph))
    return str(path)


def ah(*argv):
    return cli.main(list(argv))


def graph_hash(out):
    return re.search(r"^graph ([0-9a-f]{64})$", out, re.M).group(1)


@pytest.fixture
def cli_repo(repo, isolated_home):
    reload(repo)
    return repo


TWO = graph_of(node("a", ["a"]), node("b", ["b"]))


def count_goals(settings):
    from agent_harness.core.graph import GraphStore

    store = GraphStore(settings.state_dir / "serve.db")
    with store._db() as db:
        return db.execute("SELECT COUNT(*) FROM goals").fetchone()[0]


def test_dry_run_prints_hash_dispatches_nothing(cli_repo, tmp_path, monkeypatch, capsys):
    roles = Roles(monkeypatch, write_node_file)
    assert ah("orchestrate", "--graph", write_graph(tmp_path, TWO), "--dry-run") == 0
    out = capsys.readouterr().out
    assert len(graph_hash(out)) == 64 and "a [code" in out and "budget" in out
    assert roles.calls == []
    wt = cli_repo / ".agent-harness" / "state" / "wt"
    assert not wt.exists() or not list(wt.iterdir())
    assert count_goals(config.load(cli_repo)) == 0


def test_dry_run_prints_added_overlap_edges(cli_repo, tmp_path, capsys):
    overlapping = graph_of(node("a", ["a"]), node("b", ["a/inner"]))
    assert ah("orchestrate", "--graph", write_graph(tmp_path, overlapping), "--dry-run") == 0
    assert "added overlap edge a -> b" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [[], ["--approve", "0" * 64]])
def test_approve_missing_or_wrong_refuses_exit_2_and_prints_hash(cli_repo, tmp_path, monkeypatch, capsys, extra):
    roles = Roles(monkeypatch, write_node_file)
    code = ah("orchestrate", "--graph", write_graph(tmp_path, TWO), *extra)
    captured = capsys.readouterr()
    assert code == 2 and len(graph_hash(captured.out)) == 64 and graph_hash(captured.out) in captured.err
    assert roles.calls == []
    assert count_goals(config.load(cli_repo)) == 0


def test_orchestrate_run_status_json_and_exit_codes(cli_repo, tmp_path, monkeypatch, capsys):
    Roles(monkeypatch, write_node_file)
    path = write_graph(tmp_path, TWO)
    ah("orchestrate", "--graph", path, "--dry-run")
    digest = graph_hash(capsys.readouterr().out)
    main_before = git(cli_repo, "rev-parse", "main")
    assert ah("orchestrate", "--graph", path, "--approve", digest) == 0
    goal = re.search(r"goal (g\S+): ready", capsys.readouterr().out).group(1)
    assert git(cli_repo, "rev-parse", "main") == main_before
    assert ah("goal", "status", goal, "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["goal"] == goal and status["phase"] == "ready" and status["graph_hash"] == digest
    assert {node["id"]: node["status"] for node in status["nodes"]} == {"a": "done", "b": "done"}
    assert set(status) >= {"budget", "unmeasured_calls", "notes", "verified_head", "branch", "nodes"}
    assert ah("goal", "status", goal) == 0
    assert f"goal {goal}: ready" in capsys.readouterr().out
    # a finished goal cannot be resumed
    assert ah("goal", "resume", goal) == 2
    assert ah("goal", "cancel", goal) == 1
    assert f"goal {goal} is ready" in capsys.readouterr().err


def test_partial_goal_exits_1(repo, isolated_home, tmp_path, monkeypatch, capsys):
    reload(repo, tests="")
    Roles(monkeypatch, write_node_file)
    path = write_graph(tmp_path, graph_of(node("a", ["a"])))
    ah("orchestrate", "--graph", path, "--dry-run")
    digest = graph_hash(capsys.readouterr().out)
    assert ah("orchestrate", "--graph", path, "--approve", digest) == 1
    assert "partial" in capsys.readouterr().out


def test_without_graph_and_with_invalid_graph_exit_2(cli_repo, tmp_path, capsys):
    assert ah("orchestrate") == 2  # with a goal and no graph it plans one: test_planner.py
    assert "--graph" in capsys.readouterr().err
    bad = write_graph(tmp_path, graph_of(node("a", [".github/workflows/x.yml"])))
    assert ah("orchestrate", "--graph", bad, "--dry-run") == 2
    assert "invalid graph" in capsys.readouterr().err
    assert ah("orchestrate", "--graph", str(tmp_path / "missing.json")) == 2
    (tmp_path / "broken.json").write_text("{nope")
    assert ah("orchestrate", "--graph", str(tmp_path / "broken.json")) == 2


def test_resume_of_a_missing_goal_refuses_before_announcing_anything(cli_repo, capsys):
    assert ah("goal", "resume", "gnope") == 2
    captured = capsys.readouterr()
    assert "resuming" not in captured.out and "no goal 'gnope'" in captured.err


def test_resume_announces_only_once_the_lease_is_held(cli_repo, capsys):
    from agent_harness.supervisor import Supervisor

    settings = config.load(cli_repo)
    goal, _fence, _worktree, _branch = make_goal(Supervisor(settings), settings, cli_repo,
                                                 graph_of(node("a", ["a"])))
    assert ah("goal", "resume", goal) == 2  # the creating owner's lease is live
    captured = capsys.readouterr()
    assert "resuming" not in captured.out and "leased" in captured.err


def test_resume_of_a_finished_goal_does_not_announce_resuming(cli_repo, tmp_path, monkeypatch, capsys):
    Roles(monkeypatch, write_node_file)
    path = write_graph(tmp_path, graph_of(node("a", ["a"])))
    ah("orchestrate", "--graph", path, "--dry-run")
    digest = graph_hash(capsys.readouterr().out)
    assert ah("orchestrate", "--graph", path, "--approve", digest) == 0
    goal = re.search(r"goal (g\S+): ready", capsys.readouterr().out).group(1)
    assert ah("goal", "resume", goal) == 2
    assert "resuming" not in capsys.readouterr().out


def test_git_errors_print_a_clean_message_and_exit_2(cli_repo, tmp_path, monkeypatch, capsys):
    from agent_harness import gitops

    roles = Roles(monkeypatch, write_node_file)
    path = write_graph(tmp_path, TWO)
    ah("orchestrate", "--graph", path, "--dry-run")
    digest = graph_hash(capsys.readouterr().out)
    project = cli_repo / ".agent-harness" / "config.toml"
    project.write_text(project.read_text() + '[git]\nbase = "no-such-branch"\n')
    assert ah("orchestrate", "--graph", path, "--approve", digest) == 2
    captured = capsys.readouterr()
    assert "ah orchestrate: git rev-parse" in captured.err and "Traceback" not in captured.err
    assert roles.calls == [] and count_goals(config.load(cli_repo)) == 0
    from agent_harness.supervisor import Supervisor

    monkeypatch.setattr(Supervisor, "resume", lambda self, goal, announce=None, wait=False: (_ for _ in ()).throw(
        gitops.GitError("worktree gone")))
    assert ah("goal", "resume", "g1") == 2
    assert "ah goal: worktree gone" in capsys.readouterr().err


def test_git_error_after_the_goal_exists_exits_1_and_names_the_resume_command(cli_repo, tmp_path, monkeypatch, capsys):
    """R5: the goal is halted, not refused: exit 1 and the next step; exit 2 stays for refusals."""
    from agent_harness import gitops, pipeline
    from agent_harness.core.graph import GraphStore
    from agent_harness.supervisor import Supervisor

    Roles(monkeypatch, write_node_file)
    real = pipeline.execute
    state = {"fail": True}

    def flaky(settings, **kwargs):
        if state["fail"]:
            state["fail"] = False
            raise gitops.GitError("transient: index.lock exists")
        return real(settings, **kwargs)

    monkeypatch.setattr(pipeline, "execute", flaky)
    path = write_graph(tmp_path, TWO)
    ah("orchestrate", "--graph", path, "--dry-run")
    digest = graph_hash(capsys.readouterr().out)
    assert ah("orchestrate", "--graph", path, "--approve", digest) == 1
    err = capsys.readouterr().err
    store = GraphStore(config.load(cli_repo).state_dir / "serve.db")
    with store._db() as db:
        goal, phase = db.execute("SELECT id, phase FROM goals").fetchone()
    assert phase == "halted" and "ah orchestrate: transient: index.lock exists" in err
    assert f"ah goal resume {goal}" in err and "Traceback" not in err
    # the same for a GitError raised while resuming that goal; an unknown goal is still a refusal
    monkeypatch.setattr(Supervisor, "resume", lambda self, goal, announce=None, wait=False: (_ for _ in ()).throw(
        gitops.GitError("worktree gone")))
    assert ah("goal", "resume", goal) == 1
    assert f"ah goal resume {goal}" in capsys.readouterr().err
    assert ah("goal", "resume", "gnope") == 2
    assert "ah goal resume" not in capsys.readouterr().err


def test_dry_run_shows_what_the_approver_signs_and_escapes_control_characters(cli_repo, tmp_path, capsys):
    value = graph_of({**node("a", ["a"]), "task": "add the module\x1b[2J\u202e", "done_when": "tests pass"},
                      node("b", ["b"]))
    value["acceptance"] = ["a/mod.py exists", "no secrets"]
    assert ah("orchestrate", "--graph", write_graph(tmp_path, value), "--dry-run") == 0
    out = capsys.readouterr().out
    assert 'task: "add the module\\u001b[2J\\u202e"' in out and 'done_when: "tests pass"' in out
    assert 'task: "do b"' in out and 'done_when: ""' in out
    assert 'acceptance: "a/mod.py exists"' in out and 'acceptance: "no secrets"' in out
    assert 'goal: "demo"' in out and 'contract: "keep it small"' in out
    assert "\x1b" not in out and "\u202e" not in out


def test_graph_file_with_a_duplicate_key_is_rejected(cli_repo, tmp_path, capsys):
    smuggled = tmp_path / "dup.json"
    smuggled.write_text('{"goal_summary":"demo","nodes":[{"id":"a","kind":"code","task":"add a README line",'
                        '"task":"rewrite the CI config","params":{"write_set":["a"]}}]}')
    assert ah("orchestrate", "--graph", str(smuggled), "--dry-run") == 2
    assert "duplicate JSON key 'task'" in capsys.readouterr().err


def test_goal_verbs(cli_repo):
    goal_parser = next(action for action in cli.build_parser()._subparsers._group_actions[0].choices.values()
                       if action.prog.endswith(" goal"))
    verbs = set(next(a for a in goal_parser._actions if a.dest == "goal_command").choices)
    assert verbs == {"status", "resume", "cancel", "report"}
    for verb in ("extend", "retry", "skip"):
        with pytest.raises(SystemExit):
            ah("goal", verb, "g1")
    assert ah("goal", "status", "gnope") == 2


def test_cli_cancel_released_goal(cli_repo, capsys):
    settings = config.load(cli_repo)
    runner = supervisor.Supervisor(settings)
    goal, fence, _worktree, _branch = make_goal(runner, settings, cli_repo, TWO)
    runner.store.release(fence)
    assert ah("goal", "cancel", goal) == 0
    assert f"goal {goal}: cancelled (cancelled by request)" in capsys.readouterr().out
    assert ah("goal", "cancel", "gnope") == 1
    assert "no goal 'gnope'" in capsys.readouterr().err


def test_cli_cancel_times_out_with_request_kept(cli_repo, monkeypatch, capsys):
    settings = config.load(cli_repo)
    runner = supervisor.Supervisor(settings)
    goal, fence, _worktree, _branch = make_goal(runner, settings, cli_repo, TWO)
    now = [0.0]

    def wait(_seconds):
        now[0] = 31.0

    monkeypatch.setattr(supervisor, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=wait))
    assert ah("goal", "cancel", goal) == 1
    assert "cancel request recorded and will be applied" in capsys.readouterr().out
    row = runner.store.goal(goal)
    assert row["cancel_requested"] is not None and row["lease_owner"] == fence.owner and row["phase"] == "run"
