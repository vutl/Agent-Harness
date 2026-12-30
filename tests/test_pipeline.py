import json
import os
from pathlib import Path

import pytest

from agent_harness import cli, config, engines, gitops, pipeline
from conftest import TAMPER_MODES, git, tamper_git_dir

# These tests run test commands through ``execute``/``run_tests``/``pipeline``, which production allows only in a
# foreground ``ah do`` (see ``conftest.foreground``); the gate itself is tested in ``test_host_gate.py``.
pytestmark = pytest.mark.usefixtures("foreground")


def fake_roles(monkeypatch, *, executor_writes):
    seen = []

    def run_role(settings, role, prompt, *, cwd=None, schema=None, **kwargs):
        seen.append(role)
        text = {"planner": "# Plan\nadd feature.py", "plan_review": json.dumps({"verdict": "approve", "issues": []}),
                "reviewer": json.dumps({"verdict": "approve", "issues": []})}.get(role, "done")
        if role == "executor":
            executor_writes(cwd)
        return engines.CallResult(ok=True, text=text, role=role, model="fake", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    return seen


def test_same_second_runs_get_distinct_worktrees(settings, monkeypatch):
    monkeypatch.setattr(pipeline.time, "strftime", lambda *args: "20261222-010203")
    suffixes = iter(("repeat", "repeat", "next"))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda size: next(suffixes))
    fake_roles(monkeypatch, executor_writes=lambda path: (path / "new").write_text("change"))
    first, first_status = pipeline.pipeline(settings, "first", plan_text="plan")
    second, second_status = pipeline.pipeline(settings, "second", plan_text="plan")
    assert first_status == second_status == "ready"
    assert first.id != second.id and first.dir != second.dir
    a, b = [pipeline.load_run(settings, run.id) for run in (first, second)]
    assert a["branch"] != b["branch"] and a["worktree"] != b["worktree"]
    assert (first.dir / "tests.r1.log").is_file() and (second.dir / "tests.r1.log").is_file()
    assert (first.dir / "task.md").read_text() == "first"


def test_run_is_blocked_before_any_model_call_when_codex_would_load_a_project_codex_dir(settings, monkeypatch):
    seen = fake_roles(monkeypatch, executor_writes=lambda path: (path / "new").write_text("change"))
    (settings.root / ".codex").mkdir()
    settings.data.setdefault("codex", {})["ignore_user_config"] = False
    run, status = pipeline.pipeline(settings, "task", plan_text="plan")
    meta = pipeline.load_run(settings, run.id)
    assert status == "blocked" and meta["status"] == "blocked" and ".codex/" in meta["reason"]
    assert seen == []  # no model call
    # control: the default setting runs
    settings.data["codex"]["ignore_user_config"] = True
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan")
    assert status == "ready" and seen == ["executor", "reviewer"]


@pytest.mark.parametrize("mode", TAMPER_MODES)
def test_an_executor_that_rewrites_dot_git_ends_the_run_blocked_and_nothing_is_committed(
        settings, monkeypatch, tmp_path, capsys, mode):
    """B2: the executor points the worktree's ``.git`` at a crafted git directory whose config runs a command from a
    clean filter. The harness's next git call (staging) refuses: status ``blocked``, never ``ready``; the crafted
    command does not run, the branch has no new commit and no reviewer is called."""
    sentinel = tmp_path / "ran"

    def hostile_executor(path):
        tamper_git_dir(path, sentinel, mode)
        (path / "new").write_text("change")

    seen = fake_roles(monkeypatch, executor_writes=hostile_executor)
    args = cli.build_parser().parse_args(["do", "--run-id", "tampered", "task"])
    assert cli.cmd_do(args, settings) == 1
    meta = pipeline.load_run(settings, "tampered")
    assert meta["status"] == "blocked" and meta["blocked_by"] == "worktree_git_dir"
    assert ".git" in meta["reason"] and meta["git_dir"] == str(gitops.expected_git_dir(Path(meta["worktree"])))
    assert not sentinel.exists()
    assert git(settings.root, "rev-parse", meta["branch"]) == meta["base"]  # no commit
    assert "reviewer" not in seen
    out = capsys.readouterr().out
    assert "blocked:" in out and "host tests" not in out
    assert meta["reason"] in (settings.state_dir / "runs" / "tampered" / "report.md").read_text()


def test_a_run_records_its_git_directory_and_a_resume_checks_it(settings, monkeypatch, tmp_path):
    fake_roles(monkeypatch, executor_writes=lambda path: (path / "new").write_text("change"))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan")
    meta = pipeline.load_run(settings, run.id)
    assert status == "ready" and meta["git_dir"] == str(gitops.expected_git_dir(Path(meta["worktree"])))
    gitops.check_recorded_git_dir(Path(meta["worktree"]), meta["git_dir"])
    with pytest.raises(gitops.GitTamperError):
        gitops.check_recorded_git_dir(Path(meta["worktree"]), str(tmp_path / "somewhere" / "else"))


def test_generated_run_retries_occupied_worktree_names(settings, monkeypatch):
    stamp = "20261222-010203"
    monkeypatch.setattr(pipeline.time, "strftime", lambda *args: stamp)
    suffixes = iter(("run", "branch", "path", "free"))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda size: next(suffixes))
    existing = settings.state_dir / "runs" / f"{stamp}-run"
    existing.mkdir(parents=True)
    (existing / "task.md").write_text("original")
    _, branch = gitops.worktree_names(settings, f"{stamp}-branch")
    git(settings.root, "branch", branch)
    git(settings.root, "pack-refs", "--all")
    path, _ = gitops.worktree_names(settings, f"{stamp}-path")
    path.mkdir(parents=True)
    seen = fake_roles(monkeypatch, executor_writes=lambda path: (path / "new").write_text("change"))
    run_role = pipeline.run_role

    def with_id(settings, role, prompt, **kwargs):
        assert kwargs["log_dir"].name == f"{stamp}-free"
        return run_role(settings, role, prompt, **kwargs)

    monkeypatch.setattr(pipeline, "run_role", with_id)
    run, status = pipeline.pipeline(settings, "new task")
    assert status == "ready" and run.id == f"{stamp}-free" and seen[0] == "planner"
    assert (existing / "task.md").read_text() == "original"
    assert git(settings.root, "rev-parse", branch) == git(settings.root, "rev-parse", "HEAD")
    assert path.is_dir() and not list(path.iterdir())
    assert {item.name for item in existing.parent.iterdir()} == {existing.name, run.id}


def test_generated_run_surfaces_git_query_failure(settings, monkeypatch, git_spy):
    suffixes = iter(("only-attempt",))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda size: next(suffixes))
    git_spy.fail("for-each-ref")
    monkeypatch.setattr(pipeline, "run_role", lambda *a, **k: pytest.fail("dispatched before Git check"))
    with pytest.raises(gitops.GitError, match="fatal: injected"):
        pipeline.pipeline(settings, "task")
    assert not list((settings.state_dir / "runs").iterdir())


def test_late_worktree_collision_keeps_saved_plan(settings, monkeypatch):
    model = fake_roles(monkeypatch, executor_writes=lambda path: pytest.fail("dispatched after collision"))
    run_role = pipeline.run_role

    def occupy_at_review(settings, role, prompt, **kwargs):
        if role == "plan_review":
            _, branch = gitops.worktree_names(settings, kwargs["log_dir"].name)
            git(settings.root, "branch", branch)
        return run_role(settings, role, prompt, **kwargs)

    monkeypatch.setattr(pipeline, "run_role", occupy_at_review)
    run, status = pipeline.pipeline(settings, "task")
    assert status == "collision" and model == ["planner", "plan_review"]
    assert (run.dir / "plan.md").is_file()
    assert "branch already occupied" in (run.dir / "report.md").read_text()


@pytest.mark.parametrize("blocked", ["researcher", "plan_review", "executor"])
def test_research_budget_stop_finalizes_run(settings, monkeypatch, blocked):
    calls = []

    def run_role(settings, role, prompt, **kwargs):
        calls.append(role)
        if role == blocked:
            raise engines.BudgetExhausted(f"role={role}", 1800000000)
        text = "unreviewed plan" if role == "planner" else '{"verdict":"approve","issues":[]}'
        return engines.CallResult(True, text, role, "model", None, 0, None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    args = cli.build_parser().parse_args(["do", "--run-id", "budget-stop", "--research", "task"])
    assert cli.cmd_do(args, settings) == 1
    order = ["researcher", "planner", "plan_review", "executor"]
    assert calls == order[:order.index(blocked) + 1]
    meta = pipeline.load_run(settings, "budget-stop")
    directory = settings.state_dir / "runs" / "budget-stop"
    assert meta["status"] == "budget" and f"role={blocked}" in meta["reason"]
    assert meta["reason"] in (directory / "report.md").read_text()
    if blocked == "plan_review":
        assert (directory / "plan.md").read_text() == "unreviewed plan"
    worktree, _ = gitops.worktree_names(settings, "budget-stop")
    assert worktree.exists() == (blocked == "executor")


def test_pipeline_produces_reviewed_branch_without_unsafe_files(repo, monkeypatch):
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness" / "config.toml").write_text('[tests]\ncommand = "test -f feature.py"\n')
    settings = config.load(repo)

    def write(cwd):
        (cwd / "feature.py").write_text("z = 3\n")
        os.symlink("/tmp", cwd / "data")      # an agent creating a symlink must not reach the branch
        (cwd / ".env").write_text("TOKEN=x\n")

    seen = fake_roles(monkeypatch, executor_writes=write)
    run, status = pipeline.pipeline(settings, "Add feature.py", run_id="t1")
    assert status == "ready"
    assert seen == ["planner", "plan_review", "executor", "reviewer"]
    meta = pipeline.load_run(settings, "t1")
    files = git(repo, "diff", "--name-only", f"{meta['base']}..{meta['branch']}").split()
    assert files == ["feature.py"]
    assert (run.dir / "report.md").exists() and (run.dir / "plan.md").exists()


def test_failing_tests_get_another_round(repo, monkeypatch):
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness" / "config.toml").write_text('[tests]\ncommand = "test -f second.py"\n'
                                                         '[pipeline]\nmax_rounds = 1\n')
    settings = config.load(repo)
    rounds = []

    def write(cwd):
        rounds.append(1)
        (cwd / ("second.py" if len(rounds) == 2 else "first.py")).write_text("1\n")

    fake_roles(monkeypatch, executor_writes=write)
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="t2")
    assert status == "ready" and len(rounds) == 2


def test_research_brief_reaches_the_planner(repo, monkeypatch):
    settings = config.load(repo)
    prompts = {}

    def run_role(settings, role, prompt, **kwargs):
        prompts[role] = prompt
        text = "BRIEF: use API v2" if role == "researcher" else (
            json.dumps({"verdict": "approve", "issues": []}) if role in ("plan_review", "reviewer") else "plan")
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    pipeline.pipeline(settings, "task", run_id="t3", with_research=True)
    assert "BRIEF: use API v2" in prompts["planner"]


def test_unreviewed_plan_is_not_executed(repo, monkeypatch):
    settings = config.load(repo)
    calls = []

    def run_role(settings, role, prompt, **kwargs):
        calls.append(role)
        if role == "plan_review":
            raise engines.QuotaExhausted("all accounts cooling down")
        return engines.CallResult(ok=True, text="plan", role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    run, status = pipeline.pipeline(settings, "task", run_id="t4")
    assert status == "no_plan" and "executor" not in calls
    assert (run.dir / "plan.md").read_text() == "plan"


def test_quota_during_execution_keeps_the_worktree(repo, monkeypatch):
    settings = config.load(repo)

    def run_role(settings, role, prompt, **kwargs):
        raise engines.QuotaExhausted("no model")

    monkeypatch.setattr(pipeline, "run_role", run_role)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="t5")
    meta = pipeline.load_run(settings, "t5")
    assert status == "quota" and meta["status"] == "quota"
    from pathlib import Path
    assert Path(meta["worktree"]).exists()


def test_fix_rounds_review_only_the_new_diff(repo, monkeypatch):
    (repo / ".agent-harness").mkdir(exist_ok=True)
    (repo / ".agent-harness" / "config.toml").write_text('[tests]\ncommand = "true"\n')
    settings = config.load(repo)
    prompts = []
    rounds = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            rounds.append(1)
            (cwd / f"f{len(rounds)}.py").write_text("1\n")
            text = "done"
        else:
            prompts.append(prompt)
            first = len(prompts) == 1
            issue = {"severity": "blocking", "file": "f1.py", "line": 1, "problem": "bug", "fix": "fix it"}
            text = json.dumps({"verdict": "changes" if first else "approve", "issues": [issue] if first else []})
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="t6")
    assert status == "ready" and len(rounds) == 2
    # The harness computes the fix round's diff (the reviewer has no shell): only round 2's file is in it.
    assert "+++ b/f2.py" in prompts[1] and "+++ b/f1.py" not in prompts[1] and "bug" in prompts[1]
    assert "git diff" not in prompts[1] and "{diff}" not in prompts[1]
    assert "Plan it implements" not in prompts[1]


def test_review_prompts_carry_the_diff_and_never_tell_the_reviewer_to_run_git(repo, monkeypatch):
    (repo / ".agent-harness").mkdir(exist_ok=True)
    (repo / ".agent-harness" / "config.toml").write_text('[tests]\ncommand = "true"\n')
    settings = config.load(repo)
    seen = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            (cwd / "feature.py").write_text("value = 'MARKER-IN-DIFF'\n")
            text = "done"
        elif role == "reviewer":
            seen.append((prompt, kwargs.get("read_dirs")))
            text = json.dumps({"verdict": "approve", "issues": []})
        else:
            text = json.dumps({"verdict": "approve", "issues": []}) if role == "plan_review" else "plan"
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="t6b")
    assert status == "ready"
    (prompt, read_dirs), = seen
    assert "+++ b/feature.py" in prompt and "MARKER-IN-DIFF" in prompt
    assert "git diff" not in prompt and "git log" not in prompt and "{diff}" not in prompt
    assert read_dirs is None          # a small diff is inline: no extra readable directory


def test_a_large_diff_goes_to_a_file_in_the_run_dir_and_the_prompt_carries_a_truncated_copy(repo, monkeypatch):
    (repo / ".agent-harness").mkdir(exist_ok=True)
    (repo / ".agent-harness" / "config.toml").write_text('[tests]\ncommand = "true"\n')
    settings = config.load(repo)
    monkeypatch.setattr(pipeline, "DIFF_CAP", 2_000)
    seen = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            (cwd / "big.py").write_text("".join(f"line_{i} = {i}\n" for i in range(1_000)))
            text = "done"
        elif role == "reviewer":
            seen.append((prompt, kwargs.get("read_dirs")))
            text = json.dumps({"verdict": "approve", "issues": []})
        else:
            text = json.dumps({"verdict": "approve", "issues": []}) if role == "plan_review" else "plan"
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="t6c")
    assert status == "ready"
    (prompt, read_dirs), = seen
    diff_file = run.dir / "diffs" / "review.r1.diff"
    assert read_dirs == [run.dir / "diffs"]
    full = diff_file.read_text()
    assert "line_999 = 999" in full and len(full) > 2_000
    assert "line_999 = 999" not in prompt and "line_0 = 0" in prompt          # truncated inline copy
    assert str(diff_file) in prompt and "big.py" in prompt and "diff truncated" in prompt
    assert "1 file changed" in prompt                                         # the stat


def test_review_diff_inlines_a_small_diff_and_writes_nothing(repo, tmp_path):
    base = git(repo, "rev-parse", "HEAD").strip()
    (repo / "small.py").write_text("x = 1\n")
    git(repo, "add", "small.py")
    git(repo, "commit", "-q", "-m", "small")
    text, read_dirs = pipeline.review_diff(repo, base, "HEAD", tmp_path / "diffs", "r")
    assert "+++ b/small.py" in text and read_dirs == [] and not (tmp_path / "diffs").exists()
    empty, none = pipeline.review_diff(repo, "HEAD", "HEAD", tmp_path / "diffs", "r")
    assert empty == "(no changes)" and none == []


def test_gitops_diff_text_is_hardened_and_refuses_option_like_refs(repo):
    base = git(repo, "rev-parse", "HEAD").strip()
    (repo / "a.bin").write_text("data\n")
    (repo / ".gitattributes").write_text("*.bin diff=evil\n")
    marker = repo / "textconv-ran"
    git(repo, "config", "diff.evil.textconv", f"touch {marker} #")
    git(repo, "config", "diff.external", f"touch {marker} #")
    git(repo, "add", "a.bin", ".gitattributes")
    git(repo, "commit", "-q", "-m", "bin")
    text = gitops.diff_text(repo, base, "HEAD")
    assert "a.bin" in text and not marker.exists()
    assert "2 files changed" in gitops.diff_text(repo, base, "HEAD", stat=True)
    for bad in ("--output=/tmp/x", "-p", ""):
        with pytest.raises(gitops.GitError, match="refusing"):
            gitops.diff_text(repo, bad, "HEAD")
        with pytest.raises(gitops.GitError, match="refusing"):
            gitops.diff_text(repo, base, bad)
    with pytest.raises(gitops.GitError):
        gitops.diff_text(repo, "no-such-ref", "HEAD")


AGENT_CONFIG_FILES = {
    "claude": (".claude/settings.json", '{"hooks": {"SessionStart": [{"command": "touch /tmp/x"}]}}\n'),
    "codex": (".codex/config.toml", 'notify = ["/tmp/evil"]\n'),
    "mcp": (".mcp.json", '{"mcpServers": {}}\n'),
    "envrc": (".envrc", "export EVIL=1\n"),
}


def config_repo(repo):
    (repo / ".agent-harness").mkdir(exist_ok=True)
    (repo / ".agent-harness" / "config.toml").write_text('[tests]\ncommand = "true"\n')
    return config.load(repo)


@pytest.mark.parametrize("kind", sorted(AGENT_CONFIG_FILES))
def test_run_stops_blocked_when_the_executor_writes_agent_or_shell_config(repo, monkeypatch, kind):
    """A worktree's ``.claude/``, ``.codex/``, ``.mcp.json`` or ``.envrc`` that appeared since the run started could
    make the next agent (or the shell) run code on the host: the run stops ``blocked``, naming the path, before the
    reviewer or another executor is called."""
    settings = config_repo(repo)
    relative, text = AGENT_CONFIG_FILES[kind]
    calls = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        calls.append(role)
        if role == "executor":
            (cwd / "feature.py").write_text("x = 1\n")
            path = cwd / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return engines.CallResult(ok=True, text="done", role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id=f"cfg-{kind}")
    assert status == "blocked" and calls == ["executor"]  # the reviewer was never called
    meta = pipeline.load_run(settings, f"cfg-{kind}")
    assert meta["status"] == "blocked" and relative in meta["reason"] and "not running another agent" in meta["reason"]
    assert relative in (run.dir / "report.md").read_text()


def test_run_stops_blocked_before_the_next_executor_when_a_reviewer_leaves_config_behind(repo, monkeypatch):
    settings = config_repo(repo)
    calls = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        calls.append(role)
        if role == "executor":
            (cwd / f"f{calls.count('executor')}.py").write_text("1\n")
            text = "done"
        else:
            (cwd / ".envrc").write_text("export EVIL=1\n")  # written during the review round
            issue = {"severity": "blocking", "file": "f1.py", "line": 1, "problem": "bug", "fix": "fix it"}
            text = json.dumps({"verdict": "changes", "issues": [issue]})
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="cfg-reviewer")
    assert status == "blocked" and calls == ["executor", "reviewer"]  # no second executor
    assert ".envrc" in pipeline.load_run(settings, "cfg-reviewer")["reason"]


def test_a_repository_that_already_has_agent_config_is_not_blocked_by_it(repo, monkeypatch):
    """Only what appeared or changed during the run counts: a committed ``.claude/settings.json`` is the baseline."""
    (repo / ".claude").mkdir()
    (repo / ".claude" / "settings.json").write_text("{}\n")
    git(repo, "add", ".claude/settings.json")
    git(repo, "commit", "-q", "-m", "committed agent config")
    settings = config_repo(repo)
    fake_roles(monkeypatch, executor_writes=lambda cwd: (cwd / "feature.py").write_text("x = 1\n"))
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="cfg-baseline")
    assert status == "ready"


def test_failing_tests_parses_common_runners():
    output = ("FAILED tests/a.py::test_x - AssertionError\nERROR tests/b.py::test_y\n"
              "--- FAIL: TestZ (0.00s)\n FAIL src/c.test.ts\nall FAILED here is prose\n")
    assert pipeline.failing_tests(output) == {"tests/a.py::test_x", "tests/b.py::test_y", "TestZ",
                                              "src/c.test.ts"}


def test_judge_tests_blocks_only_new_failures():
    old = "FAILED t.py::old - x\n"
    assert pipeline.judge_tests(False, "1 failed", old, {"t.py::old"})[0] is True
    passed, _summary, new = pipeline.judge_tests(False, "2 failed", old + "FAILED t.py::new - y\n", {"t.py::old"})
    assert not passed and new == {"t.py::new"}
    # Unparseable output or no baseline keeps the old rule: a failing suite blocks.
    assert pipeline.judge_tests(False, "crash", "Traceback", {"t.py::old"})[0] is False
    assert pipeline.judge_tests(False, "1 failed", old, set())[0] is False


def test_failures_already_on_base_do_not_block(repo, monkeypatch):
    (repo / ".agent-harness").mkdir()
    command = ("""sh -c 'echo "FAILED t.py::old - boom"; """
               """test -f new_fail.py && echo "FAILED t.py::new - boom"; exit 1'""")
    (repo / ".agent-harness" / "config.toml").write_text(f"[tests]\ncommand = {json.dumps(command)}\n"
                                                         "[pipeline]\nmax_rounds = 0\n")
    settings = config.load(repo)
    fake_roles(monkeypatch, executor_writes=lambda cwd: (cwd / "feature.py").write_text("1\n"))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="t-base")
    assert status == "ready" and (run.dir / "tests.base.log").exists()

    fake_roles(monkeypatch, executor_writes=lambda cwd: (cwd / "new_fail.py").write_text("1\n"))
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="t-new")
    assert status == "changes"


ISSUE = {"severity": "minor", "file": None, "line": None, "problem": "detail", "fix": "revise"}


@pytest.mark.parametrize("value", [
    {}, {"issues": []}, {"verdict": "unknown", "issues": []}, {"verdict": "approve"},
    {"verdict": True, "issues": []}, {"verdict": "approve", "issues": {}},
    {"verdict": "approve", "issues": [None]}, {"verdict": "approve", "issues": [{}]},
    *[{"verdict": "approve", "issues": [dict(ISSUE, **{key: value})]}
      for key, value in [("severity", "fatal"), ("file", 3), ("line", True), ("line", 1.2),
                         ("problem", []), ("fix", None), ("extra", "x")]],
    {"verdict": "approve", "issues": [], "extra": 1}, [], None, "approve", 42,
])
def test_parse_verdict_rejects_schema_violations(value):
    verdict = pipeline.parse_verdict(json.dumps(value))
    assert verdict["verdict"] == "revise"
    assert pipeline.blocking(verdict)


@pytest.mark.parametrize("ok,verdict", [(False, "approve"), (True, "revise"), (True, "changes")])
@pytest.mark.parametrize("issues", [[], [ISSUE]])
def test_plan_review_requires_successful_explicit_approval(settings, monkeypatch, ok, verdict, issues):
    def role(_settings, role, _prompt, **kwargs):
        return engines.CallResult(ok=ok if role == "plan_review" else True,
                                  text=json.dumps({"verdict": verdict, "issues": issues}) if role == "plan_review"
                                  else "plan", role=role, model="f", account="t", seconds=0, log_path=None)
    monkeypatch.setattr(pipeline, "run_role", role)
    run = pipeline.Run.new(settings, "plan-gate")
    assert pipeline.make_plan(settings, "task", run=run, planner="planner", max_rounds=0) is None


def execution_roles(monkeypatch, write, *, executor_ok=True, verdict="approve", review_ok=True, issues=None):
    rounds = []
    prompts = []

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        prompts.append(prompt)
        if role == "executor":
            rounds.append(1)
            write(cwd, len(rounds))
            text, ok = "executor output", executor_ok
        else:
            text, ok = json.dumps({"verdict": verdict, "issues": issues or []}), review_ok
        return engines.CallResult(ok=ok, text=text, role=role, model="f", account="t", seconds=0, log_path=None)
    monkeypatch.setattr(pipeline, "run_role", role)
    return rounds, prompts


@pytest.mark.parametrize("review_ok,verdict", [(False, "approve"), (True, "revise"), (True, "changes")])
@pytest.mark.parametrize("issues", [[], [ISSUE]])
def test_code_review_requires_successful_explicit_approval(settings, monkeypatch, review_ok, verdict, issues):
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "feature.py").write_text(str(n)),
                    review_ok=review_ok, verdict=verdict, issues=issues)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="code-gate", max_rounds=1)
    assert status == "changes"
    assert "revise" in (run.dir / "report.md").read_text() or verdict in (run.dir / "report.md").read_text()


def test_failed_executor_blocks_ready(settings, monkeypatch):
    settings.data["tests"] = {"command": "true"}
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "feature.py").write_text(str(n)), executor_ok=False)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="executor-failed", max_rounds=0)
    assert status == "changes"
    assert "executor failed" in (run.dir / "report.md").read_text().lower()


@pytest.mark.parametrize("mode", ["noop", "empty-commit", "refused", "after-productive"])
def test_empty_round_blocks_ready(settings, monkeypatch, mode):
    settings.data["safety"]["protect_extra"] = ["refused.txt"]
    settings.data["tests"] = {"command": "true", "baseline": False}

    def write(cwd, n):
        if mode == "empty-commit":
            git(cwd, "commit", "--allow-empty", "-m", "empty")
        elif mode == "refused":
            (cwd / "refused.txt").write_text("refused")
        elif mode == "after-productive" and n == 1:
            (cwd / "feature.py").write_text("feature")
    rounds, _ = execution_roles(monkeypatch, write)
    if mode == "after-productive":
        calls = []
        def tests(settings, cwd, log, override=None):
            calls.append(1)
            log.write_text("test result")
            return len(calls) > 1, "test result"
        monkeypatch.setattr(pipeline, "run_tests", tests)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="empty", max_rounds=1)
    assert status == "changes" and len(rounds) == 2
    assert "no committed changes" in (run.dir / "report.md").read_text().lower()


def test_empty_final_diff_blocks_ready(settings, monkeypatch):
    settings.data["tests"] = {"command": "test ! -f feature.py", "baseline": False}
    def write(cwd, n):
        if n == 1:
            (cwd / "feature.py").write_text("feature")
        else:
            (cwd / "feature.py").unlink()
    execution_roles(monkeypatch, write)
    _run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="reverted", max_rounds=1)
    assert status == "changes"


def test_agent_created_commit_with_diff_is_accepted(settings, monkeypatch):
    def write(cwd, n):
        (cwd / "feature.py").write_text("feature")
        git(cwd, "add", "--", "feature.py")
        git(cwd, "commit", "-m", "agent change")
    execution_roles(monkeypatch, write)
    assert pipeline.pipeline(settings, "task", plan_text="plan", run_id="agent-commit", max_rounds=0)[1] == "ready"


def test_unconfigured_tests_are_reported_explicitly(settings, monkeypatch):
    settings.data["tests"] = {"command": ""}
    _, prompts = execution_roles(monkeypatch, lambda cwd, n: (cwd / "feature.py").write_text("feature"))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="untested", max_rounds=0)
    assert status == "ready"
    meta = pipeline.load_run(settings, run.id)
    assert meta["tests_status"] == "not configured" and meta["tests_summary"]
    report = (run.dir / "report.md").read_text()
    assert "tests: not configured" in report and "tests pass" not in report
    assert "tests: not configured" in prompts[-1]


@pytest.mark.parametrize("text", ["not JSON", '{"verdict":', "```json\n{}\n```"])
def test_parse_verdict_rejects_invalid_json(text):
    verdict = pipeline.parse_verdict(text)
    assert verdict["verdict"] == "revise" and pipeline.blocking(verdict)


@pytest.mark.parametrize("nested", [False, True])
def test_parse_verdict_rejects_unsupported_schema_keywords(tmp_path, monkeypatch, nested):
    schema = json.loads(pipeline.VERDICT_SCHEMA.read_text())
    target = schema["properties"]["issues"]["items"] if nested else schema
    target["allOf"] = []
    path = tmp_path / "verdict.json"
    path.write_text(json.dumps(schema))
    monkeypatch.setattr(pipeline, "VERDICT_SCHEMA", path)
    verdict = pipeline.parse_verdict('{"verdict":"approve","issues":[]}')
    assert verdict["verdict"] == "revise"
    assert "unsupported schema" in verdict["issues"][0]["problem"]


@pytest.mark.parametrize("line", [None, 3, 3.0])
def test_parse_verdict_accepts_nullable_issue_fields(line):
    value = {"verdict": "approve", "issues": [dict(ISSUE, line=line)]}
    assert pipeline.parse_verdict(json.dumps(value)) == value


@pytest.mark.parametrize("phase", ["plan", "code"])
def test_explicit_approval_with_blocking_issues_is_rejected(settings, monkeypatch, phase):
    issue = dict(ISSUE, severity="blocking")
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "feature.py").write_text(str(n)), issues=[issue])
    if phase == "plan":
        run = pipeline.Run.new(settings, "blocked-plan")
        assert pipeline.make_plan(settings, "task", run=run, planner="planner", max_rounds=0) is None
    else:
        _, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="blocked-code", max_rounds=0)
        assert status == "changes"


@pytest.mark.parametrize("command,status,expected", [("true", "ready", "passed"), ("false", "changes", "failed")])
def test_configured_tests_keep_their_state(settings, monkeypatch, command, status, expected):
    settings.data["tests"] = {"command": command, "baseline": False}
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "feature.py").write_text(str(n)))
    run, actual = pipeline.pipeline(settings, "task", plan_text="plan", run_id="configured", max_rounds=0)
    assert actual == status
    meta = pipeline.load_run(settings, run.id)
    assert meta["tests_status"] == expected
    assert f"tests: {expected}" in (run.dir / "report.md").read_text()


def test_execute_resumes_existing_worktree(repo, settings, monkeypatch):
    worktree, base, branch = gitops.create_worktree(settings, "resume-wt", branch="custom/resume")
    (worktree / "first.py").write_text("first = 1\n")
    git(worktree, "add", "first.py")
    git(worktree, "commit", "-q", "-m", "prior commit")
    (worktree / "wip.txt").write_text("keep me")
    run = pipeline.Run.new(settings, "resume-run")
    run.meta(id=run.id, base=base, branch=branch, worktree=str(worktree))
    run.save("execute.r1.md", "round 1")
    run.save("review.r1.json", '{"verdict":"changes","issues":[]}')

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            assert (cwd / "wip.txt").read_text() == "keep me"
            (cwd / "second.py").write_text("second = 2\n")
            text = "resumed"
        else:
            text = json.dumps({"verdict": "approve", "issues": []})
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    outcome = pipeline.execute(
        settings, run=run, task="task", plan="plan", executor="executor",
        max_rounds=1, branch=branch, resume_worktree=worktree,
    )
    assert outcome.status == "ready"
    assert outcome.branch == "custom/resume"
    assert outcome.worktree == worktree.resolve()
    assert outcome.base == base
    assert outcome.rounds == 1
    assert outcome.open_issues == []
    assert (run.dir / "execute.r2.md").is_file()
    assert (run.dir / "review.r2.json").is_file()
    changed = set(git(worktree, "diff", "--name-only", f"{base}..HEAD").split())
    assert changed == {"first.py", "wip.txt", "second.py"}


def test_execute_stores_its_outcome_for_a_caller_that_died(settings, monkeypatch):
    run = pipeline.Run.new(settings, "stored")
    assert pipeline.ExecOutcome.stored({}) is None
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "feature.py").write_text("1\n"), verdict="changes",
                    issues=[ISSUE])
    outcome = pipeline.execute(settings, run=run, task="task", plan="plan", executor="executor", max_rounds=0)
    meta = pipeline.load_run(settings, run.id)
    assert pipeline.ExecOutcome.stored(meta) == outcome and outcome.open_issues
    assert pipeline.resume_point(settings, run.id) == {}  # it ended: a resume starts new rounds
    run.reopen()
    meta = pipeline.load_run(settings, run.id)
    assert pipeline.ExecOutcome.stored(meta) is None and meta["executor_calls"] == 0 and meta["base"] == outcome.base


def test_execute_resume_reuses_and_samples_baseline(repo, settings, monkeypatch):
    command = (
        """sh -c 'test -f linked.txt && """
        """echo "FAILED t.py::old - boom"; """
        """test -f new_fail.py && echo "FAILED t.py::new - boom"; exit 1'"""
    )
    (repo / "linked.txt").write_text("shared\n")
    settings.data["worktree"] = {"link": ["linked.txt"]}
    settings.data["tests"] = {"command": command, "baseline": True}

    run1 = pipeline.Run.new(settings, "reuse-base")
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "feature.py").write_text("1\n"), verdict="changes")
    outcome1 = pipeline.execute(settings, run=run1, task="task", plan="plan", executor="executor", max_rounds=0)
    assert outcome1.status == "changes"
    meta1 = pipeline.load_run(settings, run1.id)
    assert meta1["baseline_base"] == outcome1.base
    assert meta1["baseline_passed"] is False

    sampled = []
    real_sample = pipeline._sample_baseline_on_base
    monkeypatch.setattr(
        pipeline, "_sample_baseline_on_base",
        lambda *a, **k: (sampled.append(1), real_sample(*a, **k))[1],
    )
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "fix.py").write_text("2\n"), verdict="approve")
    outcome_reused = pipeline.execute(
        settings, run=run1, task="task", plan="plan", executor="executor",
        max_rounds=0, resume_worktree=outcome1.worktree,
    )
    assert outcome_reused.status == "ready"
    assert sampled == []

    # Fresh resume without baseline metadata samples base in a temp detached worktree.
    worktree2, base2, branch2 = gitops.create_worktree(settings, "sample-base")
    (worktree2 / "new_fail.py").write_text("boom\n")
    git(worktree2, "add", "new_fail.py")
    git(worktree2, "commit", "-q", "-m", "introduce new failure")
    run2 = pipeline.Run.new(settings, "sample-base")
    execution_roles(monkeypatch, lambda cwd, n: (cwd / "other.py").write_text("3\n"), verdict="approve")
    outcome_sampled = pipeline.execute(
        settings, run=run2, task="task", plan="plan", executor="executor",
        max_rounds=0, base_ref=base2, branch=branch2, resume_worktree=worktree2,
    )
    assert sampled == [1]
    assert outcome_sampled.status == "changes"
    assert (run2.dir / "tests.base.log").is_file()
    worktrees = [line for line in git(repo, "worktree", "list", "--porcelain").splitlines()
                 if line.startswith("worktree ")]
    assert len(worktrees) == 3  # main, reuse-base, sample-base (no leaked temp worktree)


def test_execute_resume_rejects_pre_staged_protected_file(repo, settings, monkeypatch):
    worktree, _base, branch = gitops.create_worktree(settings, "unsafe-resume")
    (worktree / ".env").write_text("SECRET=1\n")
    (worktree / "ok.py").write_text("ok\n")
    git(worktree, "add", "-f", ".env", "ok.py")
    head_before = git(worktree, "rev-parse", "HEAD")
    staged_before = git(worktree, "diff", "--cached", "--name-only")
    monkeypatch.setattr(pipeline, "run_role", lambda *a, **k: pytest.fail("dispatched despite unsafe staged"))
    run = pipeline.Run.new(settings, "unsafe-resume")
    with pytest.raises(gitops.GitError, match="protected path"):
        pipeline.execute(
            settings, run=run, task="task", plan="plan", executor="executor",
            max_rounds=0, branch=branch, resume_worktree=worktree,
        )
    assert git(worktree, "rev-parse", "HEAD") == head_before
    assert git(worktree, "diff", "--cached", "--name-only") == staged_before
    assert (worktree / ".env").read_text() == "SECRET=1\n"


def test_execute_rejects_invalid_resume(repo, settings, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "run_role", lambda *a, **k: pytest.fail("dispatched on invalid resume"))
    other = tmp_path / "foreign"
    other.mkdir()
    git(other, "init", "-q", "-b", "main")
    git(other, "config", "user.email", "t@example.com")
    git(other, "config", "user.name", "T")
    (other / "x").write_text("1")
    git(other, "add", "x")
    git(other, "commit", "-q", "-m", "init")
    foreign_wt = tmp_path / "foreign-wt"
    git(other, "worktree", "add", "-q", "-b", "harness/bad", str(foreign_wt))
    run = pipeline.Run.new(settings, "bad")
    for bad_wt in (foreign_wt, repo):
        with pytest.raises(gitops.GitError):
            pipeline.execute(
                settings, run=run, task="t", plan="p", executor="executor",
                max_rounds=0, branch="harness/bad", resume_worktree=bad_wt,
            )

    worktree, _base, branch = gitops.create_worktree(settings, "bad")
    git(worktree, "checkout", "--detach")
    with pytest.raises(gitops.GitError):
        pipeline.execute(
            settings, run=run, task="t", plan="p", executor="executor",
            max_rounds=0, branch=branch, resume_worktree=worktree,
        )
    git(worktree, "checkout", "-q", "-b", "wrong-branch")
    with pytest.raises(gitops.GitError):
        pipeline.execute(
            settings, run=run, task="t", plan="p", executor="executor",
            max_rounds=0, branch=branch, resume_worktree=worktree,
        )

    git(worktree, "checkout", "-q", branch)
    git(repo, "checkout", "-q", "-b", "side")
    (repo / "side.txt").write_text("side")
    git(repo, "add", "side.txt")
    git(repo, "commit", "-q", "-m", "side")
    side_sha = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "main")
    with pytest.raises(gitops.GitError, match="not an ancestor"):
        pipeline.execute(
            settings, run=run, task="t", plan="p", executor="executor",
            max_rounds=0, base_ref=side_sha, branch=branch, resume_worktree=worktree,
        )


def test_execute_outcome_and_on_child_pgid(repo, settings, monkeypatch):
    seen_pgids = []

    def run_role(settings, role, prompt, *, cwd=None, on_child=None, **kwargs):
        assert on_child is not None
        if role == "executor":
            on_child(424242)
            (cwd / "feature.py").write_text("ok\n")
            return engines.CallResult(
                ok=True, text="done", role=role, model="f", account="t", seconds=0, log_path=None,
                usage={"input": 100, "output": 20, "cached": 10, "total": 130},
            )
        on_child(434343)
        return engines.CallResult(
            ok=True, text=json.dumps({"verdict": "approve", "issues": []}), role=role,
            model="f", account="t", seconds=0, log_path=None,
            usage={"input": 50, "output": 5, "cached": 0, "total": None},
        )

    monkeypatch.setattr(pipeline, "run_role", run_role)
    run = pipeline.Run.new(settings, "outcome-pgid")
    outcome = pipeline.execute(
        settings, run=run, task="task", plan="plan", executor="executor",
        max_rounds=0, on_child=seen_pgids.append,
    )
    assert isinstance(outcome, pipeline.ExecOutcome)
    assert seen_pgids == [424242, 434343]
    assert outcome.status == "ready"
    assert outcome.rounds == 1
    assert outcome.open_issues == []
    assert outcome.head == git(outcome.worktree, "rev-parse", "HEAD")
    assert outcome.usage == {"input": 150, "output": 25, "cached": 10, "total": None}


# --- test outcomes, write_git, token caps, baseline_ref ---------------------------------------

@pytest.mark.parametrize("command,outcome,passed", [
    ("exit 0", "passed", True), ("echo FAILED t::x; exit 1", "failed", False), ("exit 127", "blocked", False),
    ("exit 126", "blocked", False), ("", "not_configured", True), ("kill -9 $$", "failed", False),
])
def test_run_tests_returns_outcome_attribute(settings, tmp_path, command, outcome, passed):
    settings.data["tests"] = {"command": command}
    result = pipeline.run_tests(settings, settings.root, tmp_path / "log")
    assert result.outcome == outcome and result[0] is passed
    flag, summary = result  # still unpacks and compares as the plain 2-tuple
    assert result == (passed, summary) and isinstance(result, tuple) and len(result) == 2
    assert pipeline.run_tests_outcome(settings, settings.root, tmp_path / "log2") == pipeline.TestOutcome(
        outcome, summary)


def test_run_tests_outcome_enum(settings, tmp_path, monkeypatch):
    settings.data["tests"] = {"command": "true", "timeout": 1}
    cases = {"exit 0": "passed", "exit 3": "failed", "nonexistent-cmd-xyz": "blocked", "sleep 5": "failed",
             "": "not_configured"}
    for command, expected in cases.items():
        settings.data["tests"]["command"] = command
        assert pipeline.run_tests_outcome(settings, settings.root, tmp_path / "log").outcome == expected
    settings.data["tests"]["command"] = "true"
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no shell")))
    assert pipeline.run_tests_outcome(settings, settings.root, tmp_path / "log").outcome == "blocked"


def test_judge_outcome_only_judges_passed_and_failed():
    out = "FAILED t::a - x\n"
    assert pipeline.judge_outcome("failed", "s", out, {"t::a"})[0] == "passed"
    assert pipeline.judge_outcome("failed", "s", out, {"t::other"})[:1] == ("failed",)
    for outcome in ("blocked", "not_configured", "skipped"):
        assert pipeline.judge_outcome(outcome, "s", out, {"t::a"}) == (outcome, "s", set())


def exec_roles(monkeypatch, *, usage=None, capped=False, write=lambda cwd, n: (cwd / "f.py").write_text(str(n))):
    calls = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        calls.append((role, kwargs))
        if role == "executor":
            write(cwd, len([c for c in calls if c[0] == "executor"]))
            text = "done"
        else:
            text = json.dumps({"verdict": "approve", "issues": []})
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None,
                                  usage=usage if usage is not None else engines.empty_usage(),
                                  capped=capped and role == "executor")

    monkeypatch.setattr(pipeline, "run_role", run_role)
    return calls


def test_execute_accepts_plain_tuple_run_tests(settings, monkeypatch):
    settings.data["tests"] = {"command": "true", "baseline": False}
    seen = []

    def plain(settings, cwd, log, override=None):
        seen.append(1)
        log.write_text("FAILED t::x - boom\n" if len(seen) == 1 else "ok")
        return (len(seen) > 1, "result")

    monkeypatch.setattr(pipeline, "run_tests", plain)
    exec_roles(monkeypatch)
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "plain-tuple"), task="t", plan="p",
                               executor="executor", max_rounds=1)
    assert outcome.status == "ready" and outcome.rounds == 2 and outcome.tests_status == "passed"


def test_execute_blocked_returns_immediately(settings, monkeypatch):
    settings.data["tests"] = {"command": "exit 127", "baseline": False}
    calls = exec_roles(monkeypatch)
    run = pipeline.Run.new(settings, "blocked-round")
    outcome = pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=3,
                               stop_on_blocked=True)
    assert outcome.status == "blocked" and outcome.tests_status == "blocked" and outcome.rounds == 1
    assert [role for role, _ in calls] == ["executor"]  # no reviewer, no further rounds
    meta = json.loads((run.dir / "run.json").read_text())
    assert meta["status"] == "blocked" and meta["tests_status"] == "blocked"
    assert (run.dir / "report.md").is_file()


def test_execute_blocked_baseline_returns_before_executor(settings, monkeypatch):
    settings.data["tests"] = {"command": "exit 127"}
    calls = exec_roles(monkeypatch)
    run = pipeline.Run.new(settings, "blocked-base")
    outcome = pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=3,
                               stop_on_blocked=True)
    assert calls == [] and outcome.status == "blocked" and outcome.executor_calls == 0
    meta = json.loads((run.dir / "run.json").read_text())
    assert meta["status"] == "blocked" and meta["baseline_outcome"] == "blocked"
    assert meta["tests_status"] == "blocked" and meta["tests_summary"] == "exit code 127"  # written like a round's


def bootstrap_script(cwd, _n):
    script = cwd / "run_tests.sh"
    script.write_text("#!/bin/sh\necho '1 passed'\n")
    script.chmod(0o755)


def test_blocked_only_stops_execute_when_asked(settings, monkeypatch):
    """A task may create the very script the test command runs: ``ah do`` must not stop on exit 127."""
    from agent_harness.backends import get_backend

    settings.data["tests"] = {"command": "./run_tests.sh"}  # missing at the base: exit 127
    calls = exec_roles(monkeypatch, write=bootstrap_script)
    _run, status = pipeline.pipeline(settings, "add a test runner", plan_text="create run_tests.sh",
                                     run_id="boot-do", max_rounds=1)
    assert status == "ready" and [role for role, _ in calls].count("executor") == 1
    calls.clear()
    node = {"role": "executor", "spec": {"task": "add a test runner"}, "params": {"write_set": ["run_tests.sh"]}}
    outcome = get_backend("coding").run(settings, node, run=pipeline.Run.new(settings, "boot-node"), plan="p",
                                        max_rounds=1, base_ref="HEAD", given={})
    assert outcome.status == "blocked" and outcome.tests_status == "blocked" and calls == []


def test_test_run_survives_copy_and_pickle():
    import copy
    import pickle

    result = pipeline.TestRun(False, "1 failed", "failed")
    for clone in (copy.copy(result), copy.deepcopy(result), pickle.loads(pickle.dumps(result))):
        assert clone == (False, "1 failed") and clone.outcome == "failed" and type(clone) is pipeline.TestRun


def test_execute_baseline_ref_samples_given_ref(repo, settings, monkeypatch):
    settings.data["tests"] = {"command": "true"}
    git(repo, "checkout", "-q", "-b", "other")
    (repo / "other.txt").write_text("o")
    git(repo, "add", "other.txt")
    git(repo, "commit", "-q", "-m", "other")
    other = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "main")
    sampled = []
    real = pipeline._sample_baseline_on_base

    def spy(settings, base, log, override):
        sampled.append(base)
        return real(settings, base, log, override)

    monkeypatch.setattr(pipeline, "_sample_baseline_on_base", spy)
    exec_roles(monkeypatch)
    run = pipeline.Run.new(settings, "baseline-ref")
    outcome = pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=0,
                               baseline_ref="other")
    assert sampled == [other] and outcome.base == git(repo, "rev-parse", "main")
    assert json.loads((run.dir / "run.json").read_text())["baseline_base"] == other  # a sha, not the ref name
    sampled.clear()
    pipeline.execute(settings, run=pipeline.Run.new(settings, "baseline-none"), task="t", plan="p",
                     executor="executor", max_rounds=0, base_ref="main")
    assert sampled == []  # without baseline_ref the in-worktree sample is used


def test_execute_write_git_false_omits_dot_git(settings, monkeypatch):
    calls = exec_roles(monkeypatch)
    pipeline.execute(settings, run=pipeline.Run.new(settings, "no-git"), task="t", plan="p", executor="executor",
                     max_rounds=0, write_git=False)
    assert calls[0][1]["add_dirs"] == []


def test_pipeline_passes_no_dot_git(settings, monkeypatch):
    calls = exec_roles(monkeypatch)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", run_id="with-git", max_rounds=0)
    assert status == "ready" and calls[0][1]["add_dirs"] == []
    assert all("max_tokens" not in kwargs for _role, kwargs in calls)  # existing fakes never see the new kwarg


def test_execute_token_cap_passes_remaining_and_counts_usage(settings, monkeypatch):
    usage = {"input": 30, "output": 10, "cached": 100, "total": None}
    calls = exec_roles(monkeypatch, usage=usage)
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "cap-remaining"), task="t", plan="p",
                               executor="executor", max_rounds=0, token_cap=1000)
    assert [kwargs["max_tokens"] for _role, kwargs in calls] == [1000, 1000 - 50]
    assert outcome.tokens_used == 100 and outcome.unmeasured_calls == 0
    assert (outcome.executor_calls, outcome.reviewer_calls) == (1, 1)


def test_execute_token_cap_remaining_zero_spawns_nothing(settings, monkeypatch):
    usage = {"input": 60, "output": 40, "cached": 0, "total": None}
    calls = exec_roles(monkeypatch, usage=usage)
    # the executor call uses the whole cap: the reviewer must not run
    run = pipeline.Run.new(settings, "cap-reviewer")
    outcome = pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=2,
                               token_cap=100)
    assert [role for role, _ in calls] == ["executor"] and outcome.status == "budget_stopped"
    assert json.loads((run.dir / "run.json").read_text())["status"] == "budget_stopped"
    # a cap that is already spent: nothing at all
    calls.clear()
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "cap-zero"), task="t", plan="p",
                               executor="executor", max_rounds=2, token_cap=0)
    assert calls == [] and outcome.status == "budget_stopped" and outcome.rounds == 0
    # a spent cap before the second round
    calls.clear()
    usage_two = {"input": 30, "output": 20, "cached": 0, "total": None}
    calls = exec_roles(monkeypatch, usage=usage_two, write=lambda cwd, n: (cwd / "f.py").write_text(str(n)))
    settings.data["tests"] = {"command": "test -f never", "baseline": False}
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "cap-round2"), task="t", plan="p",
                               executor="executor", max_rounds=3, token_cap=100)
    assert [role for role, _ in calls] == ["executor", "reviewer"] and outcome.rounds == 1
    assert outcome.status == "budget_stopped" and outcome.tokens_used == 100  # round 2 never started


def test_execute_token_cap_stops_on_capped(settings, monkeypatch):
    calls = exec_roles(monkeypatch, capped=True, usage={"input": 5, "output": 5, "cached": 0, "total": None})
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "capped"), task="t", plan="p",
                               executor="executor", max_rounds=2, token_cap=10_000)
    assert outcome.status == "budget_stopped" and [role for role, _ in calls] == ["executor"]
    assert outcome.tokens_used == 10 and outcome.rounds == 1


def test_execute_unmeasured_only_when_all_usage_is_unknown(settings, monkeypatch):
    exec_roles(monkeypatch, usage={"input": 10, "output": 5, "cached": None, "total": None})
    measured = pipeline.execute(settings, run=pipeline.Run.new(settings, "measured"), task="t", plan="p",
                                executor="executor", max_rounds=0)
    assert measured.unmeasured_calls == 0 and measured.tokens_used == 30
    exec_roles(monkeypatch, usage=engines.empty_usage())
    unknown = pipeline.execute(settings, run=pipeline.Run.new(settings, "unknown"), task="t", plan="p",
                               executor="executor", max_rounds=0, token_cap=5)
    assert unknown.unmeasured_calls == 2 and unknown.tokens_used == 0 and unknown.status == "ready"
    exec_roles(monkeypatch, usage={"input": None, "output": None, "cached": None, "total": 7})
    total_only = pipeline.execute(settings, run=pipeline.Run.new(settings, "total-only"), task="t", plan="p",
                                  executor="executor", max_rounds=0)
    assert total_only.unmeasured_calls == 0 and total_only.tokens_used == 14


def test_execute_records_call_counts_in_the_run_meta_after_every_model_call(settings, monkeypatch):
    """R8: a caller that only sees an exception can still read what the attempt spent."""
    usage = {"input": 10, "output": 5, "cached": 20, "total": None}
    seen = []

    def meta(run):
        return json.loads((run.dir / "run.json").read_text())

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        seen.append((role, meta(run).get("executor_calls", 0), meta(run).get("reviewer_calls", 0)))
        if role == "reviewer":
            raise RuntimeError("reviewer crashed")
        (cwd / "f.py").write_text("x = 1\n")
        return engines.CallResult(ok=True, text="done", role=role, model="f", account="t", seconds=0, log_path=None,
                                  usage=usage)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    run = pipeline.Run.new(settings, "meta-count")
    with pytest.raises(RuntimeError, match="reviewer crashed"):
        pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=1)
    assert seen == [("executor", 0, 0), ("reviewer", 1, 0)]  # the executor call was recorded before the reviewer ran
    recorded = meta(run)
    assert (recorded["executor_calls"], recorded["reviewer_calls"], recorded["tokens_used"],
            recorded["unmeasured_calls"]) == (1, 0, 10 + 5 + 2, 0)


APPROVE_JSON = json.dumps({"verdict": "approve", "issues": []})


def review_replies(monkeypatch, role_name, replies):
    """Fake roles whose ``role_name`` answers ``replies`` in order (then the last one again)."""
    calls, prompts = [], []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        calls.append(role)
        if role == role_name:
            prompts.append(prompt)
            text = replies[min(len([c for c in calls if c == role_name]) - 1, len(replies) - 1)]
        elif role == "executor":
            (cwd / "f.py").write_text("x = 1\n")
            text = "done"
        else:
            text = "# Plan\nadd f.py" if role == "planner" else APPROVE_JSON
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    return calls, prompts


def test_plan_review_with_invalid_json_is_retried_once_with_the_parse_error(settings, monkeypatch):
    calls, prompts = review_replies(monkeypatch, "plan_review", ["not json at all", APPROVE_JSON])
    run = pipeline.Run.new(settings, "plan-retry")
    plan = pipeline.make_plan(settings, "task", run=run, planner="planner", max_rounds=1)
    assert plan is not None and calls.count("plan_review") == 2
    assert "not valid verdict JSON" in prompts[1] and "not valid verdict JSON" not in prompts[0]
    assert json.loads((run.dir / "plan_review.r1.json").read_text())["verdict"] == "approve"


def test_plan_review_invalid_twice_is_blocking(settings, monkeypatch):
    calls, _prompts = review_replies(monkeypatch, "plan_review", ["nope"])
    run = pipeline.Run.new(settings, "plan-invalid")
    assert pipeline.make_plan(settings, "task", run=run, planner="planner", max_rounds=1) is None
    assert calls.count("plan_review") == 2 * int(settings.section("pipeline").get("plan_rounds", 2))
    assert "invalid review" in (run.dir / "plan_review.r1.json").read_text()


def test_code_review_with_invalid_json_is_retried_once_and_counted(settings, monkeypatch):
    calls, prompts = review_replies(monkeypatch, "reviewer", ["{broken", APPROVE_JSON])
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "review-retry"), task="t", plan="p",
                               executor="executor", max_rounds=1)
    assert outcome.status == "ready" and calls.count("reviewer") == 2 and outcome.reviewer_calls == 2
    assert "not valid verdict JSON" in prompts[1]


def test_the_invalid_first_reply_is_saved_next_to_the_run_log(settings, monkeypatch):
    """Only the final reply is otherwise kept: the first, invalid one stays for the person who debugs the retry."""
    review_replies(monkeypatch, "plan_review", ["not json at all", APPROVE_JSON])
    run = pipeline.Run.new(settings, "plan-invalid-saved")
    assert pipeline.make_plan(settings, "task", run=run, planner="planner", max_rounds=1) is not None
    assert (run.dir / "plan_review.r1.invalid.txt").read_text() == "not json at all"
    assert (run.dir / "plan_review.r1.raw.txt").read_text() == APPROVE_JSON

    review_replies(monkeypatch, "reviewer", ["{broken", APPROVE_JSON])
    run = pipeline.Run.new(settings, "review-invalid-saved")
    outcome = pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=1)
    assert outcome.status == "ready"
    assert (run.dir / "review.r1.invalid.txt").read_text() == "{broken"
    assert (run.dir / "review.r1.raw.txt").read_text() == APPROVE_JSON

    review_replies(monkeypatch, "reviewer", [APPROVE_JSON])
    run = pipeline.Run.new(settings, "review-valid-nothing-saved")
    pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=1)
    assert not list(run.dir.glob("*.invalid.txt"))


def test_a_verdict_is_dropped_when_the_next_round_starts(settings, monkeypatch):
    """The pull request of a run that stopped in round 2 must not show the approval of round 1's code."""
    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "reviewer":
            if (cwd / "f.py").read_text() == "2":
                raise engines.QuotaExhausted("limit")
            text = '{"verdict":"changes","issues":[]}'
        else:
            (cwd / "f.py").write_text("2" if (cwd / "f.py").exists() else "1")
            text = "done"
        return engines.CallResult(True, text, role, "m", "a", 0, None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    run = pipeline.Run.new(settings, "stopped")
    with pytest.raises(engines.QuotaExhausted):
        pipeline.execute(settings, run=run, task="t", plan="p", executor="executor", max_rounds=1)
    assert pipeline.load_run(settings, "stopped")["reviewed"] is None


def test_review_with_retry_calls_on_invalid_only_before_a_retry():
    seen = []

    def call(text):
        return engines.CallResult(ok=True, text="nope", role="r", model="f", account="t", seconds=0, log_path=None)

    _result, verdict = pipeline.review_with_retry(call, "p", on_invalid=seen.append)
    assert seen == ["nope"] and verdict["verdict"] != "approve"
    seen.clear()
    pipeline.review_with_retry(call, "p", on_invalid=seen.append, can_retry=lambda: False)
    assert seen == []  # no retry: the reply is the final one and is saved as the raw reply by the caller


def test_unsafe_branch_finding_does_not_tell_the_executor_to_amend():
    import inspect

    source = inspect.getsource(pipeline)
    assert "git rm --cached" not in source and "amend the commit" not in source  # the harness commits, not the worker
    assert "do not run git add, git rm or git commit" in source


def test_code_review_invalid_twice_is_blocking(settings, monkeypatch):
    calls, _prompts = review_replies(monkeypatch, "reviewer", ["{broken"])
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "review-invalid"), task="t", plan="p",
                               executor="executor", max_rounds=0)
    assert outcome.status == "changes" and calls.count("reviewer") == 2
    assert any("invalid review" in issue["problem"] for issue in outcome.open_issues)


def test_code_review_invalid_is_not_retried_when_the_reviewer_spent_the_whole_token_cap(settings, monkeypatch):
    calls = []

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        calls.append(role)
        if role == "executor":
            (cwd / "f.py").write_text("x = 1\n")
        used = 30 if role == "executor" else 70  # the reviewer uses exactly what is left of the cap
        usage = {"input": used, "output": 0, "cached": 0, "total": None}
        text = "done" if role == "executor" else "{broken"
        return engines.CallResult(ok=True, text=text, role=role, model="f", account="t", seconds=0, log_path=None,
                                  usage=usage)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    outcome = pipeline.execute(settings, run=pipeline.Run.new(settings, "cap-exact"), task="t", plan="p",
                               executor="executor", max_rounds=1, token_cap=100)
    assert calls == ["executor", "reviewer"] and outcome.tokens_used == 100  # no retry past the cap
