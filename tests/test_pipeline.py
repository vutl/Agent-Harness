import json
import os

import pytest

from agent_harness import cli, config, engines, gitops, pipeline
from conftest import git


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
    assert "git diff" in prompts[1] and "..HEAD" in prompts[1] and "bug" in prompts[1]
    assert "Plan it implements" not in prompts[1]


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
