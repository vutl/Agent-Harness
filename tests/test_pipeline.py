import json
import os

import pytest

from agent_harness import config, engines, pipeline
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
