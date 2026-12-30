"""Pipeline and worktree guards with a fake backend and real local Git repositories."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_pipeline import fake_roles
from test_ship import shipping  # noqa: F401
from test_testbox import put

from agent_harness import cli, engines, gitops, mcp, pipeline, serve, ship, testbox
from agent_harness.core import hostexec, quarantine, sandbox, seatbelt, tools
from agent_harness.core.events import EventStore
from conftest import commit, git, make_run, use_account_home


@pytest.fixture(autouse=True)
def account(tmp_path, monkeypatch):
    home = tmp_path.resolve() / "home"
    home.mkdir()
    use_account_home(monkeypatch, home)
    monkeypatch.setattr(testbox, "_search_path", tuple)
    monkeypatch.setattr(testbox, "_DEVELOPER_DEFAULTS", ())
    monkeypatch.setattr(testbox, "_DEVELOPER_LINK", home / "developer")
    monkeypatch.delenv("UV_PYTHON_INSTALL_DIR", raising=False)
    return home / testbox._RECORDS


@pytest.fixture
def isolated(monkeypatch, tmp_path, settings):
    sentinel = tmp_path / "host"
    settings.data["tests"] = {"command": f"touch {sentinel}", "timeout": 12}
    monkeypatch.setattr(sandbox, "_backend", lambda: SimpleNamespace(unavailable_reason=lambda: ""))
    monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(run=lambda *a, **kw: pytest.fail("host runner")))
    monkeypatch.setattr(hostexec, "request_run_approval", lambda *a, **kw: pytest.fail("host approval"))
    monkeypatch.setattr(hostexec, "permission", lambda *a, **kw: pytest.fail("host policy"))
    yield sentinel
    assert not sentinel.exists()


@pytest.mark.parametrize("surface", ["terminal", "mcp"])
def test_do_uses_sandbox_even_with_opt_in(settings, monkeypatch, isolated, surface, tty):
    monkeypatch.setenv("AGENT_HARNESS_SURFACE", surface)
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    requests = []

    def execute(request, *, verify, **kw):
        requests.append(request)
        record = quarantine.begin(request.record_directory, request.worktree, request.execution_id,
                                  sandbox.policy_hash(request.policy), write_roots=request.policy.write_roots)
        verify()
        quarantine.finish(record)
        return sandbox.ExecResult("completed", 0, b"passed", backend="seatbelt", admitted=True)

    monkeypatch.setattr(sandbox, "run", execute)
    args = cli.build_parser().parse_args(["do", "--run-id", "default", "task"])
    assert cli.cmd_do(args, settings) == 0
    meta = pipeline.load_run(settings, "default")
    assert seen == ["planner", "plan_review", "executor", "reviewer"]
    assert len(requests) == 2
    for request in requests:
        assert request.argv == ("/bin/sh", "-c", settings.section("tests")["command"])
        assert request.worktree == Path(meta["worktree"]).resolve()
        assert request.policy.network == "deny"
        assert not request.policy.write_roots[1].exists()
    assert meta["tests_location"] == "sandbox (seatbelt)" and "host_tests" not in meta
    assert "sandbox (seatbelt)" in (settings.state_dir / "runs/default/report.md").read_text()
    assert EventStore(settings.state_dir / "serve.db").approvals(None) == []


@pytest.mark.parametrize("flag", ["host_tests", "--host-tests"])
def test_mcp_rejects_host_flag(settings, monkeypatch, flag):
    schema = next(tool["inputSchema"] for tool in mcp.TOOLS if tool["name"] == "harness_do")
    assert flag not in schema["properties"] and schema["additionalProperties"] is False
    monkeypatch.setattr(mcp, "_start", lambda *a, **kw: pytest.fail("started job"))
    with pytest.raises(mcp.ToolFailure, match="unsupported"):
        mcp.call_tool("harness_do", {"repo": str(settings.root), "task": "task", flag: True})


def test_mcp_host_flag_even_without_a_command(settings, monkeypatch):
    monkeypatch.setenv("AGENT_HARNESS_SURFACE", "mcp")
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    assert cli.main(["do", "--host-tests", "--run-id", "host", "task"]) == 1
    assert seen == [] and "MCP jobs" in pipeline.load_run(settings, "host")["reason"]


def test_backend_failure_precedes_every_role(settings, isolated, monkeypatch, capsys):
    monkeypatch.setattr(sandbox, "_backend", lambda: None)
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    args = cli.build_parser().parse_args(["do", "--research", "--run-id", "missing", "task"])
    assert cli.cmd_do(args, settings) == 1
    meta = pipeline.load_run(settings, "missing")
    assert meta["status"] == meta["tests_status"] == "blocked" and "worktree" not in meta
    out = capsys.readouterr().out
    assert seen == [] and "no sandbox backend" in meta["reason"] and meta["reason"] in out
    assert "host tests" not in out


def test_no_command_needs_no_backend(settings, monkeypatch):
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: pytest.fail("backend probe"))
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True)
    assert status == "ready" and seen == ["executor", "reviewer"]
    assert pipeline.load_run(settings, run.id)["tests_status"] == "not configured"


def test_explicit_host_path_uses_opt_in(settings, tmp_path, tty, monkeypatch):
    sentinel = tmp_path / "host"
    settings.data["tests"] = {"command": f"touch {sentinel}"}
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: pytest.fail("backend probe"))
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: pytest.fail("sandbox runner"))
    fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    args = cli.build_parser().parse_args(["do", "--host-tests", "--run-id", "host", "task"])
    assert cli.cmd_do(args, settings) == 0
    assert sentinel.is_file() and pipeline.load_run(settings, "host")["host_tests"] == "user_opt_in"


@pytest.mark.parametrize("failure", ["missing", "nested", "private", "self-test"])
def test_backend_explains_its_refusal(monkeypatch, failure):
    monkeypatch.setattr(seatbelt.sys, "platform", "darwin")
    monkeypatch.setattr(seatbelt.os, "access", lambda *args: failure != "missing")
    monkeypatch.setattr(seatbelt, "_sandbox_api", lambda: (lambda *args: int(failure == "nested"), None))
    monkeypatch.setattr(seatbelt, "_SELF_TEST_FAILURE", None)
    monkeypatch.setattr(seatbelt, "_self_test", lambda: "probe failed")

    def private():
        if failure == "private":
            raise AttributeError("missing symbol")

    monkeypatch.setattr(seatbelt, "_audit_signal", private)
    expected = {"missing": "sandbox-exec", "nested": "inside a sandbox", "private": "missing symbol",
                "self-test": "probe failed"}
    assert expected[failure] in sandbox.unavailable_reason()


@pytest.mark.parametrize("reason", ["", "already inside a sandbox"])
def test_doctor_reports_backend(settings, monkeypatch, capsys, reason):
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: reason)
    monkeypatch.setattr(cli, "_used_providers", lambda settings: set())
    monkeypatch.setattr(cli, "binary", lambda *args: "/bin/tool")
    monkeypatch.setattr(cli, "_version", lambda path: "1.0")
    monkeypatch.setattr(cli, "accounts", lambda settings: [])
    monkeypatch.setattr(cli, "gh_ready", lambda root: (True, "ready"))
    cli.main(["doctor"])
    expected = f"unavailable ({reason})" if reason else "available (seatbelt)"
    assert f"test sandbox: {expected}" in capsys.readouterr().out


@pytest.mark.parametrize("baseline", [True, False])
def test_policy_refusal_before_executor(settings, isolated, monkeypatch, baseline, capsys):
    settings.data["tests"].update(baseline=baseline, dependency_dir=str(settings.root / "missing"))
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    args = cli.build_parser().parse_args(["do", "--run-id", "policy", "task"])
    assert cli.cmd_do(args, settings) == 1
    meta = pipeline.load_run(settings, "policy")
    assert Path(meta["worktree"]).is_dir() and meta["tests_status"] == "blocked"
    assert seen == ["planner", "plan_review"] and "dependency_dir" in meta["reason"]
    out = capsys.readouterr().out
    assert "dependency_dir" in out and "host tests" not in out


@pytest.mark.parametrize("options", [{"network": "allow"}, {"timeout": 0}, {"dependency_dir": "relative"},
                                     {"toolchain_roots": ["relative"]}])
def test_settings_that_need_no_worktree_are_refused_before_any_model_call(settings, isolated, monkeypatch, options):
    settings.data["tests"].update(options)
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: pytest.fail("executor"))
    run, status = pipeline.pipeline(settings, "task", sandbox_tests=True)
    meta = pipeline.load_run(settings, run.id)
    assert status == meta["tests_status"] == "blocked" and seen == []
    expected = f"tests.{next(iter(options))}" if "relative" not in str(options) else "'relative' must be absolute"
    assert expected in meta["reason"]


@pytest.mark.parametrize(("status", "code", "reason", "expected", "summary"), [
    ("completed", 0, "", "passed", "ok"),
    ("completed", 3, "", "failed", "exit code 3"),
    ("completed", 126, "", "blocked", "exit code 126"),
    ("completed", 127, "", "blocked", "exit code 127"),
    ("timeout", None, "", "failed", "tests timed out after 12s"),
    ("blocked", None, "policy refused", "blocked", "policy refused"),
    ("blocked", 1, "stopped: low disk", "blocked", "stopped: low disk"),
    ("completed", 1, "stopped: memory", "blocked", "stopped: memory"),
])
def test_result_mapping(settings, isolated, tmp_path, monkeypatch, status, code, reason, expected, summary):
    result = sandbox.ExecResult(status, code, b"ok \xff", truncated=True, bytes_seen=300, reason=reason)
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: result)
    log = tmp_path / "log"
    outcome = pipeline.run_tests(settings, settings.root, log, sandbox_tests=True)
    assert outcome.outcome == expected and summary in outcome[1]
    assert outcome.policy == (expected == "blocked" and bool(reason))
    assert "ok \ufffd" in log.read_text() and "truncated" in log.read_text()
    if status == "timeout":
        assert summary in log.read_text()


@pytest.mark.parametrize("reason", ["policy refused", "stopped: low disk", "stopped: memory"])
def test_blocked_round_never_retries(settings, isolated, monkeypatch, reason):
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    results = iter([sandbox.ExecResult("completed", 0), sandbox.ExecResult("blocked", reason=reason)])
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: next(results))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True)
    meta = pipeline.load_run(settings, run.id)
    assert status == meta["tests_status"] == "blocked" and meta["reason"] == reason
    assert seen == ["executor"]


@pytest.mark.parametrize(("status", "code", "truncated", "expected"), [
    ("completed", 1, False, "ready"), ("completed", 1, True, "changes"), ("timeout", None, False, "changes")])
def test_known_failures_excuse_only_a_complete_run(settings, isolated, monkeypatch, status, code, truncated, expected):
    """What a cut-off run did not get to print may be a new failure."""
    fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    known = b"FAILED tests/test_old.py::test_known - old\n1 failed\n"
    results = iter([sandbox.ExecResult("completed", 1, known, backend="seatbelt"),
                    sandbox.ExecResult(status, code, known, backend="seatbelt", truncated=truncated)])
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: next(results))
    run, ended = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True, max_rounds=0)
    assert ended == expected
    assert pipeline.load_run(settings, run.id)["tests_location"] == "sandbox (seatbelt)"


_KNOWN = b"FAILED tests/test_old.py::test_known - old\n1 failed\n"


@pytest.mark.parametrize("code", [126, 127, 137])
def test_a_command_that_did_not_run_to_its_end_is_never_excused(settings, isolated, monkeypatch, code):
    fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    results = iter([sandbox.ExecResult("completed", 1, _KNOWN), sandbox.ExecResult("completed", code, _KNOWN)])
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: next(results))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True, max_rounds=0)
    assert status == "changes" and pipeline.load_run(settings, run.id)["tests_status"] == "failed"


@pytest.mark.parametrize("base", [
    sandbox.ExecResult("completed", 1, _KNOWN, truncated=True), sandbox.ExecResult("timeout", None, _KNOWN),
    sandbox.ExecResult("completed", 137, _KNOWN)])
def test_an_incomplete_baseline_excuses_nothing_also_on_resume(settings, isolated, monkeypatch, base):
    fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    failed = sandbox.ExecResult("completed", 1, _KNOWN)
    results = iter([base, failed, failed])
    monkeypatch.setattr(testbox, "run", lambda *a, **kw: next(results))
    monkeypatch.setattr(testbox, "preflight", lambda *a, **kw: None)
    run = pipeline.Run.new(settings, "incomplete")
    options = dict(run=run, task="task", plan="plan", executor="executor", max_rounds=0,
                   baseline_ref="HEAD", sandbox_tests=True)
    outcome = pipeline.execute(settings, **options)
    assert outcome.status == "changes"
    assert pipeline.execute(settings, resume_worktree=outcome.worktree, **options).status == "changes"
    assert next(results, None) is None  # the baseline was reused, not sampled again


@pytest.mark.parametrize(("code", "complete"), [(1, True), (125, True), (126, False), (137, False), (-9, False)])
def test_a_host_run_that_was_interrupted_is_not_complete(settings, monkeypatch, tmp_path, code, complete):
    settings.data["tests"] = {"command": "true"}
    monkeypatch.setattr(hostexec, "permission", lambda *args: SimpleNamespace(allowed=True, mode="test"))
    monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(
        run=lambda *a, **kw: SimpleNamespace(stdout=_KNOWN.decode(), stderr="", returncode=code),
        TimeoutExpired=TimeoutError))
    result = pipeline.run_tests(settings, settings.root, tmp_path / "log")
    assert not result[0] and result.complete is complete


def test_an_undecodable_failure_id_is_not_compared(settings, tmp_path):
    result = sandbox.ExecResult("completed", 1, b"FAILED t.py::test[\xff] - x\n")
    assert not pipeline._sandbox_outcome(result, tmp_path / "log", 5).complete


def test_shared_state_directory_does_not_stop_a_commit(settings, account):
    """Nobody runs sandboxed tests in such a project, so there is nothing to exclude."""
    tree, _ = make_run(settings, "shared")
    settings.state_dir.chmod(0o775)
    put(tree / "new")
    git(tree, "add", "new")
    assert gitops.commit_if_staged(tree, "commit", settings=settings)


def test_cleanup_keeps_a_link_into_the_bundle(tmp_path):
    tree, bundle, removed = tmp_path / "tree", (tmp_path / "bundle").resolve(), []
    put(bundle / "node_modules/package")
    git(put(tree / "file").parent, "init", "-q")
    git(tree, "add", "file")
    git(tree, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "base")
    (tree / "node_modules").symlink_to(bundle / "node_modules")
    (tree / "venv").symlink_to(tmp_path)
    testbox._scan_dependencies(tree.resolve(), bundle, log=removed.append)
    assert (tree / "node_modules").is_symlink() and not (tree / "venv").is_symlink() and len(removed) == 1


def test_sampled_baseline_and_reused_policy(settings, isolated, monkeypatch):
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    trees = []
    monkeypatch.setattr(sandbox, "run", lambda request, **kw: trees.append(request.worktree)
                        or sandbox.ExecResult("completed", 0))
    run = pipeline.Run.new(settings, "sample")
    options = dict(run=run, task="task", plan="plan", executor="executor", max_rounds=0,
                   baseline_ref="HEAD", sandbox_tests=True)
    outcome = pipeline.execute(settings, **options)
    assert outcome.status == "ready" and len(trees) == 2
    assert not trees[0].exists() and trees[1] == outcome.worktree.resolve()
    settings.data["tests"]["network"] = "allow"
    resumed = pipeline.execute(settings, resume_worktree=outcome.worktree, **options)
    assert resumed.status == "blocked" and seen == ["executor", "reviewer"]
    audited = [json.loads(line)["phase"] for line in (run.dir / "sandbox.jsonl").read_text().splitlines()]
    assert audited == ["baseline", "round", "round"]  # the reused baseline did not run again
    assert not list((settings.state_dir / "sandbox").glob("run-*"))


def test_a_resumed_run_compares_with_the_configuration_it_started_from(settings, isolated, monkeypatch):
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    monkeypatch.setattr(sandbox, "run", lambda request, **kw: sandbox.ExecResult("completed", 0))
    run = pipeline.Run.new(settings, "config")
    options = dict(run=run, task="task", plan="plan", executor="executor", max_rounds=0, sandbox_tests=True)
    outcome = pipeline.execute(settings, **options)
    assert outcome.status == "ready" and pipeline.load_run(settings, "config")["agent_config"] == {}
    put(outcome.worktree / ".envrc")  # left by a worker after its last check
    seen.clear()
    assert pipeline.execute(settings, resume_worktree=outcome.worktree, **options).status == "blocked"
    assert seen == [] and pipeline.load_run(settings, "config")["agent_config"] == {}


def test_dependency_cleanup(settings, isolated, monkeypatch, tmp_path):
    outside = tmp_path / "outside"
    put(outside / "keep")
    settings.data["worktree"] = {"link": ["node_modules"]}
    (settings.root / "node_modules").symlink_to(outside)
    put(settings.root / "tracked/node_modules/source")
    git(settings.root, "add", "-f", "tracked/node_modules/source")
    git(settings.root, "commit", "-qm", "tracked")

    def worker(tree):
        put(tree / "feature")
        put(tree / "env/pyvenv.cfg")
        put(tree / "data/.tox/py311/pyvenv.cfg")
        put(tree / "nested/Node_Modules/ignored")
        (tree / "nested/Node_Modules/link").symlink_to(outside)
        for name in (".venv", "venv"):
            (tree / name).symlink_to(outside)

    def check(request, **kw):
        tree = request.worktree
        assert (tree / "tracked/node_modules/source").is_file()
        for name in ("node_modules", "env", "data/.tox/py311", "nested/Node_Modules", ".venv", "venv"):
            assert not (tree / name).exists() and not (tree / name).is_symlink()
        return sandbox.ExecResult("completed", 0)

    fake_roles(monkeypatch, executor_writes=worker)
    monkeypatch.setattr(sandbox, "run", check)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True)
    assert status == "ready" and (outside / "keep").read_text() == "fixture\n"
    report = (run.dir / "report.md").read_text()
    assert "data/.tox/py311" in report and "Node_Modules" in report and ".venv" in report


def test_cleanup_preserves_mixed_tracked_and_external_trees(settings, tmp_path):
    tree, branch = make_run(settings, "mixed")
    tracked = put(tree / "node_modules/source")
    git(tree, "add", "-f", "node_modules/source")
    put(tree / "node_modules/extra")
    with pytest.raises(testbox.PolicyRefused, match="mutable dependencies"):
        testbox.preflight(settings, tree, "true", log=print)
    assert tracked.is_file() and (tree / "node_modules/extra").is_file()
    external = tmp_path / "external"
    git(settings.root, "worktree", "move", str(tree), str(external))
    gitops.validate_resume_worktree(settings, external, branch)
    (external / "node_modules/extra").unlink()
    put(external / "env/pyvenv.cfg")
    with pytest.raises(testbox.PolicyRefused, match="mutable dependencies"):
        testbox.preflight(settings, external, "true", log=print)
    assert (external / "env/pyvenv.cfg").is_file()


def reserve(account, tree, state, monkeypatch):
    account.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = quarantine.begin(account, tree.resolve(), "prior", "a" * 64)
    if state == "quarantined":
        quarantine.finish(record, reason="cleanup uncertain")
    elif state == "ownerless":
        monkeypatch.setattr(quarantine, "process_start", lambda pid: None)
    return record


@pytest.mark.parametrize("state", ["quarantined", "ownerless", "running"])
def test_worktree_guards_and_release(settings, account, monkeypatch, state, tty, capsys):
    tree, branch = make_run(settings, "guard")
    commit(tree, "feature")
    put(tree / "new")
    put(tree / "node_modules/extra")
    settings.data["worktree"] = {"link": ["venv"]}
    (tree / "venv").symlink_to(settings.root)
    record = reserve(account, tree, state, monkeypatch)
    monkeypatch.setattr(ship, "gh", lambda *a, **kw: pytest.fail("gh started"))
    monkeypatch.setattr(engines, "run_codex", lambda *a, **kw: pytest.fail("model started"))
    monkeypatch.setenv("HOME", str(settings.root))
    ctx = tools.Context(root=tree)
    service = serve.Service(settings)
    operations = [
        lambda: gitops.create_worktree(settings, "guard"),
        lambda: gitops.stage_safely(settings, tree),
        lambda: gitops.commit_if_staged(tree, "commit", settings),
        lambda: gitops.validate_resume_worktree(settings, tree, branch),
        lambda: gitops.merge_locally(settings, branch),
        lambda: gitops.clean_untracked(settings, tree),
        lambda: gitops.remove_worktree(settings, tree, branch),
        lambda: gitops.remove_worktree(settings, tree, branch, force=True),
        lambda: gitops.git_environment(tree),
        lambda: ship.push(settings, tree, branch),
        lambda: ship.open_pr(settings, tree, branch, "title", "body", tree / "new"),
        lambda: service.workspace("chat", {"worktree": str(tree)}),
        lambda: engines.run_role(settings, "executor", "task", cwd=tree),
    ]

    def snapshot():
        return (git(settings.root, "show-ref"), git(tree, "ls-files", "-s"), git(tree, "status", "--porcelain"),
                (tree / "new").read_bytes(), (tree / "venv").readlink(), (tree / "node_modules/extra").read_bytes())

    before = snapshot()
    for operation in operations:
        with pytest.raises(gitops.SandboxQuarantineError, match="prior"):
            operation()
        assert snapshot() == before
    with pytest.raises(tools.ToolError, match="prior"):
        tools.tool_write(ctx, "new", "changed")
    with pytest.raises(tools.ToolError, match="prior"):
        tools.tool_edit(ctx, "new", "fixture", "changed")
    assert cli.main(["clean", "guard", "--force"]) == 1 and snapshot() == before
    assert cli.main(["merge", "guard"]) == 1 and snapshot() == before
    assert cli.main(["quarantine"]) == 0
    output = capsys.readouterr().out
    assert "prior" in output and str(tree.resolve()) in output
    other, other_branch = make_run(settings, "other")
    commit(other, "other")
    gitops.merge_locally(settings, other_branch)
    assert (settings.root / "other").exists()
    if state == "running":
        with pytest.raises(SystemExit, match="still alive"):
            cli.main(["quarantine", "release", "prior", "--note", "checked"])
        quarantine.finish(record)
    else:
        monkeypatch.setenv("AGENT_HARNESS_SURFACE", "mcp")
        with pytest.raises(SystemExit, match="terminal"):
            cli.main(["quarantine", "release", "prior", "--note", "checked"])
        monkeypatch.delenv("AGENT_HARNESS_SURFACE")
        assert cli.main(["quarantine", "release", "prior", "--note", "checked"]) == 0
    assert tree.exists() and gitops.validate_resume_worktree(settings, tree, branch) == tree.resolve()
    gitops.stage_safely(settings, tree)
    assert gitops.commit_if_staged(tree, "commit", settings)
    gitops.merge_locally(settings, branch)
    gitops.remove_worktree(settings, tree, branch, force=True)
    assert not tree.exists()


def test_missing_records_need_no_process(settings, account, monkeypatch):
    tree, _ = make_run(settings, "empty")
    monkeypatch.setattr(quarantine, "check", lambda *a, **kw: pytest.fail("record scan"))
    monkeypatch.setattr(gitops, "git_process", lambda *a, **kw: pytest.fail("git process"))
    assert not account.exists()
    gitops.check_quarantine(tree)
    gitops.check_branch_worktree(settings.root, "harness/empty")


@pytest.mark.parametrize("worktree", [False, True])
def test_missing_account_blocks_quarantine_check(settings, monkeypatch, worktree):
    def missing():
        raise KeyError

    monkeypatch.setattr(testbox, "_account_home", missing)
    with pytest.raises(gitops.SandboxQuarantineError, match="cannot locate the account"):
        gitops.check_quarantine(settings.root if worktree else None)


@pytest.mark.parametrize("operation", ["remove", "merge", "prune", "stage and commit", "commit", "dependency cleanup"])
def test_admission_cannot_interleave_with_worktree_changes(settings, account, monkeypatch, operation):
    tree, branch = make_run(settings, "exclusive")
    commit(tree, "feature")
    put(tree / "new")
    git(tree, "add", "new")
    state = testbox.sandbox_directory(settings.root.resolve())
    account.mkdir(mode=0o700, parents=True)
    monkeypatch.setattr(quarantine, "_PROJECT_LOCK_SECONDS", 0.1)
    checked = []

    def try_admission():
        with ThreadPoolExecutor(max_workers=1) as pool:
            admission = pool.submit(quarantine.begin, account, tree.resolve(), "overlap", "a" * 64,
                                    project_directory=state)
            with pytest.raises(TimeoutError, match="sandbox admission lock"):
                admission.result(timeout=5)
        checked.append(operation)

    if operation == "stage and commit":
        stage = gitops.stage_safely

        def stage_then_try(*args):
            result = stage(*args)
            try_admission()
            return result

        monkeypatch.setattr(gitops, "stage_safely", stage_then_try)
        pipeline.stage_and_commit(settings, tree, "commit", SimpleNamespace(log=lambda _: None))
    elif operation == "dependency cleanup":
        scan = testbox._scan_dependencies

        def scan_then_try(*args, **kwargs):
            try_admission()
            return scan(*args, **kwargs)

        monkeypatch.setattr(testbox, "_scan_dependencies", scan_then_try)
        testbox.preflight(settings, tree, "true", log=lambda _: None)
    else:
        original_git = gitops.git
        match = {"remove": ("worktree", "remove"), "prune": ("worktree", "prune"),
                 "merge": ("merge",), "commit": ("commit",)}[operation]

        def git_then_try(*args, **kwargs):
            if args[:len(match)] == match:
                try_admission()
            return original_git(*args, **kwargs)

        monkeypatch.setattr(gitops, "git", git_then_try)
        if operation == "remove":
            gitops.remove_worktree(settings, tree, branch, force=True)
        elif operation == "prune":
            gitops.prune_worktrees(settings.root)
        elif operation == "merge":
            gitops.merge_locally(settings, branch)
        else:
            gitops.commit_if_staged(tree, "commit")
    assert checked == [operation]

    record = quarantine.begin(account, settings.root.resolve(), "later", "a" * 64, project_directory=state)
    quarantine.finish(record)


def test_pipeline_test_admission_passes_the_project_lock_and_times_out(settings, account, monkeypatch):
    tree, _ = make_run(settings, "admission")
    monkeypatch.setattr(quarantine, "_PROJECT_LOCK_SECONDS", 0.1)
    monkeypatch.setattr(seatbelt, "available", lambda: True)
    monkeypatch.setattr(sandbox, "_backend", lambda: seatbelt)
    monkeypatch.setattr(seatbelt, "_launch", lambda *a: pytest.fail("started tests during a worktree operation"))
    with gitops.quarantine_operation(settings.root, tree), ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(testbox.run, settings, tree, "true").result(timeout=5)
        with pytest.raises(gitops.SandboxQuarantineError, match="sandbox admission lock acquisition timed out"):
            pool.submit(gitops.prune_worktrees, settings.root).result(timeout=5)
    assert result.status == "blocked" and "sandbox admission lock acquisition timed out" in result.reason
    assert not result.admitted and not list(account.glob("*.json"))


@pytest.mark.parametrize("baseline", [False, True])
def test_worktree_teardown_does_not_follow_a_runtime_link_parent(settings, monkeypatch, tmp_path, baseline):
    settings.data["worktree"] = {"link": ["runtime/input"]}
    source = put(settings.root / "runtime/input")
    outside = tmp_path / "outside"
    outside.mkdir()
    link = outside / "input"
    link.symlink_to(source)

    def replace_parent(tree):
        (tree / "runtime/input").unlink()
        (tree / "runtime").rmdir()
        (tree / "runtime").symlink_to(outside, target_is_directory=True)

    if baseline:
        def fake_tests(_settings, tree, *_args, **_kwargs):
            replace_parent(tree)
            return True, "passed"

        monkeypatch.setattr(pipeline, "run_tests", fake_tests)
        pipeline._sample_baseline_on_base(settings, "HEAD", tmp_path / "baseline.log", None)
    else:
        tree, branch = make_run(settings, "links")
        replace_parent(tree)
        gitops.remove_worktree(settings, tree, branch, force=True)
        assert not tree.exists()
    assert link.readlink() == source


@pytest.mark.parametrize("state", ["quarantined", "ownerless"])
def test_pruning_cannot_erase_a_blocked_registration(settings, account, monkeypatch, state):
    tree, _ = make_run(settings, "missing")
    registered = gitops.expected_git_dir(tree)
    reserve(account, tree, state, monkeypatch)
    tree.rename(tree.with_name("moved"))
    with pytest.raises(gitops.SandboxQuarantineError, match="prior"):
        gitops.prune_worktrees(settings.root)
    assert registered.is_dir()
    quarantine.release(testbox.blocking_records(tree)[0], "checked")
    gitops.prune_worktrees(settings.root)
    assert not registered.exists()


def test_release_requires_terminal(settings, account, monkeypatch):
    tree, _ = make_run(settings, "guard")
    reserve(account, tree, "quarantined", monkeypatch)
    monkeypatch.setattr(hostexec, "tty_available", lambda: False)
    with pytest.raises(SystemExit, match="terminal"):
        cli.main(["quarantine", "release", "prior", "--note", "checked"])
    assert testbox.blocking_records(tree)[0].state == "quarantined"


@pytest.mark.parametrize("state", ["quarantined", "ownerless"])
def test_temporary_baseline_is_preserved(settings, isolated, account, state, monkeypatch, tmp_path):
    settings.data["worktree"] = {"link": ["runtime"]}
    put(settings.root / "runtime")
    trees = []

    def blocked(request, **kw):
        trees.append(request.worktree)
        reserve(account, request.worktree, state, monkeypatch)
        return sandbox.ExecResult("blocked", reason="uncertain", quarantined=True, admitted=True)

    monkeypatch.setattr(sandbox, "run", blocked)
    with pytest.raises(gitops.SandboxQuarantineError):
        pipeline._sample_baseline_on_base(settings, "HEAD", tmp_path / "log", None, sandbox_tests=True)
    tree, = trees
    assert (tree / "runtime").is_symlink() and (tree / ".git").is_file()
    assert str(tree) in git(settings.root, "worktree", "list", "--porcelain")
    quarantine.release(testbox.blocking_records(tree)[0], "checked")
    gitops.remove_worktree(settings, tree, force=True)
    assert not tree.exists()


@pytest.mark.parametrize("state", ["quarantined", "ownerless"])
def test_ship_refusal_then_release(shipping, account, state, monkeypatch):  # noqa: F811
    settings, meta, gh = shipping
    tree = Path(meta["worktree"])
    reserve(account, tree, state, monkeypatch)
    before = git(settings.root, "show-ref")
    with pytest.raises(ship.ShipError, match="prior"):
        ship.ship(settings, meta)
    assert not gh.calls and git(settings.root, "show-ref") == before
    assert pipeline.load_run(settings, "ship")["blocked_by"] == "sandbox_quarantine"
    quarantine.release(testbox.blocking_records(tree)[0], "checked")
    assert ship.ship(settings, meta) and gh.count("pr", "create") == 1


@pytest.mark.parametrize("admitted", [True, False])
def test_quarantine_stops_before_report_git(settings, isolated, account, monkeypatch, admitted):
    seen = fake_roles(monkeypatch, executor_writes=lambda tree: put(tree / "feature"))
    calls = []
    real = gitops.git

    def spy(*args, cwd, **kw):
        calls.append(cwd)
        return real(*args, cwd=cwd, **kw)

    def blocked(request, **kw):
        reserve(account, request.worktree, "quarantined", monkeypatch)
        calls.clear()
        return sandbox.ExecResult("blocked", reason="cleanup uncertain", quarantined=True, admitted=admitted)

    monkeypatch.setattr(gitops, "git", spy)
    monkeypatch.setattr(sandbox, "run", blocked)
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True)
    meta = pipeline.load_run(settings, run.id)
    assert status == "blocked" and meta["blocked_by"] == "sandbox_quarantine"
    assert not calls and not seen and Path(meta["worktree"]).exists()
    assert bool(list((settings.state_dir / "sandbox").glob("run-*"))) == admitted
    if not admitted:
        assert "prior" in meta["reason"]
