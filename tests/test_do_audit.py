import hashlib
import json
import stat
import time
from types import SimpleNamespace

import pytest
from test_pipeline import fake_roles

from agent_harness import cli, gitops, pipeline, redact, ship, testbox
from agent_harness.core import hostexec, sandbox


@pytest.mark.parametrize("token", [
    "gh" + "p_" + "x" * 36,
    "github" + "_pat_" + "x" * 82,
    "sk" + "-proj-" + "x" * 48,
    "sk" + "-ant-api03-" + "x" * 48,
    "AK" + "IA" + "X" * 16,
    "AS" + "IA" + "X" * 16,
    "xo" + "xb-" + "100-200-" + "m" * 28,
    "xa" + "pp-" + "1-A100-200-" + "m" * 28,
    "AI" + "za" + "x" * 35,
    ".".join(("ey" + "JhbGciOiJIUzI1NiJ9", "ey" + "JzdWIiOiJ4In0", "fake-signature")),
    "\n".join(("-----BE" + "GIN OPENSSH PRIVATE KEY-----", "test body", "-----END OPENSSH PRIVATE KEY-----")),
    "\n".join(("-----BE" + "GIN PGP PRIVATE KEY BLOCK-----", "test body", "-----END PGP PRIVATE KEY BLOCK-----")),
])
def test_token_shapes(token, monkeypatch):
    monkeypatch.setenv("AH_TEST_SECRET", "tiny")
    normal = "deadbeef" * 5 + " 123e4567-e89b-12d3-a456-426614174000 tiny"
    assert redact.Redactor().text(f"{normal}\n{token}\n{normal}") == f"{normal}\n{redact.MARKER}\n{normal}"


@pytest.mark.parametrize("before", ["\\n", "\\t", "\x1b[32m", "\x1b[1;31m", "=", "'", "/"])
def test_secrets_directly_after_an_escape_or_a_colour(before):
    token = "gh" + "p_" + "x" * 36
    assert redact.Redactor().text(f"a{before}{token}\x1b[0m") == f"a{before}{redact.MARKER}\x1b[0m"
    password = "p@" + "ss"
    text = redact.Redactor().text(f"a{before}https://user:{password}@example.org/x")
    assert text == f"a{before}https://user:{redact.MARKER}@example.org/x"


def test_text_that_only_resembles_a_token():
    text = "task-" + "a" * 40 + " http://localhost:8080/x user@example.org disk-" + "b" * 40
    assert redact.Redactor().text(text) == text


def test_secret_across_the_cut_in_the_middle_of_the_output(tmp_path, monkeypatch):
    secret = "planted " + "value-with-a-space"
    monkeypatch.setenv("AH_TEST_SECRET", secret)
    token = "gh" + "p_" + "x" * 36
    key = "-----BE" + "GIN PRIVATE KEY-----\nbody one\nbody two\n-----END PRIVATE KEY-----"
    for value, split in ((token, 12), (secret, 5), (secret, 12), (key, 32), (f"https://u:{token}@h", 20)):
        output = f"start {value} end".encode()
        cut = len("start ") + split
        log = tmp_path / "tests.log"
        result = sandbox.ExecResult("completed", 1, output, truncated=True, bytes_seen=999, cut=cut)
        pipeline._sandbox_outcome(result, log, 5)
        text = log.read_text()
        assert text.startswith("start ") and " end" in text and "999 bytes seen" in text
        for part in (value[:split], value[split:]):
            assert part.strip() not in text, text


def test_a_private_key_without_a_footer_in_a_cut_output():
    header = "-----BE" + "GIN PRIVATE KEY-----"
    line, last = "QUJD" * 16, "QUJDRA=="
    redactor = redact.Redactor()
    assert redactor.cut(f"x\n{header}\n{line}\n", f"{line}\n{line}\nmore") == (f"x\n{redact.MARKER}", redact.MARKER)
    # The header is in the part that was dropped.
    assert redactor.cut("x\n", f"{line[:9]}\n{line}\n{line}\n{last}\n2 failed")[1] == f"{redact.MARKER}\n2 failed"
    assert redactor.cut("x\n", "word\nFAILED a.py::b\n2 failed")[1] == f"{redact.MARKER}\nFAILED a.py::b\n2 failed"


def test_configured_command_is_shown_redacted(settings, monkeypatch, capsys):
    secret = "planted-" + "command-credential"
    monkeypatch.setenv("AH_TEST_PASSWORD", secret)
    settings.data["tests"]["command"] = f"run-tests --password {secret}"
    prompt = ship.fix_ci_prompt(settings, settings.root, branch="b", checks="c", log="l", bases=[])
    assert secret not in prompt and f"--password {redact.MARKER}" in prompt
    cli.cmd_status(None, settings)
    out = capsys.readouterr().out
    assert secret not in out and redact.MARKER in out


def test_environment_snapshot_and_safe_names(monkeypatch):
    secret = "credential" + "\nwith a newline"
    monkeypatch.setenv("AH_TEST_PASSWORD", secret)
    monkeypatch.setenv("GIT_AUTHOR_NAME", "retained identity")
    monkeypatch.setenv("AH_TEST_SETTING", "retained setting")
    redactor = redact.Redactor()
    monkeypatch.setenv("AH_TEST_PASSWORD", "changed credential")
    assert redactor.text(secret + " retained identity retained setting changed credential") == (
        f"{redact.MARKER} retained identity retained setting changed credential"
    )


def test_url_passwords_and_cut_off_output(monkeypatch):
    secret = "test-only-" + "env-value"
    monkeypatch.setenv("AH_TEST_SECRET", secret)
    redactor = redact.Redactor()
    assert redactor.text("https://user:pa%40ss@example.test:8443/a https://user@example.test") == (
        f"https://user:{redact.MARKER}@example.test:8443/a https://user@example.test"
    )
    prefix = "gh" + "p_" + "x" * 12
    assert redactor.text("cut " + prefix, truncated=True) == f"cut {redact.MARKER}"
    assert redactor.text("cut " + secret[:-4], truncated=True) == f"cut {redact.MARKER}"
    assert redactor.text("https://:password@example.test") == f"https://:{redact.MARKER}@example.test"
    assert redactor.text("cut https://user:pa%40", truncated=True) == f"cut https://user:{redact.MARKER}"
    assert redactor.text("-----BE" + "GIN PRIVATE KEY-----\nopaque body", truncated=True) == redact.MARKER


def test_long_hostile_input(monkeypatch):
    text = "a." * 200_000 + "a:" * 200_000
    text += " https://" + "a" * 400_000 + ":@" + " eyJ" + "z" * 400_000 + "." + "a" * 400_000 + "!"
    monkeypatch.setenv("AH_TEST_SECRET", "a" * 16_000 + "b")
    redactor = redact.Redactor()
    start = time.monotonic()
    assert redactor.text(text, truncated=True) == text
    assert time.monotonic() - start < 5


def test_redacted_failure_id_never_matches_baseline(tmp_path, monkeypatch):
    first, second = ("secret-part-" + name for name in ("original", "introduced"))
    monkeypatch.setenv("AH_FIRST_SECRET", first)
    monkeypatch.setenv("AH_SECOND_SECRET", second)
    redactor = redact.Redactor()
    log = tmp_path / "tests.log"
    log.write_text(redactor.text(f"FAILED t.py::test[{second}] - error\n--- FAIL: Existing\n FAIL tests/foo.js\n"))
    output = log.read_text()
    failures = {f"t.py::test[{redact.MARKER}]", "Existing", "tests/foo.js"}
    baseline_log = redactor.text(f"FAILED t.py::test[{first}]\n--- FAIL: Existing\n FAIL tests/foo.js")
    baseline = pipeline.failing_tests(baseline_log)
    assert pipeline.failing_tests(output) == baseline == failures
    assert pipeline.judge_tests(False, "failed", output, baseline) == (
        False, "failed", {f"t.py::test[{redact.MARKER}]"},
    )


def test_redaction_that_hides_a_failure_line_disables_baseline_comparison(tmp_path, monkeypatch):
    secret = "FAILED " + "t.py::test_secret"
    monkeypatch.setenv("AH_TEST_SECRET", secret)
    log = tmp_path / "tests.log"
    result = sandbox.ExecResult("completed", 1, f"{secret}\nFAILED t.py::test_known\n".encode())
    outcome = pipeline._sandbox_outcome(result, log, 5)
    assert outcome.outcome == "failed" and not outcome.complete
    assert pipeline.failing_tests(log.read_text()) == {"t.py::test_known"}


def records(run):
    return [json.loads(line) for line in (run.dir / "sandbox.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(("status", "exit_code", "reason", "quarantined", "outcome"), [
    ("completed", 0, "", False, "passed"),
    ("completed", 1, "", False, "failed"),
    ("timeout", None, "time limit", False, "failed"),
    ("blocked", None, "policy refused", False, "blocked"),
    ("cancelled", None, "cancelled by test", False, "blocked"),
    ("blocked", None, "cleanup uncertain", True, "blocked"),
])
def test_sandbox_audit(settings, monkeypatch, status, exit_code, reason, quarantined, outcome):
    settings.data["tests"]["command"] = "true"
    run = pipeline.Run.new(settings, "audit")
    request = SimpleNamespace(policy=SimpleNamespace(network="deny"))
    refused = reason == "policy refused"
    captured = b"example output"
    digest = "ab" * 32

    def prepare(*args, execution_id=None, **kwargs):
        request.execution_id = execution_id
        if refused:
            raise testbox.PolicyRefused(reason)
        return SimpleNamespace(request=request, scratch=run.dir / "scratch", verify=lambda: None, unlock=lambda: None)

    monkeypatch.setattr(testbox, "prepare", prepare)
    monkeypatch.setattr(testbox, "_remove_scratch", lambda path: "")
    monkeypatch.setattr(sandbox, "run", lambda *args, **kwargs: sandbox.ExecResult(
        status, exit_code, captured, truncated=quarantined, bytes_seen=len(captured), reason=reason,
        duration=1.25, backend="seatbelt", policy_hash=digest, quarantined=quarantined, admitted=True,
    ))
    phase = "baseline" if exit_code == 0 else "round"
    log = run.dir / "tests.log"
    kwargs = {"sandbox_tests": True, "run": run, "phase": phase}
    before = time.time()
    if quarantined:
        with pytest.raises(gitops.SandboxQuarantineError, match=reason):
            pipeline.run_tests(settings, settings.root, log, **kwargs)
    else:
        assert pipeline.run_tests(settings, settings.root, log, **kwargs).outcome == outcome
    record, = records(run)
    assert before <= record.pop("start") <= time.time()
    identity = record.pop("execution_id")
    assert sandbox.EXECUTION_ID.fullmatch(identity)
    assert identity == request.execution_id
    assert record == {
        "run_id": run.id, "phase": phase, "backend": "" if refused else "seatbelt",
        "policy_hash": "" if refused else digest, "command": "true",
        "command_sha256": hashlib.sha256(b"true").hexdigest(), "worktree": str(settings.root), "network": "deny",
        "duration": 0 if refused else 1.25, "status": status, "exit_code": exit_code,
        "truncated": quarantined, "bytes_seen": 0 if refused else len(captured), "quarantined": quarantined,
        "reason": reason,
    }
    assert stat.S_IMODE((run.dir / "sandbox.jsonl").stat().st_mode) == 0o600


@pytest.mark.parametrize("symlink", [False, True])
def test_audit_write_failure_keeps_the_result(settings, monkeypatch, tmp_path, capsys, symlink):
    settings.data["tests"]["command"] = "true"
    run = pipeline.Run.new(settings, "audit-failure")
    audit = run.dir / "sandbox.jsonl"
    target = tmp_path / "untouched"
    target.write_text("original")
    if symlink:
        audit.symlink_to(target)
    else:
        audit.mkdir()
    monkeypatch.setattr(testbox, "run", lambda *args, **kwargs: sandbox.ExecResult("completed", 0, b"passed"))
    log = run.dir / "tests.log"
    result = pipeline.run_tests(settings, settings.root, log, sandbox_tests=True, run=run)
    assert result.outcome == "passed"
    warning = "could not append sandbox audit record"
    assert warning in log.read_text() and warning in capsys.readouterr().out
    assert target.read_text() == "original"


def test_no_backend_is_audited_before_planning(settings, monkeypatch):
    secret = "unsupported-" + "backend-details"
    monkeypatch.setenv("AH_TEST_SECRET", secret)
    settings.data["tests"]["command"] = "true"
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: f"no sandbox backend: {secret}")
    monkeypatch.setattr(pipeline, "run_role", lambda *args, **kwargs: pytest.fail("unexpected model call"))
    run, status = pipeline.pipeline(settings, "task", sandbox_tests=True)
    record, = records(run)
    assert status == record["status"] == "blocked"
    assert f"no sandbox backend: {redact.MARKER}" in record["reason"]
    assert secret not in record["reason"]
    assert record["worktree"] is None and record["exit_code"] is None
    assert not record["backend"] and not record["policy_hash"]


@pytest.mark.parametrize("sandbox_tests", [True, False])
def test_test_secrets_stay_out_of_artifacts_and_prompts(settings, monkeypatch, sandbox_tests):
    secret = "planted-" + "credential-for-audit"
    command = f"run-tests --password {secret}"
    monkeypatch.setenv("AH_TEST_PASSWORD", secret)
    settings.data["tests"].update(command=command, baseline=True)
    prompts = []
    edits = iter(("first", "second"))
    fake_roles(monkeypatch, executor_writes=lambda tree: (tree / "feature").write_text(next(edits)))
    fake = pipeline.run_role

    def role(settings, name, prompt, **kwargs):
        prompts.append((name, prompt))
        return fake(settings, name, prompt, **kwargs)

    monkeypatch.setattr(pipeline, "run_role", role)
    outputs = iter(((0, "1 passed"), (1, f"FAILED file::test - {secret}\n1 failed {secret}"), (0, "1 passed")))

    def test_output():
        return next(outputs)

    if sandbox_tests:
        def run_test(settings, cwd, actual, *, execution_id, **kwargs):
            assert actual == command
            code, output = test_output()
            return sandbox.ExecResult("completed", code, output.encode(), reason=secret, execution_id=execution_id)

        monkeypatch.setattr(testbox, "run", run_test)
        monkeypatch.setattr(testbox, "preflight", lambda *args, **kwargs: None)
    else:
        def run_test(actual, **kwargs):
            assert actual == command
            code, output = test_output()
            return SimpleNamespace(stdout=output, stderr="", returncode=code)

        monkeypatch.setattr(pipeline, "subprocess", SimpleNamespace(run=run_test))
        monkeypatch.setattr(hostexec, "permission", lambda *args: SimpleNamespace(allowed=True, mode="test"))

    run = pipeline.Run.new(settings, "planted")
    result = pipeline.execute(settings, run=run, task="task", plan="plan", executor="executor",
                              max_rounds=1, sandbox_tests=sandbox_tests)
    assert result.status == "ready" and "1 failed [REDACTED]" in (run.dir / "report.md").read_text()
    assert [name for name, _ in prompts] == ["executor", "reviewer", "executor", "reviewer"]
    assert all(secret not in prompt for _, prompt in prompts)
    assert all(redact.MARKER in prompt for _, prompt in prompts[:3])
    assert all(secret.encode() not in path.read_bytes() for path in run.dir.rglob("*") if path.is_file())
    if sandbox_tests:
        audited = records(run)
        assert [record["phase"] for record in audited] == ["baseline", "round", "round"]
        assert len({record["execution_id"] for record in audited}) == 3
