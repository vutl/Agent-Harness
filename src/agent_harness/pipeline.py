"""research? → plan → plan review → execute in a worktree → test → review → fix.

The change is left committed on branch ``<prefix><run>`` in
``.agent-harness/state/wt/<run>``; ``ah ship <run>`` pushes it and opens a PR.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from . import failed_tests, gitops, integrity, redact, testbox, verifiers
from .config import PACKAGE_DIR, Settings
from .config import tests_timeout as tests_timeout
from .core import hostexec, sandbox
from .core.graph import LeaseLost
from .engines import (
    BudgetExhausted,
    QuotaExhausted,
    WorkerBlocked,
    codex_roles_refusal,
    combine_usage,
    empty_usage,
    quota_tokens,
    run_role,
)

PROMPTS = PACKAGE_DIR / "prompts"
VERDICT_SCHEMA = PACKAGE_DIR / "schemas" / "verdict.json"
CHANGED_TESTS_SCHEMA = PACKAGE_DIR / "schemas" / "changed_tests.json"  # the verdict, plus an answer for each id


def prompt(name: str, settings: Settings, **values: Any) -> str:
    base = {"project": settings.project_name, "rules": settings.rules_text()}
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8").format(**{**base, **values})


def _check_schema(schema: dict[str, Any]) -> None:
    supported = {"type", "enum", "required", "properties", "additionalProperties", "items"}
    if unknown := schema.keys() - supported:
        raise ValueError(f"unsupported schema keywords: {sorted(unknown)}")
    for child in schema.get("properties", {}).values():
        _check_schema(child)
    if "items" in schema:
        _check_schema(schema["items"])
    if isinstance(schema.get("additionalProperties"), dict):
        _check_schema(schema["additionalProperties"])


def _validate(value: Any, schema: dict[str, Any], path: str = "review") -> None:
    types = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "null": value is None,
             "boolean": isinstance(value, bool),
             "integer": not isinstance(value, bool) and (isinstance(value, int) or
                        isinstance(value, float) and value.is_integer()),
             "number": isinstance(value, (int, float)) and not isinstance(value, bool)}
    expected = schema.get("type", [])
    expected = [expected] if isinstance(expected, str) else expected
    if any(kind not in types for kind in expected):
        raise ValueError(f"{path}: unsupported schema type {expected}")
    if expected and not any(types[kind] for kind in expected):
        raise ValueError(f"{path}: expected {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: expected one of {schema['enum']}")
    if isinstance(value, dict):
        if missing := set(schema.get("required", [])) - value.keys():
            raise ValueError(f"{path}: missing {sorted(missing)}")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                _validate(item, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise ValueError(f"{path}: unexpected property {key}")
            elif isinstance(schema.get("additionalProperties"), dict):
                _validate(item, schema["additionalProperties"], f"{path}.{key}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{index}]")


def finding(problem: str, fix: str) -> dict[str, Any]:
    return {"severity": "blocking", "file": None, "line": None, "problem": problem, "fix": fix}


def verdict_error(text: str, *, ok: bool = True, schema_file: Path | None = None
                  ) -> tuple[dict[str, Any] | None, str]:
    """``(verdict, "")`` for a valid verdict reply, else ``(None, why it is invalid)``."""
    try:
        if not ok:
            raise ValueError("reviewer call failed")
        verdict = json.loads(text)
        schema = json.loads((schema_file or VERDICT_SCHEMA).read_text(encoding="utf-8"))
        _check_schema(schema)
        _validate(verdict, schema)
        return verdict, ""
    except ValueError as error:
        return None, str(error)


def parse_verdict(text: str, *, ok: bool = True, schema_file: Path | None = None) -> dict[str, Any]:
    verdict, error = verdict_error(text, ok=ok, schema_file=schema_file)
    if verdict is not None:
        return verdict
    return {"verdict": "revise", "issues": [finding(
        f"invalid review: {error}",
        "rerun the reviewer successfully with valid verdict JSON; " + redact.clip(text, 500))]}


def review_with_retry(call: Callable[[str], Any], review_prompt: str, *,
                      on_call: Callable[[Any], None] | None = None,
                      can_retry: Callable[[], bool] = lambda: True,
                      on_invalid: Callable[[str], None] | None = None,
                      schema_file: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """Run a review call. A reply that is not valid verdict JSON is asked for once more, with the parse error
    appended; only a second invalid reply counts as a blocking finding. A failed or capped call is not retried.
    ``on_invalid`` receives the text of the invalid first reply before the retry (callers save it next to the
    run log: only the final reply is otherwise kept)."""
    result = call(review_prompt)
    if on_call is not None:
        on_call(result)
    verdict, error = verdict_error(result.text, ok=result.ok, schema_file=schema_file)
    if verdict is None and result.ok and not getattr(result, "capped", False) and can_retry():
        if on_invalid is not None:
            on_invalid(result.text)
        result = call(review_prompt + "\n\nYour previous reply was not valid verdict JSON "
                      f"({error}). Reply again with only the JSON verdict object that matches the schema.")
        if on_call is not None:
            on_call(result)
    return result, parse_verdict(result.text, ok=result.ok, schema_file=schema_file)


def blocking(verdict: dict[str, Any]) -> list[dict[str, Any]]:
    return [issue for issue in verdict.get("issues") or [] if issue.get("severity") == "blocking"]


def approved(verdict: dict[str, Any]) -> bool:
    return verdict.get("verdict") == "approve" and not blocking(verdict)


def review_findings(verdict: dict[str, Any]) -> list[dict[str, Any]]:
    issues = blocking(verdict)
    if not approved(verdict) and not issues:
        issues = [finding(f"reviewer requested {verdict['verdict']}",
                          "address the review feedback and obtain explicit approval")]
        issues += verdict["issues"]
    return issues


def test_state(settings: Settings, passed: bool, override: str | None = None) -> str:
    return ("passed" if passed else "failed") if tests_command(settings, override) else "not configured"


def tests_state_of(settings: Settings, result: Any, override: str | None = None) -> str:
    """``blocked | passed | failed | not configured`` for a ``run_tests`` result. Tests that a policy blocked or
    whose command could not run are ``blocked``, never ``passed`` or ``failed``."""
    if not tests_command(settings, override):
        return "not configured"
    return outcome_of(result)


def format_tests(status: str = "unknown", summary: str = "") -> str:
    return f"tests: {status}" + (f" — {summary}" if summary and status != "not configured" else "")


def feedback_text(issues: list[dict[str, Any]]) -> str:
    return "Fix these review findings:\n" + "\n".join(
        f"- [{issue.get('file') or '-'}:{issue.get('line') or '-'}] {issue.get('problem')} → {issue.get('fix')}"
        for issue in issues)


DIFF_CAP = 200_000  # characters of diff put in a reviewer's prompt; a larger diff goes to a file too


def review_diff(cwd: Path, base: str, head: str, directory: Path, name: str) -> tuple[str, list[Path]]:
    """``(diff text for the prompt, directories the reviewer must be able to read)``.

    The harness runs git, never the reviewer (a Claude worker has no shell). A diff up to ``DIFF_CAP`` characters
    is inlined. A larger one is written whole to ``directory/<name>.diff`` (inside the run's log directory) and the
    prompt carries the stat, the first ``DIFF_CAP`` characters and that path: a Claude reviewer (plan mode) gets
    ``directory`` through ``--add-dir`` (the second item), a Codex reviewer reads the path in its read-only sandbox."""
    full = gitops.diff_text(cwd, base, head)
    if len(full) <= DIFF_CAP:
        return full or "(no changes)", []
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.diff"
    path.write_text(full, encoding="utf-8")
    stat = gitops.diff_text(cwd, base, head, stat=True)
    text = (f"(The diff is {len(full):,} characters, too long to inline. The whole of it is in the file {path}: "
            f"read it for the rest. Below: the stat, then the first {DIFF_CAP:,} characters.)\n\n{stat}\n"
            f"{full[:DIFF_CAP]}\n… [diff truncated here; the rest is in {path}]")
    return text, [directory]


def tests_command(settings: Settings, override: str | None = None) -> str:
    template = override or str(settings.section("tests").get("command") or "")
    return template.format(root=shlex.quote(str(settings.root))) if template else ""


def failing_tests(output: str) -> set[str]:
    return failed_tests.parse(output).names


def judge_tests(passed: bool, summary: str, output: str, baseline: set[str]) -> tuple[bool, str, set[str]]:
    """Pass when every failure was already failing on the base; returns the new failures."""
    if passed or not baseline:
        return passed, summary, set()
    found = failed_tests.parse(output)
    new = (found.names - baseline) | {name for name in found.names if redact.MARKER in name}
    if not new:
        if found.names and found.complete:
            return True, f"{summary} (all {len(found.names)} failures already fail on the base branch)", set()
        summary += " (the output does not name every failure, so the ones known from the base are not excused)"
    return False, summary, new


@dataclass
class TestOutcome:
    """Result of one test run: ``outcome`` is passed|failed|blocked|not_configured|skipped."""

    __test__ = False  # not a pytest class

    outcome: str
    summary: str
    policy: bool = field(default=False, compare=False)  # a refusal, distinct from a command exit
    complete: bool = field(default=True, compare=False)  # the log shows the whole run, so its failures can be compared


class TestRun(tuple):
    """``(passed, summary)`` that also carries the outcome enum. Unpacks and compares as a 2-tuple."""

    __test__ = False

    outcome: str
    policy: bool = False
    complete: bool = True

    def __new__(cls, passed: bool, summary: str, outcome: str, policy: bool = False,
                complete: bool = True) -> TestRun:
        run = super().__new__(cls, (passed, summary))
        run.outcome = outcome
        run.policy = policy
        run.complete = complete
        return run

    def __getnewargs__(self) -> tuple[bool, str, str, bool, bool]:  # copy, deepcopy and pickle use __new__
        return self[0], self[1], self.outcome, self.policy, self.complete


@dataclass
class _TestCancellation:
    signum: int | None = None
    caller: sandbox.Cancellation | None = None

    def is_set(self) -> bool:
        return self.signum is not None or (self.caller is not None and self.caller.is_set())


class _SandboxInterrupted(KeyboardInterrupt):
    pass


class _PipelineTerminated(SystemExit):
    pass


def _stop_pipeline(signum: int, _frame: Any) -> None:
    signal.signal(signum, signal.SIG_IGN)
    raise _PipelineTerminated(128 + signum)


def stop_goal(signum: int, frame: Any) -> None:
    _stop_pipeline(signum, frame)


@contextmanager
def pipeline_sigterm(handler: Callable[[int, Any], None] = _stop_pipeline) -> Iterator[None]:
    if (threading.current_thread() is not threading.main_thread()
            or signal.getsignal(signal.SIGTERM) is handler):
        yield
        return

    previous = signal.signal(signal.SIGTERM, handler)
    previous = previous if previous is not None else signal.SIG_DFL
    try:
        try:
            yield
        finally:
            signal.signal(signal.SIGTERM, previous)
    except _PipelineTerminated:
        if previous == signal.SIG_DFL:
            signal.raise_signal(signal.SIGTERM)  # Keep the runner's signal exit status.
        raise


@contextmanager
def _sandbox_signals(caller: sandbox.Cancellation | None = None) -> Iterator[_TestCancellation]:
    cancel = _TestCancellation(caller=caller)
    if threading.current_thread() is not threading.main_thread():
        yield cancel
        return

    term: tuple[int, Any] | None = None

    def request(signum: int, frame: Any) -> None:
        nonlocal term
        if cancel.signum is None and signum == signal.SIGTERM:
            term = signum, frame
        if cancel.signum is None or signum == signal.SIGINT:
            cancel.signum = signum

    def restore(signum: int, previous: Any) -> None:
        if signum == signal.SIGTERM and cancel.signum is not None and previous is _stop_pipeline:
            previous = signal.SIG_IGN  # The pipeline still has to record the cancellation.
        signal.signal(signum, previous if previous is not None else signal.SIG_DFL)

    previous_term = signal.getsignal(signal.SIGTERM)
    failed = False
    try:
        with ExitStack() as handlers:
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous = signal.signal(signum, request)
                handlers.callback(restore, signum, previous)
            yield cancel
    except BaseException:
        failed = True
        raise
    finally:
        if term is not None and callable(previous_term) and previous_term is not _stop_pipeline:
            with suppress(BaseException) if failed else nullcontext():
                previous_term(*term)
            if failed:
                signal.signal(signal.SIGTERM, previous_term)


def _test_diagnostic(redactor: redact.Redactor, text: object) -> str:
    return hostexec.reason_text(redactor.text(str(text)))


def shown_command(command: object) -> str:
    """The test command as a prompt, a terminal or an agent may see it."""
    return _test_diagnostic(redact.Redactor(), command)


def _command_hash(command: str) -> str:
    return hashlib.sha256(command.encode("utf-8", errors="surrogatepass")).hexdigest()


def _ran_to_its_end(code: int | None) -> bool:
    """Codes from 126, and negative ones, say that the command did not run or that a signal ended it."""
    return code is not None and 0 <= code < 126


def _redact_test_output(redactor: redact.Redactor, output: str) -> tuple[str, bool]:
    safe = redactor.text(output)
    # Replacing a secret can hide a whole failure line, including the runner's prefix.
    complete = (len(output) <= redact.LIMIT
                and (safe == output or failed_tests.parse(output) == failed_tests.parse(safe)))
    if complete and "\ufffd" in safe:  # two names can look the same once their invalid bytes are replaced
        complete = not any("\ufffd" in failure for failure in failing_tests(safe))
    return safe, complete


def _sandbox_outcome(result: sandbox.ExecResult, log: Path, timeout: float, *,
                     redactor: redact.Redactor | None = None, reason: str | None = None,
                     audit_failed: bool = False) -> TestOutcome:
    if redactor is None:
        redactor = redact.Redactor()
    if reason is None:
        reason = _test_diagnostic(redactor, result.reason)
    head, tail = result.output[:result.cut], b"" if result.cut is None else result.output[result.cut:]
    text = head.decode("utf-8", errors="replace")
    if result.truncated:
        output, rest = redactor.cut(text, tail.decode("utf-8", errors="replace"))
        output += f"\n[output truncated, {result.bytes_seen} bytes seen]\n{rest}"
        complete = False
    else:
        output, complete = _redact_test_output(redactor, text)
    stopped = result.reason.startswith("stopped:")
    if result.quarantined or result.status in ("blocked", "cancelled") or stopped:
        cancelled = result.status == "cancelled" and not result.quarantined and not stopped
        summary = "cancelled" if cancelled else reason or result.status
        outcome = TestOutcome("blocked", summary, policy=True)
    elif result.status == "timeout":
        summary = f"tests timed out after {timeout}s"
        outcome = TestOutcome("failed", summary)
    elif result.exit_code is None:
        summary = "sandbox did not report an exit code"
        outcome = TestOutcome("blocked", summary, policy=True)
    else:
        code = result.exit_code
        summary = hostexec.reason_text(_test_summary(output, code))
        if code and summary != f"exit code {code}":
            summary = f"exit code {code}: {summary}"
        outcome = TestOutcome("blocked" if code in (126, 127) else "passed" if code == 0 else "failed", summary)
    if result.status != "completed" or outcome.policy:
        output += f"\n{outcome.summary}\n"
        if result.status == "cancelled" and reason and reason != outcome.summary:
            output += f"{reason}\n"
    elif reason:
        output += f"\n{reason}\n"
    if audit_failed:
        output += "\ncould not append sandbox audit record\n"
    log.write_text(output, encoding="utf-8")
    outcome.complete = result.status == "completed" and _ran_to_its_end(result.exit_code) and complete
    return outcome


def _run_test_command(settings: Settings, cwd: Path, log: Path, override: str | None = None, *,
                      sandbox_tests: bool = False, run: Run | None = None, phase: str = "round",
                      cancel: sandbox.Cancellation | None = None) -> TestOutcome:
    command = tests_command(settings, override)
    if not command:
        log.write_text("no test command configured\n", encoding="utf-8")
        return TestOutcome("not_configured", "no test command configured ([tests] command)")
    redactor = run.redactor if run else redact.Redactor()
    if sandbox_tests:
        start = time.time()
        started = time.monotonic()
        execution_id = secrets.token_hex(16)
        with _sandbox_signals(cancel) as cancellation:
            try:
                result = testbox.run(settings, cwd, command, execution_id=execution_id, cancel=cancellation,
                                     log=run.test_log if run else None)
            except (Exception, KeyboardInterrupt) as exc:
                status = "cancelled" if cancellation.is_set() or isinstance(exc, KeyboardInterrupt) else "blocked"
                result = sandbox.ExecResult(status, reason=_test_diagnostic(redactor, exc),
                                            execution_id=execution_id, duration=time.monotonic() - started,
                                            quarantined=isinstance(exc, gitops.SandboxQuarantineError))
                if run:
                    run.audit_sandbox(phase, command, cwd, start, result)
                with suppress(OSError):
                    _sandbox_outcome(result, log, tests_timeout(settings), redactor=redactor)
                raise
            if cancellation.is_set() and not result.quarantined:
                result = replace(result, status="cancelled")
            reason = _test_diagnostic(redactor, result.reason)
            audit_result = replace(result, reason=reason, execution_id=result.execution_id or execution_id)
            audit_failed = run is not None and not run.audit_sandbox(phase, command, cwd, start, audit_result)
            ran = result.status in ("completed", "timeout") or result.exit_code is not None
            if run and result.backend and (ran or (cancellation.signum == signal.SIGTERM and result.admitted)):
                location = f"sandbox ({result.backend})"
                run.meta(tests_location=location)
                run.log(f"tests ran in {location}")
            outcome = _sandbox_outcome(result, log, tests_timeout(settings), redactor=redactor, reason=reason,
                                       audit_failed=audit_failed)
            if result.quarantined:
                if not result.admitted:
                    try:
                        gitops.check_quarantine(cwd)
                    except gitops.SandboxQuarantineError as exc:
                        raise gitops.SandboxQuarantineError(_test_diagnostic(redactor, exc)) from None
                raise gitops.SandboxQuarantineError(outcome.summary)
            if cancellation.signum == signal.SIGINT:
                raise _SandboxInterrupted(outcome.summary)
            return outcome
    if settings.root is None or cwd.resolve() != settings.root.resolve():
        gitops.check_quarantine(cwd)
    allowed = hostexec.permission(settings, command, cwd)
    if not allowed.allowed:
        summary = f"tests not run: {_test_diagnostic(redactor, allowed.reason)}"
        log.write_text(f"{summary}\n", encoding="utf-8")
        return TestOutcome("blocked", summary, policy=True)
    if allowed.mode == "approved":
        hostexec.mark_used()
    timeout = tests_timeout(settings)
    blocked = False
    try:
        completed = subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                                   env=hostexec.scrubbed_env())
        output, code = (completed.stdout or "") + (completed.stderr or ""), completed.returncode
        blocked = code in (126, 127)  # the command could not be run at all
    except subprocess.TimeoutExpired:
        output, code = f"tests timed out after {timeout}s", -1
    except OSError as exc:
        output, code, blocked = f"tests could not run: {exc}", -1, True
    output, complete = _redact_test_output(redactor, output)
    log.write_text(output, encoding="utf-8")
    outcome = "blocked" if blocked else "passed" if code == 0 else "failed"
    return TestOutcome(outcome, hostexec.reason_text(_test_summary(output, code)),
                       complete=complete and _ran_to_its_end(code))


def _test_summary(output: str, code: int) -> str:
    summary = next((line for line in reversed(output.splitlines())
                    if any(word in line for word in (" passed", " failed", "Tests:", "ok ", "FAIL"))),
                   redact.clip(output, 300, tail=True))
    return summary.strip() or f"exit code {code}"


def run_tests_outcome(settings: Settings, cwd: Path, log: Path, override: str | None = None, *,
                      sandbox_tests: bool = False, run: Run | None = None, phase: str = "round",
                      cancel: sandbox.Cancellation | None = None) -> TestOutcome:
    return _run_test_command(settings, cwd, log, override, sandbox_tests=sandbox_tests, run=run, phase=phase,
                             cancel=cancel)


def run_tests(settings: Settings, cwd: Path, log: Path, override: str | None = None, *,
              sandbox_tests: bool = False, run: Run | None = None, phase: str = "round",
              cancel: sandbox.Cancellation | None = None) -> TestRun:
    result = _run_test_command(settings, cwd, log, override, sandbox_tests=sandbox_tests, run=run, phase=phase,
                               cancel=cancel)
    return TestRun(result.outcome in ("passed", "not_configured"), result.summary, result.outcome, result.policy,
                   result.complete)


def outcome_of(result: Any) -> str:
    """The outcome enum of a ``run_tests`` result; plain ``(passed, summary)`` tuples work too."""
    return getattr(result, "outcome", None) or ("passed" if result[0] else "failed")


def judge_outcome(outcome: str, summary: str, output: str, baseline: set[str]) -> tuple[str, str, set[str]]:
    """``judge_tests`` on the enum: only ``passed`` and ``failed`` are judged, never ``blocked``,
    ``not_configured`` or ``skipped``."""
    if outcome not in ("passed", "failed"):
        return outcome, summary, set()
    passed, summary, new = judge_tests(outcome == "passed", summary, output, baseline)
    return ("passed" if passed else "failed"), summary, new


class RunCollision(RuntimeError):
    pass


class AgentConfigChanged(RuntimeError):
    """``.claude/``, ``.codex/``, ``.mcp.json`` or ``.envrc`` appeared or changed in a worktree during the run."""


def generated_id(prefix: str = "") -> str:
    return f"{prefix}{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"


def reserve_run_directory(settings: Settings, run_id: str, *, worktree: bool) -> Path:
    directory = settings.state_dir / "runs" / run_id
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        directory.mkdir()
    except FileExistsError as exc:
        raise RunCollision(f"run path already occupied: {directory}") from exc
    try:
        if worktree:
            gitops.check_worktree_names(settings, run_id)
    except Exception:
        directory.rmdir()
        raise
    return directory


@dataclass
class Run:
    settings: Settings
    id: str
    dir: Path
    report: list[str]
    redactor: redact.Redactor = field(default_factory=redact.Redactor, repr=False, compare=False)

    @classmethod
    def new(cls, settings: Settings, run_id: str | None = None, *, prefix: str = "",
            worktree: bool = False) -> Run:
        if run_id:
            directory = settings.state_dir / "runs" / run_id
            directory.mkdir(parents=True, exist_ok=True)
        else:
            while True:
                run_id = generated_id(prefix)
                try:
                    directory = reserve_run_directory(settings, run_id, worktree=worktree)
                except (RunCollision, gitops.WorktreeCollision):
                    continue
                break
        return cls(settings, run_id, directory, [f"# Harness run {run_id}", ""])

    def log(self, line: str) -> None:
        print(line, flush=True)
        self.report.append(f"- {line}")

    def test_log(self, line: str) -> None:
        self.log(self.redactor.text(line))

    def audit_sandbox(self, phase: str, command: str, worktree: Path | None, start: float,
                      result: sandbox.ExecResult) -> bool:
        refused = result.status == "blocked" and not result.admitted and result.exit_code is None
        record = {
            "run_id": self.redactor.text(self.id),
            "phase": phase,
            "execution_id": result.execution_id or secrets.token_hex(16),
            "backend": "" if refused else result.backend,
            "policy_hash": "" if refused else result.policy_hash,
            "command_sha256": _command_hash(command),
            "command": _test_diagnostic(self.redactor, command),
            "worktree": self.redactor.text(str(worktree)) if worktree is not None else None,
            "network": "deny",
            "start": start,
            "duration": result.duration,
            "status": result.status,
            "exit_code": result.exit_code,
            "truncated": result.truncated,
            "bytes_seen": result.bytes_seen,
            "quarantined": result.quarantined,
            "reason": result.reason,
        }
        data = (json.dumps(record) + "\n").encode("utf-8")
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(self.dir / "sandbox.jsonl", flags, 0o600)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise OSError("audit path is not a regular file with one link")
                if stat.S_IMODE(info.st_mode) != 0o600:
                    os.fchmod(fd, 0o600)
                if os.write(fd, data) != len(data):
                    raise OSError("short audit write")
            finally:
                os.close(fd)
        except OSError:
            self.log("could not append sandbox audit record")
            return False
        return True

    def save(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def finish(self, extra: list[str] | None = None) -> None:
        self.save("report.md", "\n".join(self.report + (extra or [])) + "\n")

    def meta(self, **values: Any) -> None:
        path = self.dir / "run.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        data.pop("baseline_command", None)
        data.update(values)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(temporary, path)  # a crash leaves the old file or the new one: a resumed goal decides from it

    def reopen(self) -> None:
        """Start counting again: what the run spent until now is in its goal already."""
        self.meta(executor_calls=0, reviewer_calls=0, tokens_used=0, unmeasured_calls=0, outcome=None)


def load_run(settings: Settings, run_id: str) -> dict[str, Any]:
    path = settings.state_dir / "runs" / run_id / "run.json"
    if not path.exists():
        raise FileNotFoundError(f"no run {run_id!r} in {settings.state_dir / 'runs'}")
    return json.loads(path.read_text(encoding="utf-8"))


def research(settings: Settings, question: str, *, run: Run, context: str = "") -> str:
    result = run_role(settings, "researcher", prompt("research", settings, question=question, context=context),
                      log_dir=run.dir, wait_for_quota=False)
    run.save("research.md", result.text)
    run.log(f"research ({result.model} via {result.account}): {'ok' if result.ok else 'FAILED'}")
    return result.text if result.ok else ""


def ask_planner(settings: Settings, planner: str, text: str, *, run: Run, schema: Path | None = None) -> Any:
    """The planner's answer, or ``None`` (logged) when no planner is available or its call failed."""
    try:
        result = run_role(settings, planner, text, schema=schema, log_dir=run.dir, wait_for_quota=False)
    except QuotaExhausted as exc:
        run.log(f"no planner available: {exc}")
        return None
    if not result.ok:
        run.log(f"planner {result.role} failed; see {result.log_path}")
        return None
    return result


def review_draft(settings: Settings, name: str, text: str, *, run: Run, round_number: int) -> dict[str, Any]:
    """The verdict of the ``plan_review`` role. It and the replies are saved as ``<name>.r<N>.*``."""
    call, verdict = review_with_retry(
        lambda review_prompt: run_role(settings, "plan_review", review_prompt, schema=VERDICT_SCHEMA, log_dir=run.dir,
                                       wait_for_quota=False),
        text, on_invalid=lambda reply: run.save(f"{name}.r{round_number}.invalid.txt", reply))
    run.save(f"{name}.r{round_number}.raw.txt", call.text)
    run.save(f"{name}.r{round_number}.json", json.dumps(verdict, indent=1))
    return verdict


def make_plan(settings: Settings, task: str, *, run: Run, planner: str, max_rounds: int,
              research_brief: str = "") -> str | None:
    feedback = ""
    plan = ""
    research_block = f"Research brief (from the web; verify before relying on it):\n{research_brief}" \
        if research_brief else ""
    plan_rounds = int(settings.section("pipeline").get("plan_rounds", 2))
    for round_number in range(1, plan_rounds + 1):
        result = ask_planner(settings, planner, prompt("plan", settings, task=task, feedback=feedback,
                                                       research=research_block), run=run)
        if result is None:
            return None
        plan = result.text
        run.save(f"plan.r{round_number}.md", plan)
        try:
            review = review_draft(settings, "plan_review", prompt("plan_review", settings, task=task, plan=plan),
                                  run=run, round_number=round_number)
        except BudgetExhausted:
            run.save("plan.md", plan)
            run.log("plan saved unreviewed")
            raise
        except QuotaExhausted as exc:
            # An unreviewed plan is not executed. It is saved so the head agent can
            # review it, then resume with `ah do --plan <run>/plan.md`.
            run.save("plan.md", plan)
            run.log(f"plan review unavailable ({exc}); plan saved unreviewed, stopping")
            return None
        issues = blocking(review)
        run.log(f"plan round {round_number} ({result.role}): {review.get('verdict')}, {len(issues)} blocking")
        if approved(review):
            break
        feedback = ("Revise your previous plan.\nPrevious plan:\n" + plan + "\n\n"
                    + feedback_text(review_findings(review)))
    else:
        run.log("plan not approved")
        return None
    run.save("plan.md", plan)
    return plan


@dataclass
class ExecOutcome:
    status: str
    branch: str
    worktree: Path
    base: str
    head: str
    rounds: int
    tests_status: str
    tests_summary: str
    open_issues: list[dict[str, Any]]
    usage: dict[str, int | None]
    executor_calls: int = 0
    reviewer_calls: int = 0
    tokens_used: int = 0  # sum of the known quota tokens of all calls
    unmeasured_calls: int = 0  # calls whose usage carries no token count
    switches: list[str] = field(default_factory=list)  # calls that another role answered (its ``fallback``)
    report: dict[str, Any] | None = None  # what a reading node found

    @classmethod
    def stored(cls, meta: dict[str, Any]) -> ExecOutcome | None:
        """The outcome that ``execute`` wrote to the run metadata, or ``None`` when it did not get that far."""
        try:
            return cls(**{**meta["outcome"], "worktree": Path(meta["outcome"]["worktree"])})
        except (KeyError, TypeError):
            return None


class Calls:
    """The model calls of one run. After each one the run metadata says what all of them spent, so a caller that only
    sees an exception can count it."""

    def __init__(self, settings: Settings, run: Run, cwd: Path, cap: int | None, switches: Iterable[str] = ()) -> None:
        self.settings, self.run, self.cwd, self.cap = settings, run, cwd, cap
        self.usages: list[dict[str, int | None]] = []
        self.counted = {"executor": 0, "reviewer": 0}
        self.switches = list(switches)

    def ask(self, role: str, text: str, **options: Any) -> Any:
        try:
            return run_role(self.settings, role, text, cwd=self.cwd, log_dir=self.run.dir, wait_for_quota=False,
                            **options)
        except BaseException as exc:
            if spent := getattr(exc, "usage", None):  # an account ran out during the call
                self._spent(spent)
            raise

    def count(self, kind: str, role: str, call: Any, round_number: int) -> None:
        """Count an answered call as one of ``kind`` ("executor" or "reviewer")."""
        self.counted[kind] += 1
        answered = getattr(call, "role", None) or role
        if answered != role:
            self.switches.append(f"round {round_number}: {answered} ({call.model}) instead of {role}")
        self._spent(call.usage)

    def _spent(self, usage: dict[str, int | None]) -> None:
        self.usages.append(usage)
        self.run.meta(**self.totals())

    def totals(self) -> dict[str, Any]:
        measured = [quota_tokens(usage) for usage in self.usages]
        return {**{f"{kind}_calls": number for kind, number in self.counted.items()},
                "tokens_used": sum(tokens for tokens in measured if tokens is not None),
                "unmeasured_calls": sum(1 for tokens in measured if tokens is None), "switches": self.switches}

    def usage(self) -> dict[str, int | None]:
        return combine_usage(self.usages, ignore_empty=False) if self.usages else empty_usage()

    def left(self) -> int | None:
        """The quota tokens that the cap leaves, ``None`` without a cap."""
        return None if self.cap is None else self.cap - sum(quota_tokens(usage) or 0 for usage in self.usages)


def _next_round(run_dir: Path) -> int:
    highest = 0
    for pattern in ("execute.r*.md", "review.r*.json"):
        for path in run_dir.glob(pattern):
            parts = path.name.split(".")
            if len(parts) >= 3 and parts[1].startswith("r") and parts[1][1:].isdigit():
                highest = max(highest, int(parts[1][1:]))
    return highest + 1


def _check_test_cancel(cancel: sandbox.Cancellation | None) -> None:
    if cancel is not None and cancel.is_set():
        raise LeaseLost("goal lease lost")


def _sample_baseline_on_base(settings: Settings, base: str, base_log: Path,
                             tests_override: str | None, *, sandbox_tests: bool = False,
                             run: Run | None = None, cancel: sandbox.Cancellation | None = None) -> TestRun:
    _check_test_cancel(cancel)
    root = gitops._root(settings)
    wt_dir = settings.state_dir / "wt"
    wt_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"base-{run.id}-" if run is not None else "base-"  # the run that a quarantine there belongs to
    temp_root = Path(tempfile.mkdtemp(prefix=prefix, dir=wt_dir))
    sample_wt = temp_root / "wt"
    gitops.check_quarantine(sample_wt)
    linked: list[str] = []
    quarantined = False
    try:
        gitops.git("worktree", "add", "--detach", "-q", str(sample_wt), base, cwd=root)
        for relative in settings.section("worktree").get("link") or []:
            source, target = root / relative, sample_wt / relative
            if source.exists() and not target.exists() and not target.is_symlink():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source)
                linked.append(relative)
        return run_tests(settings, sample_wt, base_log, tests_override,
                         sandbox_tests=sandbox_tests, run=run, phase="baseline", cancel=cancel)
    except gitops.SandboxQuarantineError:
        quarantined = True
        raise
    finally:
        if not quarantined:
            with gitops.quarantine_operation(root, sample_wt):
                with gitops.unlink_runtime_links(sample_wt, linked):
                    gitops.git("worktree", "remove", "--force", str(sample_wt), cwd=root, check=False)
                gitops.prune_worktrees(root)
                shutil.rmtree(temp_root, ignore_errors=True)


def stage_and_commit(settings: Settings, worktree: Path, message: str, run: Run) -> list[str]:
    """Stage what the agent changed (safely) and commit; returns refusal notes.

    A populated gitlink (its directory has a ``.git`` a worker planted) is cleaned up first by ``gitops.stage_safely``
    (the ``.git`` is removed, never followed) and ends the run ``blocked`` (``gitops.NestedRepositoryError``) before
    anything is staged. A gitlink the base does not have that reached the index anyway (the worker ran ``git add`` or
    ``update-index`` itself) is taken out of the index and ends the run ``blocked`` the same way: the worker is not
    asked to fix it, and nothing is committed from this round."""
    with gitops.quarantine_operation(gitops._root(settings), worktree):
        staged = gitops.stage_safely(settings, worktree)
        notes = [f"{path} ({reason})" for path, reason in staged.refused]
        dropped = gitops.drop_staged_gitlinks(worktree)
        if dropped:
            if notes:
                run.log("not staged: " + ", ".join(notes))
            raise gitops.NestedRepositoryError(
                f"a submodule or nested repository reached the index ({', '.join(dropped[:10])}); removed from the "
                "index with update-index; nothing is committed from this worktree")
        unsafe = gitops.unsafe_staged(settings, worktree)
        if unsafe:
            notes.extend(unsafe)
            run.log("not staged: " + ", ".join(notes))
            return notes
        if notes:
            run.log("not staged: " + ", ".join(notes))
        gitops.commit_if_staged(worktree, message, settings=settings)
        return notes


def resume_point(settings: Settings, run_id: str) -> dict[str, Any]:
    """Where a run that an exception ended goes on (see ``execute``); empty when it cannot."""
    try:
        return load_run(settings, run_id).get("resume") or {}
    except (OSError, ValueError):
        return {}


def checkpoint(settings: Settings, worktree: Path, run: Run) -> str:
    """Commit what an interrupted executor call left, under the rules of a round commit; returns the head.

    What must not be committed stays in the worktree, and the resumed run meets the same refusal.
    """
    if resume_point(settings, run.id).get("next") == "executor":
        try:
            if command := tests_command(settings):
                gitops.block_populated_gitlinks(worktree)
                testbox.preflight(settings, worktree, command, log=run.test_log)
            stage_and_commit(settings, worktree, f"harness {run.id}: checkpoint", run)
        except testbox.PolicyRefused as refused:
            run.test_log(f"no checkpoint commit: {refused}")
    return gitops.git("rev-parse", "HEAD", cwd=worktree)


INTERRUPTED = ("An earlier call on this task was stopped before it ended. The worktree may hold its unfinished work: "
               "read it and go on from there.")


def check_resume(settings: Settings, worktree: Path, branch: str, meta: dict[str, Any]) -> Path:
    """Check that the run described by ``meta`` can go on in ``worktree``; returns the resolved path."""
    worktree = gitops.validate_resume_worktree(settings, worktree, branch)
    # The registration must still be the one this run recorded when it started.
    gitops.check_recorded_git_dir(worktree, meta.get("git_dir"))
    gitops.block_populated_gitlinks(worktree)  # a planted ``.git`` under a gitlink: removed, the run is blocked
    if dropped := gitops.drop_staged_gitlinks(worktree):
        raise gitops.NestedRepositoryError(
            f"refusing to resume: a submodule or nested repository is in the index ({', '.join(dropped[:10])}); "
            "removed from the index with update-index")
    if staged_problems := gitops.unsafe_staged(settings, worktree):
        raise gitops.GitError("refusing to resume with unsafe staged changes:\n  " + "\n  ".join(staged_problems))
    return worktree


def execute(settings: Settings, *, run: Run, task: str, plan: str, executor: str, max_rounds: int,
            tests_override: str | None = None, base_ref: str = "HEAD", branch: str | None = None,
            resume_worktree: Path | None = None,
            on_child: Callable[[int], None] | None = None, write_git: bool = True,
            token_cap: int | None = None, baseline_ref: str | None = None,
            stop_on_blocked: bool = False, sandbox_tests: bool = False,
            cancel: sandbox.Cancellation | None = None, allow_fallback: bool = True,
            write_set: list[str] | None = None) -> ExecOutcome:
    """Executor → tests → review rounds in a worktree.

    The executor never gets write access to the repository's common ``.git`` (``write_git`` is kept for the
    callers' signature; the harness always commits). The test runner must be available and allowed before
    any model call, or the run ends ``blocked``. ``token_cap`` bounds
    the quota tokens of all calls: nothing is spawned once it is spent. ``baseline_ref`` samples the
    failing-test baseline on that ref instead of on the worktree's base. ``stop_on_blocked`` ends the
    run with status ``blocked`` when the test command cannot be run at all (exit 126/127); without it
    such a result is an ordinary failed test run, as it always was (``ah do``: a task may create the
    very script the test command runs). ``write_set`` limits the files that the branch may change.

    Before every model call the run metadata says what comes next (``resume``). A run that an exception ended
    there goes on with ``resume_worktree``: an executor call is made again with the same feedback, a reviewer
    call is made without paying the executor twice, and only the rounds that were left are run. A run that
    reached an outcome has no such point: ``resume_worktree`` starts new rounds.
    """
    _check_test_cancel(cancel)
    meta_path = run.dir / "run.json"
    existing_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    root = gitops._root(settings)
    if resume_worktree is not None:
        resolved_branch = branch or gitops.worktree_names(settings, run.id)[1]
        worktree = check_resume(settings, resume_worktree, resolved_branch, existing_meta)
        base_candidate = str(existing_meta["base"]) if base_ref == "HEAD" and existing_meta.get("base") else base_ref
        base = gitops.git("rev-parse", "--verify", "--end-of-options", f"{base_candidate}^{{commit}}", cwd=root)
        ancestor_check = gitops.git_process("merge-base", "--is-ancestor", base, "HEAD", cwd=worktree)
        if ancestor_check.returncode != 0:
            raise gitops.GitError(f"base {base} is not an ancestor of HEAD in {worktree}")
        point = existing_meta.get("resume") or {}
        start_round = point.get("round") or _next_round(run.dir)
    else:
        worktree, base, resolved_branch = gitops.create_worktree(settings, run.id, base_ref=base_ref, branch=branch)
        point = {}
        start_round = 1
    baseline_sha = (gitops.git("rev-parse", "--verify", "--end-of-options", f"{baseline_ref}^{{commit}}", cwd=root)
                    if baseline_ref is not None else None)
    git_dir = gitops.expected_git_dir(worktree)  # from the main repository's registry, never from the worktree
    run.meta(worktree=str(worktree), base=base, branch=resolved_branch, task=redact.clip(task, 2000), outcome=None,
             **({"git_dir": str(git_dir)} if git_dir is not None else {}))
    # What a worker or the shell reads when it starts here (.claude/, .codex/, .mcp.json, .envrc): recorded now, and
    # checked before every agent call. If it appeared or changed, the run stops: nothing the agent wrote there runs.
    # Kept with the run: a resume or ``ah ship`` compares with what this run started from, never with what it left.
    config_before = existing_meta.get("agent_config") if resume_worktree is not None else None
    if config_before is None:
        config_before = gitops.agent_config_fingerprint(worktree)
        run.meta(agent_config=config_before)

    def config_changed() -> str:
        changed = gitops.agent_config_changes(worktree, config_before)
        return ("agent/shell configuration appeared or changed in the worktree since the run started ("
                + ", ".join(changed[:10]) + "); not running another agent") if changed else ""

    protect = ", ".join(settings.protect() + list(settings.section("worktree").get("link") or []))
    command = tests_command(settings, tests_override)
    tests = _test_diagnostic(run.redactor, command) if command else "no test command configured"
    status = "changes"
    open_issues: list[dict[str, Any]] = point.get("issues") or []
    feedback = feedback_text(open_issues) + "\n\n" if open_issues else ""
    if point:
        feedback += INTERRUPTED
    # Changes to existing tests that the reviewer accepted: id → reason.
    accepted: dict[str, str] = {item["id"]: item["reason"] for item in existing_meta.get("changed_tests") or []
                                if item["accepted"]} if point else {}
    calls = Calls(settings, run, worktree, token_cap, (existing_meta.get("switches") or []) if point else [])
    last_round = start_round + min(max_rounds + 1, point.get("rounds_left", max_rounds + 1)) - 1
    rounds_run = start_round - 1 if point else 0
    tests_status = "not configured" if not command else "unknown"
    tests_summary = "no test command configured ([tests] command)" if not command else ""

    def conclude(final: str) -> ExecOutcome:
        head = gitops.git("rev-parse", "HEAD", cwd=worktree)
        commits = gitops.git("log", "--oneline", f"{base}..HEAD", cwd=worktree)
        run.meta(status=final, tests_status=tests_status)
        run.log(f"status: {final}; branch {resolved_branch} in {worktree}")
        host_lines = [] if sandbox_tests else hostexec.report_lines()
        if host_lines and (grant := hostexec.current_grant()) is not None:
            run.meta(host_tests="approved_ran", host_tests_approval=grant.approval)
        run.finish(["", "## Commits", "", commits or "(none)"] + (["", *host_lines] if host_lines else []))
        outcome = ExecOutcome(
            status=final,
            branch=resolved_branch,
            worktree=worktree,
            base=base,
            head=head,
            rounds=rounds_run,
            tests_status=tests_status,
            tests_summary=tests_summary,
            open_issues=open_issues,
            usage=calls.usage(),
            **calls.totals(),
        )
        # Last, and in one write: a caller that died before it could act on this outcome finds it here.
        run.meta(outcome={**asdict(outcome), "worktree": str(worktree)}, resume=None)
        return outcome

    def next_call(kind: str, **state: Any) -> None:
        """Record what comes next, so that a run which an exception ends there can go on."""
        run.meta(resume={"round": round_number, "next": kind, "rounds_left": last_round - round_number + 1,
                         "round_start": round_start, "issues": open_issues, **state})

    def config_blocked(reason: str) -> ExecOutcome:
        reason = hostexec.reason_text(reason)
        run.meta(reason=reason)
        run.log(f"BLOCKED — {reason}")
        return conclude("blocked")

    def tests_blocked(summary: str, message: str, *, policy: bool) -> ExecOutcome:
        nonlocal tests_status, tests_summary
        tests_status, tests_summary = "blocked", summary
        configure = sandbox_tests and policy and summary != "cancelled" and not summary.startswith("stopped:")
        run.meta(tests_summary=summary, reason=summary, sandbox_policy=configure)
        run.log(message)
        return conclude("blocked")

    # Before any model call: a Codex worker with the user's own Codex config loaded does not start in a tree with a
    # project .codex/ (hooks, MCP servers).
    if refusal := codex_roles_refusal(settings, worktree, [executor, "reviewer"]):
        return config_blocked(refusal)

    # Only the host path consults the per-run grant or user opt-in.
    if not sandbox_tests:
        gate = hostexec.permission(settings, command, worktree)
        if not gate.allowed:
            reason = _test_diagnostic(run.redactor, gate.reason)
            tests_status, tests_summary = "blocked", f"tests not run: {reason}"
            run.meta(tests_status=tests_status, tests_summary=tests_summary, reason=reason)
            run.log(f"tests BLOCKED — {reason}; not running the executor")
            return conclude("blocked")

    def run_tests_here(log: Path, **extra: Any) -> Any:
        """Run the tests in the worktree. Under a write set the new files they leave are removed: the next commit
        would count them as the worker's."""
        before = gitops.untracked(worktree) if write_set is not None else []
        result = run_tests(settings, worktree, log, tests_override, **extra, **test_kwargs)
        if write_set is not None and outcome_of(result) in ("passed", "failed"):
            gitops.clean_untracked(settings, worktree, spare=before)
        return result

    # Failures already on the base are not this change's to fix; agents told to
    # "make the suite pass" otherwise rewrite unrelated tests or fixtures.
    baseline: set[str] = set()
    checked_tree = False
    test_kwargs = {"sandbox_tests": True, "run": run} if sandbox_tests else {}
    if cancel is not None:
        test_kwargs["cancel"] = cancel
    if command and settings.section("tests").get("baseline", True):
        base_log = run.dir / "tests.base.log"
        baseline_base = baseline_sha or base
        command_hash = _command_hash(command)
        can_reuse = (resume_worktree is not None and base_log.exists()
                     and existing_meta.get("baseline_base") == baseline_base
                     and existing_meta.get("baseline_command_sha256") == command_hash
                     and existing_meta.get("baseline_sandboxed", False) == sandbox_tests
                     and existing_meta.get("baseline_outcome") != "blocked")
        if can_reuse:
            base_passed = bool(existing_meta.get("baseline_passed"))
            if not base_passed and existing_meta.get("baseline_complete"):
                baseline = failed_tests.known(base_log.read_text(encoding="utf-8"))
        else:
            if baseline_sha is not None or resume_worktree is not None:
                base_result = _sample_baseline_on_base(settings, baseline_base, base_log, tests_override, **test_kwargs)
            else:
                phase = {"phase": "baseline"} if sandbox_tests else {}
                base_result = run_tests_here(base_log, **phase)
                checked_tree = True
            _check_test_cancel(cancel)
            base_passed, base_summary = base_result
            base_outcome = outcome_of(base_result)
            if base_outcome == "blocked" and not stop_on_blocked and not getattr(base_result, "policy", False):
                base_outcome = "failed"
            base_complete = getattr(base_result, "complete", True)
            run.meta(baseline_base=baseline_base, baseline_command_sha256=command_hash, baseline_passed=base_passed,
                     baseline_outcome=base_outcome, baseline_sandboxed=sandbox_tests, baseline_complete=base_complete)
            if base_outcome == "blocked":
                message = f"tests on base: BLOCKED — {base_summary}; not running the executor"
                return tests_blocked(base_summary, message, policy=getattr(base_result, "policy", False))
            if not base_passed:
                if base_complete:
                    baseline = failed_tests.known(base_log.read_text(encoding="utf-8"))
                reason = ("" if baseline else " (the run did not end normally, so it excuses no failure)"
                          if not base_complete else
                          " (its output does not name every failure, so it excuses none)")
                run.log(f"tests on base: FAIL — {base_summary}; {len(baseline)} known failures will not block{reason}")

    def check_policy(*, backend: bool = False) -> ExecOutcome | None:
        if not sandbox_tests:
            return None
        start = time.time()
        try:
            if not command:
                if not backend:
                    gitops.check_quarantine(worktree)
                return None
            if backend and (unavailable := sandbox.unavailable_reason()):
                raise testbox.PolicyRefused(unavailable)
            testbox.preflight(settings, worktree, command, log=run.test_log)
        except (testbox.PolicyRefused, gitops.SandboxQuarantineError) as exc:
            reason = _test_diagnostic(run.redactor, exc)
            quarantined = isinstance(exc, gitops.SandboxQuarantineError)
            run.audit_sandbox("round", command or "", worktree, start,
                              sandbox.ExecResult("blocked", reason=reason, quarantined=quarantined))
            if quarantined:
                raise gitops.SandboxQuarantineError(reason) from None
            return tests_blocked(reason, f"BLOCKED — {reason}", policy=True)
        return None

    if not checked_tree and (refusal := check_policy(backend=True)):  # no test ran in this tree yet
        return refusal
    executor_kwargs: dict[str, Any] = {}
    if sandbox_tests:
        from .workershell import WorkerShell

        executor_kwargs["shell"] = WorkerShell(settings, worktree, run, cancel=cancel, tests=command)
    role_kwargs: dict[str, Any] = {"on_child": on_child} if on_child is not None else {}
    if cancel is not None:
        role_kwargs["cancel"] = cancel
    if not allow_fallback:
        role_kwargs["allow_fallback"] = False

    def call_kwargs() -> dict[str, Any]:
        left = calls.left()
        return {**role_kwargs, **({"max_tokens": left} if left is not None else {})}

    for round_number in range(start_round, last_round + 1):
        _check_test_cancel(cancel)
        left = calls.left()
        if left is not None and left <= 0:
            run.log("token budget spent; not starting another call")
            return conclude("budget_stopped")
        if reason := config_changed():
            return config_blocked(reason)
        rounds_run += 1
        round_start = point.get("round_start") or gitops.git("rev-parse", "HEAD", cwd=worktree)
        if point.get("next") == "reviewer":  # this round's executor call is done and committed
            executor_ok, worker = point["executor_ok"], point["worker"]
        else:
            next_call("executor")
            run.meta(reviewed=None)  # the last verdict was about other code
            result = calls.ask(
                executor, prompt("execute", settings, plan=plan, feedback=feedback, tests=tests, protect=protect),
                add_dirs=[],  # never the common .git (engines)
                timeout=5400, **call_kwargs(), **executor_kwargs)
            executor_ok, worker = result.ok, f"{result.model} via {result.account}"
            calls.count("executor", executor, result, round_number)
            _check_test_cancel(cancel)  # a lease lost during the call: commit nothing
            run.save(f"execute.r{round_number}.md", result.text)
            if result.capped:
                run.log("executor call stopped at the token cap")
                return conclude("budget_stopped")
            # An unignored venv could otherwise become tracked when the harness stages the worker's files.
            if sandbox_tests and command:
                gitops.block_populated_gitlinks(worktree)
            if refusal := check_policy():
                return refusal
            stage_and_commit(settings, worktree, f"harness {run.id}: round {round_number}", run)
        point = {}
        test_log = run.dir / f"tests.r{round_number}.log"
        test_result = run_tests_here(test_log)
        _check_test_cancel(cancel)
        passed, summary = test_result
        outcome = outcome_of(test_result)
        if outcome == "blocked" and not stop_on_blocked and not getattr(test_result, "policy", False):
            outcome = "failed"
        if outcome == "blocked":
            message = (f"execute round {round_number} ({worker}): "
                       f"{format_tests('blocked', summary)}; stopping, no retry")
            return tests_blocked(summary, message, policy=getattr(test_result, "policy", False))
        new_failures: set[str] = set()
        if outcome in ("passed", "failed"):
            known = baseline if getattr(test_result, "complete", True) else set()  # else a new failure may be missing
            passed, summary, new_failures = judge_tests(passed, summary, test_log.read_text(encoding="utf-8"), known)
        tests_status = test_state(settings, passed, tests_override)
        tests_summary = summary
        run.meta(tests_status=tests_status, tests_summary=summary)
        test_report = format_tests(tests_status, summary)
        unsafe = gitops.unsafe_changes(settings, worktree, base)
        run.log(f"execute round {round_number} ({worker}): {test_report}")
        left = calls.left()
        if left is not None and left <= 0:
            run.log("token budget spent; not starting the reviewer")
            return conclude("budget_stopped")
        # The harness runs git and hands the reviewer the diff (a Claude reviewer has no shell).
        diff_dir = run.dir / "diffs"
        if round_number == 1 or not open_issues:
            diff, read_dirs = review_diff(worktree, base, "HEAD", diff_dir, f"review.r{round_number}")
            review_prompt = prompt("review", settings, branch=resolved_branch, base=base, task=task, plan=plan,
                                   tests=test_report, diff=diff)
        else:
            # Re-reviewing the whole branch every round costs the most tokens and
            # finds new nits each time; check the fixes and their side effects.
            diff, read_dirs = review_diff(worktree, round_start, "HEAD", diff_dir, f"review.r{round_number}")
            review_prompt = prompt("review_fix", settings, branch=resolved_branch, since=round_start, task=task,
                                   issues=feedback_text(open_issues), tests=test_report, diff=diff)
        review_kwargs: dict[str, Any] = {"read_dirs": read_dirs} if read_dirs else {}
        changed_tests = integrity.changed_tests(settings, worktree, base)
        schema = VERDICT_SCHEMA
        if asked := [item for item in changed_tests if item["id"] not in accepted]:
            schema = CHANGED_TESTS_SCHEMA
            review_prompt += "\n" + prompt("changed_tests", settings, findings=json.dumps(asked, indent=1))

        def call_reviewer(text: str, extra: dict[str, Any] = review_kwargs, schema: Path = schema) -> Any:  # B023
            if reason := config_changed():
                raise AgentConfigChanged(reason)
            return calls.ask("reviewer", text, schema=schema, **extra, **call_kwargs())

        def count_review(call: Any, round_number: int = round_number) -> None:
            calls.count("reviewer", "reviewer", call, round_number)
            _check_test_cancel(cancel)  # no second call after an invalid answer either

        next_call("reviewer", executor_ok=executor_ok, worker=worker)
        try:
            review_call, review = review_with_retry(
                call_reviewer, review_prompt, on_call=count_review,
                can_retry=lambda: (left := calls.left()) is None or left > 0,
                on_invalid=lambda text, n=round_number: run.save(f"review.r{n}.invalid.txt", text),
                schema_file=schema)
        except AgentConfigChanged as changed:
            return config_blocked(str(changed))
        run.save(f"review.r{round_number}.raw.txt", review_call.text)
        if review_call.capped:
            run.log("reviewer call stopped at the token cap")
            return conclude("budget_stopped")
        run.save(f"review.r{round_number}.json", json.dumps(review, indent=1))
        issues = review_findings(review)
        # The harness decides: a finding without an accepted reason blocks, whatever the verdict says.
        # Of two answers to one id the refusal counts.
        answers = {answer["id"]: answer for answer in sorted(review.get("changed_tests") or [],
                                                             key=lambda answer: not answer["accepted"])}
        for item in asked:
            answer = answers.get(item["id"]) or {"accepted": False, "reason": ""}
            if answer["accepted"] and answer["reason"].strip():
                accepted[item["id"]] = answer["reason"].strip()
            else:
                issues.append({**finding(
                    f"changes an existing test without an accepted reason: {integrity.describe(item)}. Reviewer: "
                    + (answer["reason"].strip() or "no reason"),
                    "restore what the test checked; if the task needs the change, say why in a comment next to it"),
                    "file": item["file"] or None})
        run.meta(changed_tests=[{**item, "accepted": item["id"] in accepted, "reason": accepted.get(item["id"], "")}
                                for item in changed_tests])
        run.meta(reviewed={"verdict": review.get("verdict"),
                           "notes": [issue for issue in review.get("issues") or [] if issue not in issues]})
        run.log(f"review round {round_number}: {review.get('verdict')}, {len(issues)} blocking")
        failures = []
        if not executor_ok:
            failures.append(finding("executor failed", "inspect executor output and finish the implementation"))
        if not gitops.branch_diff(worktree, round_start):
            failures.append(finding("round has no committed changes", "implement a real change in allowed files"))
        if not gitops.branch_diff(worktree, base):
            failures.append(finding("branch has no changes against the base", "implement the requested change"))
        if write_set is not None and (extra := verifiers.outside(
                write_set, [entry.path for entry in gitops.branch_diff(worktree, base)])):
            failures.append(finding(f"changes files outside the task's write set: {', '.join(extra[:20])}",
                                    "undo these changes; do what the task needs inside the write set, or say in the "
                                    "code why it cannot be done there"))
        for failure in failures:
            run.log(f"{failure['problem']}: {failure['fix']}")
        issues += failures
        if unsafe:
            run.log("unsafe branch: " + "; ".join(unsafe))
            fix = ("delete the offending file, symlink or submodule from the worktree; the harness stages and "
                   "commits changes itself, so do not run git add, git rm or git commit")
            issues += [{"severity": "blocking", "file": None, "line": None, "problem": problem, "fix": fix}
                       for problem in unsafe]
        if not passed:
            problem = f"tests fail: {summary}"
            if new_failures:
                problem += "; new failures (not failing on the base): " + ", ".join(
                    _test_diagnostic(run.redactor, name) for name in sorted(new_failures)[:20])
            fix = ("fix these new failures; tests that already fail on the base branch are out of scope"
                   if baseline else "make the test suite pass")
            issues.append({"severity": "blocking", "file": None, "line": None, "problem": problem, "fix": fix})
        if not issues:
            status = "ready"
            open_issues = []
            break
        open_issues = issues
        feedback = feedback_text(issues)
    return conclude(status)


@pipeline_sigterm()
def pipeline(settings: Settings, task: str, *, plan_text: str | None = None, run_id: str | None = None,
             planner: str = "planner", executor: str = "executor", max_rounds: int | None = None,
             with_research: bool | None = None, tests_override: str | None = None,
             sandbox_tests: bool = False, explicit_host: bool = False) -> tuple[Run, str]:
    run = Run.new(settings, run_id, worktree=True)
    run.save("task.md", task)
    run.meta(id=run.id, status="planning")
    rounds = max_rounds if max_rounds is not None else int(settings.section("pipeline").get("max_rounds", 2))
    try:
        # Before any model call, pin the base and check the selected test runner.
        if run_id:
            gitops.check_quarantine(gitops.worktree_names(settings, run.id)[0])
        base = gitops.git("rev-parse", "--verify", "--end-of-options", "HEAD^{commit}", cwd=gitops._root(settings))
        try:
            command = tests_command(settings, tests_override)
            grant = None
            if sandbox_tests:
                if command and (reason := sandbox.unavailable_reason()):
                    raise testbox.PolicyRefused(reason)
                if command:
                    testbox.check_options(settings, command)
            else:
                with hostexec.foreground_run():
                    grant = hostexec.request_run_approval(settings, run, command, base, explicit_host=explicit_host)
        except (hostexec.HostTestsRefused, testbox.PolicyRefused) as refusal:
            reason = _test_diagnostic(run.redactor, refusal)
            if isinstance(refusal, testbox.PolicyRefused):
                phase = "baseline" if settings.section("tests").get("baseline", True) else "round"
                run.audit_sandbox(phase, command, None, time.time(), sandbox.ExecResult("blocked", reason=reason))
            run.meta(status="blocked", tests_status="blocked", reason=reason)
            run.log(f"blocked: {reason}; no model was called")
            run.finish()
            return run, "blocked"
        foreground = nullcontext() if sandbox_tests else hostexec.foreground_run()
        with foreground, hostexec.run_grant(grant):
            if plan_text:
                plan = plan_text
                run.save("plan.md", plan)
                run.log("plan: provided")
            else:
                brief = ""
                if with_research if with_research is not None else settings.section("pipeline").get("research", False):
                    brief = research(settings, f"What does an engineer need to know, from current external "
                                               f"sources, to do this task well?\n\n{task}", run=run)
                plan = make_plan(settings, task, run=run, planner=planner, max_rounds=rounds,
                                 research_brief=brief)
                if plan is None:
                    run.meta(status="no_plan")
                    run.finish()
                    return run, "no_plan"
            outcome = execute(settings, run=run, task=task, plan=plan, executor=executor, max_rounds=rounds,
                              tests_override=tests_override, base_ref=base, sandbox_tests=sandbox_tests)
        return run, outcome.status
    except _SandboxInterrupted as exc:
        reason = hostexec.reason_text(exc)
        run.meta(status="blocked", tests_status="blocked", tests_summary=reason, reason=reason)
        run.log(reason if reason.startswith("stopped:") else f"stopped: {reason}")
        run.finish()
        raise
    except (BudgetExhausted, QuotaExhausted, WorkerBlocked, gitops.WorktreeCollision, gitops.GitTamperError) as exc:
        # A worktree whose ``.git`` a worker changed is ``blocked`` (never ``ready``): nothing more is staged,
        # committed or pushed from it. ``GitTamperError`` is a ``GitError``, but no other ``GitError`` ends here.
        status = {BudgetExhausted: "budget", QuotaExhausted: "quota", WorkerBlocked: "blocked",
                  gitops.WorktreeCollision: "collision", gitops.GitTamperError: "blocked"}
        terminal = next(value for kind, value in status.items() if isinstance(exc, kind))
        reason = hostexec.reason_text(exc)
        if isinstance(exc, gitops.SandboxQuarantineError):
            run.meta(tests_status="blocked", tests_summary=reason)
        run.meta(status=terminal, reason=reason,
                 **({"blocked_by": exc.blocked_by} if isinstance(exc, gitops.GitTamperError) else {}))
        run.log(reason if reason.startswith("stopped:") else f"stopped: {reason}")
        run.finish()
        return run, terminal
    finally:
        # However the run ends (any status, an exception, a signal that unwinds the stack), no approval of
        # its own stays pending for someone to answer later.
        hostexec.expire_run_approvals(settings, run.id)
        # A SIGTERM during the approval wait left SIGTERM ignored so a second one could not cut this cleanup short
        # (the blocked status and the report are written by now); put the previous handler back.
        hostexec.restore_sigterm()
