import os
import sys

import pytest

from agent_harness import cli, pipeline, testbox
from agent_harness.core import hostexec, quarantine, sandbox, seatbelt


def command(settings, *args):
    options = cli.build_parser().parse_args(args)
    return options.func(options, settings)


def test_stop_requires_terminal_and_macos(settings, monkeypatch):
    monkeypatch.setattr(hostexec, "tty_available", lambda: False)
    with pytest.raises(SystemExit, match="interactive terminal"):
        command(settings, "quarantine", "stop", "one")
    monkeypatch.setattr(hostexec, "tty_available", lambda: True)
    monkeypatch.setenv(hostexec.SURFACE_ENV, "mcp")
    with pytest.raises(SystemExit, match="interactive terminal"):
        command(settings, "quarantine", "stop", "one")
    monkeypatch.delenv(hostexec.SURFACE_ENV)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(SystemExit, match="macOS"):
        command(settings, "quarantine", "stop", "one")


def test_listing_escapes_names_and_reasons(settings, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    text = "café\t\n\x1b\x7f\x9b\u2028\u2029\u202e\u200b"
    record = quarantine.Record(tmp_path, tmp_path / text, "quarantined", reason=text)
    monkeypatch.setattr(testbox, "blocking_records", lambda: [record])
    assert command(settings, "quarantine") == 0
    output = capsys.readouterr().out
    assert "live PIDs" not in output
    assert output.count(r"café\t\n\x1b\x7f\x9b\u2028\u2029\u202e\u200b") == 2


def test_stopped_even_with_an_exit_code(tmp_path):
    result = sandbox.ExecResult("completed", exit_code=1, reason="stopped: memory\n\u202e")
    log = tmp_path / "tests.log"
    outcome = pipeline._sandbox_outcome(result, log, 5)
    assert outcome.outcome == "blocked" and outcome.policy
    assert outcome.summary == r"stopped: memory\n\u202e"
    assert outcome.summary in log.read_text()


def test_stopped_baseline_ends_before_executor(settings, monkeypatch):
    settings.data["tests"].update(command="true", baseline=True)
    monkeypatch.setattr(sandbox, "unavailable_reason", lambda: "")
    calls = []

    def stopped(*args, **kwargs):
        calls.append(args)
        return sandbox.ExecResult("blocked", reason="stopped: disk space at café\n\x1b")

    monkeypatch.setattr(testbox, "run", stopped)
    monkeypatch.setattr(pipeline, "run_role", lambda *args, **kwargs: pytest.fail("unexpected model call"))
    run, status = pipeline.pipeline(settings, "task", plan_text="plan", sandbox_tests=True, max_rounds=2)
    assert status == "blocked" and len(calls) == 1
    meta = pipeline.load_run(settings, run.id)
    assert meta["reason"] == meta["tests_summary"] == r"stopped: disk space at café\n\x1b"
    assert meta["reason"] in (run.dir / "report.md").read_text()


def test_stop_requires_own_markers_and_dead_owner(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(hostexec, "tty_available", lambda: True)
    monkeypatch.delenv(hostexec.SURFACE_ENV, raising=False)
    directory = tmp_path / "records"
    directory.mkdir(mode=0o700)
    record = quarantine.Record(directory / "a.json", tmp_path, "quarantined", owner_pid=123, owner_start="start")
    monkeypatch.setattr(testbox, "blocking_records", lambda: [record])
    monkeypatch.setattr(quarantine, "process_start", lambda pid: "start")
    with pytest.raises(SystemExit, match="owner is still alive"):
        command(settings, "quarantine", "stop", "a")
    monkeypatch.setattr(quarantine, "process_start", lambda pid: None)
    (directory / ".markers-a-b-12345678").mkdir(mode=0o700)
    with pytest.raises(SystemExit, match="missing"):
        command(settings, "quarantine", "stop", "a")
    marker_dir = directory / ".markers-a-12345678"
    marker_dir.mkdir(mode=0o700)
    marker_dir.chmod(0o755)
    with pytest.raises(SystemExit, match="private"):
        command(settings, "quarantine", "stop", "a")


def test_stop_checks_each_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(seatbelt, "_own_pids", lambda: [10, 11, 12])
    versions = iter([1, 1, 2, 3, 4, 4])
    monkeypatch.setattr(quarantine, "_darwin_idversion", lambda pid: next(versions))
    monkeypatch.setattr(seatbelt, "_marker_pair", lambda pid, markers: (0, 1) if pid != 12 else (0, 0))
    signals = []
    monkeypatch.setattr(seatbelt, "_signal_generation", lambda pid, version, sig: signals.append((pid, version)))
    hunt = seatbelt._Hunt((tmp_path / "allow", tmp_path / "deny"), None)
    assert hunt.remaining(float("inf"), stop=True) == [10]
    assert signals == [(10, 1)]
    assert hunt.busy


def test_clean_protects_live_and_unknown_scratch(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(testbox, "_account_home", lambda: tmp_path)
    parent = settings.state_dir / "sandbox"
    parent.mkdir(mode=0o700, parents=True)
    live = parent / ("run-" + "a" * 32)
    live.mkdir()
    orphan = parent / ("run-" + "b" * 32)
    orphan.mkdir()
    records = tmp_path / testbox._RECORDS
    records.mkdir(mode=0o700, parents=True)
    broken = records / "broken.json"
    broken.write_text("bad")
    with pytest.raises(testbox.PolicyRefused, match="read"):
        testbox.clean_scratch(settings)
    assert live.is_dir() and orphan.is_dir()
    broken.unlink()
    fd = os.open(live, testbox._DIR_FLAGS)
    try:
        testbox.fcntl.flock(fd, testbox.fcntl.LOCK_EX)
        assert not testbox.clean_scratch(settings)
        assert live.is_dir() and not orphan.exists()
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS has markers")
def test_a_record_without_markers_can_be_released_by_a_person(settings, monkeypatch, tmp_path, capsys):
    """The harness died after it had written the record and before it had made the markers."""
    monkeypatch.setattr(hostexec, "tty_available", lambda: True)
    monkeypatch.delenv(hostexec.SURFACE_ENV, raising=False)
    records = tmp_path / "records"
    records.mkdir(mode=0o700)
    tree = tmp_path / "tree"
    tree.mkdir()
    quarantine.finish(quarantine.begin(records, tree, "early", "a" * 64), reason="uncertain")
    monkeypatch.setattr(testbox, "blocking_records", lambda: quarantine.blocking_records(records))
    monkeypatch.setattr(quarantine, "process_start", lambda pid: None)  # the harness that wrote it is gone
    with pytest.raises(SystemExit, match="marker directory is missing"):
        command(settings, "quarantine", "stop", "early")
    assert command(settings, "quarantine", "release", "early", "--note", "checked") == 0
    assert "cannot tell which processes" in capsys.readouterr().out and not quarantine.blocking_records(records)


def test_removing_scratch_is_bounded_and_clean_goes_on(tmp_path):
    scratch = tmp_path / "scratch"
    (scratch / "kept").mkdir(parents=True)
    assert "ah clean" in testbox._remove_scratch(scratch, seconds=0) and scratch.is_dir()
    assert not testbox._remove_scratch(scratch) and not scratch.exists()


def test_deep_scratch_and_outside_symlink(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("keep")
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "sentinel").write_text("keep")
    (scratch / "folder").symlink_to(folder, target_is_directory=True)
    fd = os.open(scratch, testbox._DIR_FLAGS)
    try:
        for _ in range(sys.getrecursionlimit() + 1):
            os.mkdir("d", dir_fd=fd)
            child = os.open("d", testbox._DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        os.symlink(outside, "link", dir_fd=fd)
    finally:
        os.close(fd)
    assert not testbox._remove_scratch(scratch)
    assert not scratch.exists() and outside.read_text() == "keep"
    assert (folder / "sentinel").read_text() == "keep"


def test_a_wide_scratch_directory_is_removed_in_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(testbox, "_SCRATCH_NAMES", 256)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for number in range(700):
        (scratch / str(number)).touch()
    assert not testbox._remove_scratch(scratch) and not scratch.exists()
