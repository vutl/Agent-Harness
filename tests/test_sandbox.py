import ast
import json
import os
import stat
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness.core import quarantine, sandbox, seatbelt

_DIGEST = "a" * 64


def test_paths_resolve_before_policy_checks(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    home, tree = root / "home", root / "tree"
    home.mkdir()
    tree.mkdir()
    (tree / "private").mkdir()
    alias = root / "alias"
    alias.symlink_to(tree, target_is_directory=True)
    monkeypatch.setenv("HOME", str(home))
    for path in (Path("/"), home, home.parent, alias, alias / "private", alias / ".." / "tree"):
        with pytest.raises(ValueError):
            sandbox.validate_policy(sandbox.ExecPolicy(write_roots=(path,)))
    with pytest.raises(ValueError, match="absolute"):
        sandbox.validate_policy(sandbox.ExecPolicy(read_roots=(Path("relative"),)))
    with pytest.raises(ValueError, match="deny root"):
        sandbox.validate_policy(sandbox.ExecPolicy(write_roots=(tree,), deny_roots=(alias / "private",)))
    policy = sandbox.validate_policy(sandbox.ExecPolicy(read_roots=(alias,), deny_roots=(alias / "missing",)))
    assert policy.read_roots == (tree,)
    assert policy.deny_roots == (tree / "missing",)
    if sys.platform == "darwin":
        assert sandbox.within(tree / "PRIVATE" / "child", tree / "private")
        with pytest.raises(ValueError, match="deny root"):
            sandbox.validate_policy(sandbox.ExecPolicy(write_roots=(tree,), deny_roots=(tree / "PRIVATE",)))


def test_quoting_and_deny_precedence(tmp_path):
    root = tmp_path.resolve()
    tree = root / 'tree") (allow default) (literal "\\more'
    tree.mkdir()
    markers = root / "allow", root / "deny"
    policy = sandbox.ExecPolicy(read_roots=(tree,), deny_roots=(tree / "secret",))
    rendered = seatbelt.render_profile(policy, markers)
    quoted = json.dumps(str(tree))
    assert rendered.startswith("(version 1)\n(deny default)\n")
    assert "\n(allow default)\n" not in rendered
    assert f"(allow file-read* file-map-executable (subpath {quoted}))" in rendered
    assert rendered.index(f"(subpath {quoted})") < rendered.index(
        f"(deny file-read* file-write* file-map-executable (subpath {json.dumps(str(tree / 'secret'))}))"
    )
    for char in ("\0", "\n", "\r", "\x1b", "\udcff", "\u2028"):
        with pytest.raises(ValueError, match="unsupported character"):
            seatbelt.render_profile(replace(policy, deny_roots=(root / f"bad{char}path",)), markers)


def test_profile_invariants(tmp_path):
    root = tmp_path.resolve()
    tree = root / "tree"
    tree.mkdir()
    markers = root / "allow", root / "deny"
    policy = sandbox.ExecPolicy(write_roots=(tree,), deny_roots=(Path("/usr/share/ungranted"),))
    lines = seatbelt.render_profile(policy, markers).splitlines()
    assert "(allow file-read* (literal \"/\"))" in lines
    assert "(allow file-read* (subpath \"/\"))" not in lines
    assert '(allow file-read-metadata (literal "/private"))' in lines
    assert '(allow file-read* file-write-data (literal "/dev/null"))' in lines
    assert lines.index("(allow process-fork process-exec* sysctl-read)") < lines.index(
        '(deny sysctl-read (sysctl-name-prefix "kern.procargs"))'
    )
    assert lines.index("(deny process-info*)") < lines.index("(allow process-info* (target self))")
    assert [line for line in lines if "allow signal" in line] == ["(allow signal (target same-sandbox))"]
    assert "(deny mach*)" in lines
    assert not any("allow network" in line for line in lines)
    with pytest.raises(ValueError, match="network"):
        seatbelt.render_profile(replace(policy, network="allow"), markers)
    assert f'(allow file-read-data (literal "{markers[0]}"))' in lines
    assert f'(deny file-read-data (literal "{markers[1]}"))' in lines
    assert lines[-1] == '(deny file-read* file-write* file-map-executable (subpath "/usr/share/ungranted"))'


@pytest.mark.parametrize(("cap", "expected"), [(0, b""), (1, b"a"), (5, b"abcij"), (10, b"abcdefghij"),
                                               (20, b"abcdefghij")])
def test_capture_counts_and_keeps_head_and_tail(cap, expected):
    capture = seatbelt._Output(cap)
    for chunk in (b"a", b"bcdefgh", b"ij"):
        capture.add(chunk)
    assert capture.result() == {"output": expected, "bytes_seen": 10, "truncated": cap < 10}


def test_policy_is_frozen_and_environment_is_exact():
    source = {"ONLY": "present"}
    policy = sandbox.ExecPolicy(env=source)
    source["OTHER"] = "irrelevant"
    assert dict(policy.env) == {"ONLY": "present"}
    with pytest.raises(TypeError):
        policy.env["OTHER"] = "irrelevant"
    assert sandbox.policy_hash(policy) != sandbox.policy_hash(replace(policy, env={}))


def test_hard_link_scan_is_per_root_and_bounded(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    first, second = root / "first", root / "second"
    first.mkdir()
    second.mkdir()
    source = first / "one"
    source.touch()
    internal = first / "two"
    internal.hardlink_to(source)
    (first / "outside-symlink").symlink_to(second, target_is_directory=True)
    seatbelt._scan_write_roots((first,))
    external = second / "three"
    external.hardlink_to(source)
    with pytest.raises(ValueError, match="outside a write root"):
        seatbelt._scan_write_roots((first, second))
    external.unlink()
    monkeypatch.setattr(seatbelt, "_SCAN_ENTRIES", 1)
    with pytest.raises(ValueError, match="scan limit"):
        seatbelt._scan_write_roots((first,))
    monkeypatch.setattr(seatbelt, "_SCAN_SECONDS", 0)
    with pytest.raises(ValueError, match="scan limit"):
        seatbelt._scan_write_roots((first,))


def test_unavailable_backend_never_runs_command(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    directory = root / "records"
    tree = root / "tree"
    tree.mkdir()
    sentinel = tree / "sentinel"
    request = sandbox.ExecRequest(("/bin/sh", "-c", 'touch "$1"', "test", str(sentinel)),
                                  tree, sandbox.ExecPolicy(write_roots=(tree,)), uuid.uuid4().hex, directory)
    monkeypatch.setattr(sandbox, "_backend", lambda: None)
    result = sandbox.run(request)
    assert result.status == "blocked" and result.exit_code is None
    assert result.policy_hash == sandbox.policy_hash(sandbox.validate_policy(request.policy))
    assert not sentinel.exists()
    assert not directory.exists()
    monkeypatch.setattr(sandbox, "_backend", lambda: seatbelt)
    monkeypatch.setattr(seatbelt, "available", lambda: False)
    assert sandbox.run(request).status == "blocked"
    assert not sentinel.exists()
    assert not directory.exists()


def test_cleanup_rejects_a_reused_pid_and_remembers_scan_failure(tmp_path, monkeypatch):
    markers = tmp_path / "allow", tmp_path / "deny"
    starts = iter(("original", "reused"))
    sent = []
    monkeypatch.setattr(quarantine, "process_start", lambda pid: next(starts))
    monkeypatch.setattr(seatbelt, "_marker_pair", lambda pid, paths: (0, 1))
    monkeypatch.setattr(seatbelt.os, "kill", lambda *args: sent.append(args))
    with pytest.raises(OSError, match="doubtful identity"):
        seatbelt._signal(123, "original", 15, markers)
    assert sent == []
    scans = iter((None, {}, {}))

    def scan(paths, deadline):
        result = next(scans)
        if result is None:
            raise OSError("injected scan failure")
        return result

    monkeypatch.setattr(seatbelt, "_scan", scan)
    assert seatbelt._cleanup(SimpleNamespace(poll=lambda: 0), markers, True) == "injected scan failure"


def test_quarantine_states_and_scopes(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    state, tree = root / "records", root / "worktree"
    record = quarantine.begin(state, tree, "one", _DIGEST)
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    assert stat.S_IMODE(record.path.stat().st_mode) == 0o600
    assert quarantine.check(state, tree / "child") == [record]
    assert quarantine.check(state, root) == [record]
    assert quarantine.check(state, root / "unrelated") == []
    with pytest.raises(ValueError, match="active"):
        quarantine.begin(state, tree, "two", _DIGEST)
    quarantine.finish(record)
    assert quarantine.check(state, tree) == []
    assert json.loads(record.path.read_text())["state"] == "clean"
    record = quarantine.begin(state, tree, "two", _DIGEST)
    monkeypatch.setattr(quarantine, "process_start", lambda pid: None)
    crashed, = quarantine.check(state, tree)
    assert crashed.state == "quarantined"
    quarantine.release(crashed, "owner terminated and worktree inspected")
    assert quarantine.check(state, tree) == []
    assert json.loads(record.path.read_text())["state"] == "released"


def test_quarantine_failures_are_durable_and_malformed_records_block_globally(tmp_path):
    root = tmp_path.resolve()
    state, tree = root / "records", root / "worktree"
    record = quarantine.begin(state, tree, "one", _DIGEST)
    quarantine.finish(record, reason="scan failed")
    blocked, = quarantine.check(state, tree)
    assert blocked.state == "quarantined" and blocked.reason == "scan failed"
    with pytest.raises(ValueError, match="note"):
        quarantine.release(blocked, "")
    bad = state / "bad.json"
    bad.write_text("{")
    bad.chmod(0o600)
    malformed, = quarantine.check(state, root / "unrelated")
    assert malformed.state == "quarantined" and malformed.worktree is None
    quarantine.release(malformed, "inspected invalid record")
    assert quarantine.check(state, root / "unrelated") == []


def test_quarantine_atomic_replace_and_fsync(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    state = root / "records"
    record = quarantine.begin(state, root / "tree", "one", _DIGEST)
    original = record.path.read_bytes()
    replace_file, fsync = os.replace, os.fsync
    steps = []

    def record_fsync(fd):
        steps.append("directory fsync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file fsync")
        return fsync(fd)

    def fail_replace(source, target):
        assert record.path.read_bytes() == original
        assert json.loads(Path(source).read_bytes())["state"] == "clean"
        raise OSError("injected rename failure")

    monkeypatch.setattr(quarantine.os, "replace", fail_replace)
    monkeypatch.setattr(quarantine.os, "fsync", record_fsync)
    with pytest.raises(OSError, match="injected"):
        quarantine.finish(record)
    assert record.path.read_bytes() == original
    assert sorted(path.name for path in state.iterdir()) == [".lock", "one.json"]

    def record_replace(source, target):
        steps.append("replace")
        return replace_file(source, target)

    steps.clear()
    monkeypatch.setattr(quarantine.os, "replace", record_replace)
    quarantine.finish(record)
    assert steps == ["file fsync", "replace", "directory fsync"]
    assert quarantine.check(state, root / "tree") == []


def test_existing_harness_modules_do_not_import_sandbox_core():
    package = Path(__file__).resolve().parents[1] / "src" / "agent_harness"
    new = {"sandbox", "seatbelt", "quarantine"}
    for file in package.rglob("*.py"):
        if file.parent == package / "core" and file.stem in new:
            continue
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = {part for alias in node.names for part in alias.name.split(".")}
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.update(node.module.split("."))
                assert not names & new, f"{file} imports sandbox core: {names & new}"
