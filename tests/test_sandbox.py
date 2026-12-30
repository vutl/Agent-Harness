import ast
import errno
import fcntl
import json
import os
import signal
import stat
import sys
import threading
import time
import uuid
from contextlib import contextmanager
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


def test_hidden_roots_grant_nothing_and_leave_the_markers_out(tmp_path):
    root = tmp_path.resolve()
    tree, records = root / "tree", root / "records"
    tree.mkdir()
    markers = records / "allow", records / "deny"
    policy = sandbox.ExecPolicy(write_roots=(tree,), deny_roots=(root / "secret",))
    plain = seatbelt.render_profile(policy, markers).splitlines()
    hidden = replace(policy, hidden_roots=(root,))
    lines = seatbelt.render_profile(hidden, markers).splitlines()
    rule = (f"(deny file-read* (require-all (subpath {json.dumps(str(root))}) "
            f"(require-not (subpath {json.dumps(str(records))}))) (with errno ENOENT))")
    assert lines == [*plain[:2], rule, *plain[2:]] and plain[1] == "(deny default)"
    assert sandbox.policy_hash(hidden) != sandbox.policy_hash(policy)
    with pytest.raises(FileNotFoundError):
        sandbox.validate_policy(replace(policy, hidden_roots=(root / "missing",)))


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
        '(deny sysctl-read (sysctl-name-prefix "kern.proc"))'
    )
    assert lines.index("(deny process-info*)") < lines.index("(allow process-info* (target self))")
    assert [line for line in lines if "allow signal" in line] == ["(allow signal (target same-sandbox))"]
    assert "(deny mach*)" in lines
    assert not any("allow network" in line for line in lines)
    with pytest.raises(ValueError, match="network"):
        seatbelt.render_profile(replace(policy, network="allow"), markers)
    assert f'(allow file-read-data (literal "{markers[0]}"))' in lines
    assert not any(f'"{markers[1]}"' in line for line in lines)
    assert lines[-1] == '(deny file-read* file-write* file-map-executable (subpath "/usr/share/ungranted"))'


@pytest.mark.parametrize(("cap", "expected"), [(0, b""), (1, b"a"), (5, b"abcij"), (10, b"abcdefghij"),
                                               (20, b"abcdefghij")])
def test_capture_counts_and_keeps_head_and_tail(cap, expected):
    capture = seatbelt._Output(cap)
    for chunk in (b"a", b"bcdefgh", b"ij"):
        capture.add(chunk)
    assert capture.result() == {"output": expected, "bytes_seen": 10, "truncated": cap < 10}


def test_capture_is_blocked_when_a_pipe_stays_open(monkeypatch):
    monkeypatch.setattr(seatbelt, "_OUTPUT_SECONDS", 0.05)
    capture = seatbelt._Output(100)
    received = threading.Event()
    add = capture.add

    def receive(chunk):
        add(chunk)
        received.set()

    monkeypatch.setattr(capture, "add", receive)
    read_fd, write_fd = os.pipe()
    try:
        try:
            capture.start(read_fd)
        finally:
            os.close(read_fd)
        os.write(write_fd, b"control")
        assert received.wait(1)
        result = capture.finish(sandbox.ExecResult("completed", exit_code=0))
        assert result.status == "blocked" and result.truncated and "EOF" in result.reason, result
        assert result.output == b"control" and result.bytes_seen == 7
    finally:
        os.close(write_fd)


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


def test_hard_link_scan_counts_special_files(tmp_path):
    root = tmp_path.resolve()
    tree = root / "tree"
    tree.mkdir()
    fifo = tree / "fifo"
    os.mkfifo(fifo)
    (tree / "internal").hardlink_to(fifo)
    seatbelt._scan_write_roots((tree,))
    (root / "external").hardlink_to(fifo)
    with pytest.raises(ValueError, match="outside a write root"):
        seatbelt._scan_write_roots((tree,))


@pytest.mark.parametrize("asset", ["invoked", "middle", "directory", "resolved", "prefix", "runtime", "package"])
def test_write_root_cannot_overlap_launcher_assets(tmp_path, monkeypatch, asset):
    root = tmp_path.resolve()
    tree = root / "tree"
    tree.mkdir()
    path = tree / "protected"
    write_root = tree
    monkeypatch.setattr(seatbelt, "available", lambda: True)
    monkeypatch.setattr(seatbelt, "_runtime", lambda: ())
    if asset == "invoked":
        path.symlink_to(seatbelt._PYTHON)
        monkeypatch.setattr(seatbelt, "_INVOKED_PYTHON", path)
    elif asset == "middle":
        path.symlink_to(seatbelt._PYTHON)
        entry = root / "python"
        entry.symlink_to(Path("tree") / path.name)
        monkeypatch.setattr(seatbelt, "_INVOKED_PYTHON", entry)
    elif asset == "directory":
        path.symlink_to(seatbelt._PYTHON.parent, target_is_directory=True)
        monkeypatch.setattr(seatbelt, "_INVOKED_PYTHON", path / seatbelt._PYTHON.name)
    elif asset == "resolved":
        monkeypatch.setattr(seatbelt, "_PYTHON", path)
    elif asset == "prefix":
        monkeypatch.setattr(sys, "prefix", str(path))
    elif asset == "runtime":
        monkeypatch.setattr(seatbelt, "_runtime", lambda: (path,))
        write_root = path / "child"
        write_root.mkdir(parents=True)
    else:
        monkeypatch.setattr(seatbelt, "_PACKAGE", path)
    request = sandbox.ExecRequest(("/usr/bin/false",), tree, sandbox.ExecPolicy(write_roots=(write_root,)),
                                  "one", root / "records")
    result = seatbelt.run(request)
    assert result.status == "blocked" and "trusted launcher" in result.reason, result
    assert not request.record_directory.exists()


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
    version = 1
    sent = []
    monkeypatch.setattr(quarantine, "_darwin_identity", lambda pid, ended=False: quarantine.Identity(77, 5, version, 4))
    monkeypatch.setattr(quarantine, "_darwin_exited", lambda pid: False)
    monkeypatch.setattr(seatbelt, "_own_pids", lambda: [123])

    def marker_pair(pid, paths):
        nonlocal version
        version = 2  # The process generation changes after the marker observation.
        return 0, 1

    def audit_signal(token, sig):
        assert token[5] == 123 and token[7] == 1
        if token[7] != version:
            return errno.ESRCH
        sent.append((token[5], sig))
        return 0

    monkeypatch.setattr(seatbelt, "_marker_pair", marker_pair)
    monkeypatch.setattr(seatbelt, "_audit_signal", lambda: audit_signal)
    hunt = seatbelt._Hunt(markers, None)
    assert not hunt.scan(time.monotonic() + 60)
    assert sent == [] and hunt.ours == hunt.others == set()
    scans = iter((None, True, True))

    def scan(hunt, deadline):
        result = next(scans)
        if result is None:
            raise OSError("injected scan failure")
        return result

    monkeypatch.setattr(seatbelt._Hunt, "scan", scan)
    child = seatbelt._Child(SimpleNamespace(pid=123, returncode=0))
    assert seatbelt._cleanup(child, markers, 1000) == "injected scan failure"


class Processes:
    """Made-up processes by PID: number, number of the parent, generation, and generation of the creator."""

    launched = quarantine.Identity(100, 10, 1000, 20)

    def __init__(self, monkeypatch, tmp_path, launched=launched):
        self.table, self.pairs, self.killed, self.asked = {}, {}, [], []
        self.exiting, self.zombies = set(), set()
        self.hunt = seatbelt._Hunt((tmp_path / "allow", tmp_path / "deny"), launched)
        monkeypatch.setattr(seatbelt, "_own_pids", lambda: sorted(self.table, reverse=True))
        monkeypatch.setattr(seatbelt, "_marker_pair", self.marker_pair)
        monkeypatch.setattr(seatbelt, "_signal_generation", self.signal)
        monkeypatch.setattr(quarantine, "_darwin_identity", self.identity)
        monkeypatch.setattr(quarantine, "_darwin_exited", self.zombies.__contains__)

    def identity(self, pid, *, ended=False):
        if self.table[pid] is None or not ended and pid in self.exiting | self.zombies:
            return None
        return quarantine.Identity(*self.table[pid])

    def marker_pair(self, pid, markers):
        self.asked.append(pid)
        return self.pairs[pid].pop(0) if isinstance(self.pairs[pid], list) else self.pairs[pid]

    def signal(self, pid, generation, sig):
        assert sig == signal.SIGKILL
        if pid in self.exiting | self.zombies or self.table[pid][2] != generation:
            return False
        self.killed.append(pid)
        return True

    def scan(self):
        """Whether nothing is left, what was killed, and for which processes the markers were checked."""
        self.killed, self.asked = [], []
        return self.hunt.scan(time.monotonic() + 60), sorted(self.killed), self.asked


NOTHING_FOUND, NOTHING_LEFT = (False, [], []), (True, [], [])


def test_scan_goes_by_ancestry(tmp_path, monkeypatch):
    processes = Processes(monkeypatch, tmp_path)
    processes.table.update({
        1: (1, 0, 1, 0), 2: (10, 1, 20, 1),  # launchd and a program of the user
        3: (101, 10, 1001, 20), 4: (102, 101, 1002, 1001),  # what it started since, and a child of that
        5: (103, 100, 1003, 1000), 6: (104, 103, 1004, 1003), 7: (105, 104, 1005, 1004),  # three levels of the run
    })
    assert processes.scan() == (False, [5, 6, 7], [])
    for pid in (5, 6, 7):
        del processes.table[pid]
    processes.table[8] = (106, 105, 1006, 1005)  # born of a killed one
    assert processes.scan() == (False, [8], [])
    del processes.table[8]
    processes.table[4] = (107, 106, 1007, 1006)  # one of the run gets the PID of a program that was seen before
    assert processes.scan() == NOTHING_FOUND  # it leaves out known PIDs, so it proves nothing
    assert processes.scan() == (False, [4], [])
    del processes.table[4]
    assert processes.scan() == NOTHING_FOUND and processes.scan() == processes.scan() == NOTHING_LEFT


def test_scan_does_not_trust_the_parent_of_an_orphan(tmp_path, monkeypatch):
    """After an exec, an orphan has launchd as its parent. The generation of its creator still tells the truth."""
    processes = Processes(monkeypatch, tmp_path)
    processes.table.update({1: (1, 0, 1, 0), 2: (10, 1, 20, 1), 3: (101, 10, 1001, 20)})
    assert processes.scan() == NOTHING_LEFT
    processes.table.update({
        3: (101, 10, 1010, 20), 4: (102, 1, 1011, 1010), 5: (103, 1, 1012, 20),  # started by 3 after an exec, and by 2
        6: (104, 1, 1013, 1005), 7: (105, 104, 1014, 1013),  # of the run: its creator was never seen
        8: (106, 1, 1015, 1006),  # of the user, but nothing except the markers can tell
    })
    processes.pairs.update({6: (0, 1), 8: (0, 0)})
    assert processes.scan() == (False, [6, 7], [6, 6, 8])
    del processes.table[6], processes.table[7]
    assert processes.scan() == NOTHING_FOUND and processes.scan() == NOTHING_LEFT


def test_scan_does_not_wait_for_programs_of_the_user_that_exit_slowly(tmp_path, monkeypatch):
    processes = Processes(monkeypatch, tmp_path)
    processes.table.update({2: (10, 1, 20, 1), 3: (101, 10, 1001, 20), 4: (102, 101, 1002, 1001)})
    processes.exiting.update((3, 4))
    assert processes.scan() == processes.scan() == NOTHING_LEFT  # 4 is listed before its parent, but decided after it


@pytest.mark.parametrize("identity", ((103, 100, 1003, 1000), (104, 1, 1004, 1002)), ids=("child", "orphan"))
def test_scan_waits_until_a_process_of_the_run_has_ended_for_good(tmp_path, monkeypatch, identity):
    """While it is exiting, its threads can still finish system calls."""
    processes = Processes(monkeypatch, tmp_path)
    processes.table.update({2: (10, 1, 20, 1), 5: identity})
    processes.exiting.add(5)
    assert [processes.scan() for _ in range(5)] == [NOTHING_FOUND] * 5
    processes.zombies.add(5)
    assert [processes.scan() for _ in range(3)] == [NOTHING_FOUND, NOTHING_FOUND, NOTHING_LEFT]


def test_scan_asks_for_the_markers_when_nothing_else_is_known(tmp_path, monkeypatch):
    processes = Processes(monkeypatch, tmp_path, launched=None)
    processes.table.update({1: (110, 8, 1, 90), 2: (111, 9, 2, 90), 3: (112, 111, 3, 2), 4: (113, 7, 4, 90),
                            5: (114, 113, 5, 4)})
    # 1 confines itself between the two queries; 4 belongs to the run and 5 is its child
    processes.pairs.update({1: [(0, 1), (1, 1)], 2: (0, 0), 3: (0, 0), 4: (0, 1)})
    assert processes.scan() == (False, [4, 5], [1, 1, 2, 3, 4, 4])
    del processes.table[4], processes.table[5]
    assert processes.scan() == NOTHING_FOUND and processes.scan() == NOTHING_LEFT
    processes.table[6] = None  # vanished, or not ready yet: it may have a child that is not in the list
    assert processes.scan() == processes.scan() == NOTHING_FOUND
    processes.table[6], processes.pairs[6] = (116, 6, 7, 90), (1, 0)
    with pytest.raises(OSError, match="marker"):
        processes.scan()


@pytest.mark.parametrize(("passes", "fillers"), (
    ((True, False, True, True), ()),
    ((False, "wait", False, True, True), ("runs",)),
    ((False, "wait", False, "wait", False, "wait", False, "wait", True, True), ("fails", "ends", "runs")),
))
def test_cleanup_needs_two_empty_passes_and_leaves_no_room_for_a_storm(tmp_path, monkeypatch, passes, fillers):
    passes, outcomes, entered, left = iter(passes), iter(fillers), [], []

    def scan(hunt, deadline):
        if (result := next(passes)) == "wait":
            time.sleep(seatbelt._FILL_SECONDS)
            result = next(passes)
        return result

    @contextmanager
    def full(processes):
        assert processes == 1000
        if (outcome := next(outcomes)) == "fails":
            raise BlockingIOError
        entered.append(outcome)
        yield SimpleNamespace(poll=lambda: None if outcome == "runs" else 1)
        left.append(outcome)

    monkeypatch.setattr(seatbelt._Hunt, "scan", scan)
    monkeypatch.setattr(seatbelt, "_full", full)
    child = seatbelt._Child(SimpleNamespace(pid=123, returncode=0))
    assert seatbelt._cleanup(child, (tmp_path / "allow", tmp_path / "deny"), 1000) == ""
    assert next(passes, None) is next(outcomes, None) is None
    assert entered == left[::-1] == [outcome for outcome in fillers if outcome != "fails"]


def test_process_limits_leave_room_for_the_user(monkeypatch):
    soft = 2666
    monkeypatch.setattr(seatbelt.os, "getuid", lambda: 501)
    monkeypatch.setattr(seatbelt, "_own_pids", lambda: [1] * 400)
    monkeypatch.setattr(seatbelt.resource, "getrlimit", lambda kind: (soft, 4000))
    assert seatbelt._process_limits(512) == (912, 1488) and seatbelt._process_limits(1) == (401, 466)
    soft = 1333
    limit, full = seatbelt._process_limits(512)
    assert limit == 770 and full <= soft - seatbelt._PROCESS_RESERVE
    # Even when all processes of the run are gone, the user is above the limit of the run.
    assert full - (limit - 400) > limit
    soft = 700
    with pytest.raises(ValueError, match="too many processes"):
        seatbelt._process_limits(512)
    monkeypatch.setattr(seatbelt.os, "getuid", lambda: 0)
    with pytest.raises(ValueError, match="root"):
        seatbelt._process_limits(512)


def test_shortage_of_disk_and_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(seatbelt, "_memory_pressure", lambda: 2)
    policy = sandbox.ExecPolicy(write_roots=(tmp_path,))
    assert seatbelt._shortage(policy) == ""
    full = replace(policy, rlimits=sandbox.RLimits(free_space=1 << 62))
    assert "is free on the volume" in seatbelt._shortage(full)
    monkeypatch.setattr(seatbelt, "_memory_pressure", lambda: 4)
    assert "short of memory" in seatbelt._shortage(policy)


@pytest.mark.parametrize("limits", ({"processes": 0}, {"processes": None}, {"free_space": -1}, {"free_space": True}))
def test_wrong_limits_are_refused(limits):
    with pytest.raises(ValueError, match="limits|free space"):
        sandbox.validate_policy(sandbox.ExecPolicy(rlimits=sandbox.RLimits(**limits)))


def test_long_chain_of_links_is_refused(tmp_path):
    root = tmp_path.resolve()
    (root / "0").mkdir()
    for number in range(1, 3001):
        (root / str(number)).symlink_to(str(number - 1))
    assert sandbox.real_path(root / "20") == root / "0"
    for missing in (False, True):
        with pytest.raises((OSError, ValueError)):
            sandbox.real_path(root / "3000", missing=missing)
    with pytest.raises((OSError, ValueError)):
        quarantine.check(root / "none", root / "3000")


def test_only_a_passed_self_test_is_remembered(monkeypatch):
    results = iter(("a full host", "", None))
    monkeypatch.setattr(seatbelt.sys, "platform", "darwin")
    monkeypatch.setattr(seatbelt.os, "access", lambda path, mode: True)
    monkeypatch.setattr(seatbelt, "_sandbox_api", lambda: (lambda *args: 0, 0))
    monkeypatch.setattr(seatbelt, "_audit_signal", lambda: None)
    monkeypatch.setattr(seatbelt, "_SELF_TEST_FAILURE", None)
    monkeypatch.setattr(seatbelt, "_self_test", lambda: next(results))
    assert not seatbelt.available() and seatbelt._SELF_TEST_FAILURE == "a full host"
    assert seatbelt.available() and seatbelt.available()
    assert next(results, "called again") is None


def test_callers_that_wait_for_a_self_test_share_its_failure(monkeypatch):
    waiting, calls = threading.Barrier(2), []

    def self_test():
        calls.append(1)
        waiting.wait(10)
        time.sleep(0.2)  # the second caller reaches the lock
        return "a slow host"

    monkeypatch.setattr(seatbelt.sys, "platform", "darwin")
    monkeypatch.setattr(seatbelt.os, "access", lambda path, mode: True)
    monkeypatch.setattr(seatbelt, "_sandbox_api", lambda: (lambda *args: 0, 0))
    monkeypatch.setattr(seatbelt, "_audit_signal", lambda: None)
    monkeypatch.setattr(seatbelt, "_SELF_TEST_FAILURE", None)
    monkeypatch.setattr(seatbelt, "_self_test", self_test)
    first = threading.Thread(target=seatbelt.available)
    first.start()
    waiting.wait(10)
    assert not seatbelt.available()
    first.join(10)
    assert calls == [1]


def test_quarantine_states_and_scopes(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    state, tree = root / "records", root / "worktree"
    tree.mkdir()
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


def test_admission_prunes_clean_records_only(tmp_path):
    state = tmp_path / "records"
    trees = [tmp_path / name for name in ("a", "b", "c")]
    for tree in trees:
        tree.mkdir()
    for tree, name, reason in zip(trees, ("clean", "dirty", "released"), ("", "survivor", "survivor"), strict=True):
        quarantine.finish(quarantine.begin(state, tree, name, _DIGEST), reason=reason)
    record, = quarantine.check(state, trees[2])
    quarantine.release(record, "checked")
    (tmp_path / "d").mkdir()
    quarantine.begin(state, tmp_path / "d", "new", _DIGEST)
    assert sorted(path.stem for path in state.glob("*.json")) == ["dirty", "new", "released"]
    assert [record.state for record in quarantine.check(state, trees[1])] == ["quarantined"]


def test_record_deleted_after_the_listing_blocks_nothing(tmp_path, monkeypatch):
    state, tree = tmp_path / "records", tmp_path / "tree"
    tree.mkdir()
    quarantine.finish(quarantine.begin(state, tree, "one", _DIGEST))
    read = quarantine._read

    def prune_first(path):
        path.unlink(missing_ok=True)
        return read(path)

    monkeypatch.setattr(quarantine, "_read", prune_first)
    assert quarantine.check(state, tree) == []


def test_record_that_cannot_be_looked_up_still_blocks(tmp_path, monkeypatch):
    state, tree = tmp_path / "records", tmp_path / "tree"
    tree.mkdir()
    record = quarantine.begin(state, tree, "one", _DIGEST)
    quarantine.finish(record, reason="survivor")
    real_open, lstat = os.open, os.lstat

    def broken_open(path, *args, **kwargs):
        if path == record.path:
            raise OSError(errno.EIO, "injected")
        return real_open(path, *args, **kwargs)

    def broken_lstat(path, **kwargs):
        if path == record.path:
            raise OSError(errno.EIO, "injected")
        return lstat(path, **kwargs)

    monkeypatch.setattr(quarantine.os, "open", broken_open)
    monkeypatch.setattr(quarantine.os, "lstat", broken_lstat)
    blocked, = quarantine.check(state, tree)
    assert blocked.state == "quarantined" and blocked.scope is None
    with pytest.raises(ValueError, match="quarantined"):
        quarantine.begin(state, tree, "two", _DIGEST)


def test_link_in_place_of_a_worktree_neither_hides_nor_misplaces_a_record(tmp_path):
    root = tmp_path.resolve()
    state, tree, other = root / "records", root / "tree", root / "other"
    for path in (tree, other):
        path.mkdir()
    record = quarantine.begin(state, tree, "one", _DIGEST)
    tree.rename(root / "moved")
    tree.symlink_to(other)
    assert quarantine.check(state, tree) == [record]
    with pytest.raises(ValueError, match="active"):
        quarantine.begin(state, tree, "two", _DIGEST)
    quarantine.finish(record)
    for worktree, roots in ((tree, ()), (other, (tree,))):
        with pytest.raises(ValueError, match="symlink"):
            quarantine.begin(state, worktree, "two", _DIGEST, write_roots=roots)
    assert not (state / "two.json").exists() and quarantine.check(state, other) == []


def test_quarantine_failures_are_durable_and_malformed_records_block_globally(tmp_path):
    root = tmp_path.resolve()
    state, tree = root / "records", root / "worktree"
    tree.mkdir()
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
    tree = root / "tree"
    tree.mkdir()
    record = quarantine.begin(state, tree, "one", _DIGEST)
    original = record.path.read_bytes()
    replace_file, fsync = os.replace, os.fsync
    steps = []

    def record_fsync(fd):
        steps.append("directory fsync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file fsync")
        return fsync(fd)

    def fail_replace(source, target):
        if json.loads(Path(source).read_bytes())["state"] == "quarantined":
            return replace_file(source, target)
        assert record.path.read_bytes() == original
        assert json.loads(Path(source).read_bytes())["state"] == "clean"
        raise OSError("injected rename failure")

    monkeypatch.setattr(quarantine.os, "replace", fail_replace)
    monkeypatch.setattr(quarantine.os, "fsync", record_fsync)
    with pytest.raises(OSError, match="injected"):
        quarantine.finish(record)
    assert json.loads(record.path.read_bytes())["state"] == "quarantined"
    assert sorted(path.name for path in state.iterdir()) == [".lock", "one.json"]

    def record_replace(source, target):
        steps.append("replace")
        return replace_file(source, target)

    monkeypatch.setattr(quarantine.os, "replace", record_replace)
    blocked, = quarantine.check(state, tree)
    quarantine.release(blocked, "reviewed after injected rename failure")
    clean = quarantine.begin(state, tree, "two", _DIGEST)
    steps.clear()
    quarantine.finish(clean)
    assert steps == ["file fsync", "replace", "directory fsync"]
    assert quarantine.check(state, root / "tree") == []


def test_failed_admission_leaves_no_record(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    state, tree = root / "records", root / "tree"
    tree.mkdir()
    sync_directory = quarantine._sync_directory

    def fail_after_rename(path):
        if (state / "one.json").exists():
            raise OSError("injected directory sync failure")
        sync_directory(path)

    monkeypatch.setattr(quarantine, "_sync_directory", fail_after_rename)
    with pytest.raises(OSError, match="injected"):
        quarantine.begin(state, tree, "one", _DIGEST)
    assert quarantine.check(state, tree) == []
    monkeypatch.setattr(quarantine, "_sync_directory", sync_directory)
    assert quarantine.check(state, tree) == [] and quarantine.begin(state, tree, "one", _DIGEST).state == "running"


def test_lost_child_is_never_waited_for_or_signalled(monkeypatch):
    def no_child(pid, options):
        raise ChildProcessError

    monkeypatch.setattr(seatbelt.os, "waitpid", no_child)
    monkeypatch.setattr(quarantine, "_darwin_idversion", lambda pid: 7)  # a successor under the same PID
    monkeypatch.setattr(seatbelt, "_signal_generation", lambda *args: pytest.fail("signalled a successor"))
    process = SimpleNamespace(pid=123, returncode=None)
    child = seatbelt._Child(process)
    child.signal(15)
    assert child.status_lost and process.returncode is not None


def test_quarantine_covers_scratch_roots_and_moved_tree(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    state, tree, first, second, other = (root / name for name in ("records", "tree", "a", "b", "other"))
    for path in (tree, first, second, other):
        path.mkdir()
    record = quarantine.begin(state, tree, "one", _DIGEST, write_roots=(first, second))
    with pytest.raises(ValueError, match="active"):
        quarantine.begin(state, other, "two", _DIGEST, write_roots=(second,))
    assert quarantine.check(state, other, write_roots=(second,)) == [record]
    monkeypatch.setattr(quarantine, "process_start", lambda pid: None)
    for path in (first, second):
        crashed, = quarantine.check(state, path)
        assert crashed.state == "quarantined"
    moved = root / "moved"
    tree.rename(moved)
    assert quarantine.check(state, moved) == [crashed]
    assert quarantine.check(state, moved / "child") == [crashed]


def test_quarantine_recovers_from_directory_sync_failure_after_clean_rename(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    tree = root / "tree"
    tree.mkdir()
    state = root / "records"
    record = quarantine.begin(state, tree, "one", _DIGEST)
    sync_directory = quarantine._sync_directory

    def fail_after_clean(path):
        if json.loads(record.path.read_bytes())["state"] == "clean":
            raise OSError("injected directory sync failure")
        sync_directory(path)

    monkeypatch.setattr(quarantine, "_sync_directory", fail_after_clean)
    with pytest.raises(OSError, match="directory sync failure"):
        quarantine.finish(record)
    blocked, = quarantine.check(state, tree)
    assert blocked.state == "quarantined"


@pytest.mark.parametrize("error", [errno.ENOTSUP, errno.EINVAL, errno.ENOTTY, errno.EIO])
def test_full_fsync_propagates_io_failure(monkeypatch, error):
    syncs = []
    monkeypatch.setattr(quarantine.sys, "platform", "darwin")
    monkeypatch.setattr(fcntl, "F_FULLFSYNC", 51, raising=False)
    monkeypatch.setattr(os, "fsync", syncs.append)

    def full_sync(fd, operation):
        assert syncs == [fd] and operation == fcntl.F_FULLFSYNC
        raise OSError(error, os.strerror(error))

    monkeypatch.setattr(fcntl, "fcntl", full_sync)
    if error == errno.EIO:
        with pytest.raises(OSError) as failure:
            quarantine._sync(3)
        assert failure.value.errno == error
    else:
        quarantine._sync(3)


@pytest.mark.parametrize("when", ["admission", "finish"])
def test_record_lock_timeout_is_bounded(tmp_path, monkeypatch, when):
    root = tmp_path.resolve()
    state, tree = root / "records", root / "tree"
    state.mkdir(mode=0o700)
    tree.mkdir()
    request = sandbox.ExecRequest(("/usr/bin/false",), tree, sandbox.ExecPolicy(write_roots=(tree,)),
                                  "one", state)
    monkeypatch.setattr(seatbelt, "available", lambda: True)
    monkeypatch.setattr(seatbelt, "_launch", lambda *args: pytest.fail("command must not run"))
    monkeypatch.setattr(quarantine, "_LOCK_SECONDS", 0.05)
    fd = os.open(state / ".lock", os.O_RDWR | os.O_CREAT, 0o600)

    def stop_before_launch(roots):
        assert when == "finish"
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise ValueError("injected write scan failure")

    monkeypatch.setattr(seatbelt, "_scan_write_roots", stop_before_launch)
    try:
        if when == "admission":
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = seatbelt.run(request)
        assert result.status == "blocked" and result.exit_code is None and "lock" in result.reason, result
        if when == "admission":
            assert not result.quarantined and not list(state.glob("*.json"))
        else:
            assert result.quarantined
            assert json.loads((state / "one.json").read_bytes())["state"] == "running"
    finally:
        os.close(fd)


@pytest.mark.parametrize(("hard", "requested", "expected"), ((512, 400, 400), (256, 400, 256), (-1, 400, 400)))
def test_launcher_resource_limit_uses_requested_and_hard_not_soft(hard, requested, expected):
    limits = []
    resource = SimpleNamespace(
        RLIMIT_NOFILE=8, RLIM_INFINITY=-1, getrlimit=lambda kind: (128, hard),
        setrlimit=lambda kind, value: limits.append((kind, value)),
    )
    tree = ast.parse(seatbelt._LAUNCHER)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "limit")
    scope = {"resource": resource}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<sandbox limit>", "exec"), scope)
    scope["limit"]("RLIMIT_NOFILE", str(requested))
    assert limits == [(resource.RLIMIT_NOFILE, (expected, expected))]


def test_existing_harness_modules_do_not_import_sandbox_core_or_testbox():
    package = Path(__file__).resolve().parents[1] / "src" / "agent_harness"
    core = {"sandbox", "seatbelt", "quarantine"}
    wired = {"cli.py": {"sandbox", "quarantine", "testbox"}, "pipeline.py": {"sandbox", "testbox"},
             "gitops.py": {"testbox"}, "jobs.py": {"quarantine"}, "supervisor.py": {"quarantine"},
             "workershell.py": {"sandbox", "testbox"}}
    for file in package.rglob("*.py"):
        forbidden = {"testbox"}
        if file != package / "testbox.py" and not (file.parent == package / "core" and file.stem in core):
            forbidden.update(core)
        if file.parent == package:
            forbidden -= wired.get(file.name, set())
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = {part for alias in node.names for part in alias.name.split(".")}
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.update(node.module.split("."))
                assert not names & forbidden, f"{file} imports an unwired sandbox module: {names & forbidden}"
