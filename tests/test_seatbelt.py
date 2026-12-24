"""Real Seatbelt probes. Every denial has a live or successful host control."""

import ctypes
import errno
import fcntl
import mmap
import os
import plistlib
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from agent_harness.core import quarantine, sandbox, seatbelt

pytestmark = [
    pytest.mark.seatbelt,
    pytest.mark.skipif(sys.platform != "darwin", reason="real Seatbelt probes require Darwin"),
]
_PYTHON = str(Path(sys.executable).resolve())
_SOURCE = Path(__file__).resolve().parents[1] / "src"

_DENIAL = """\
import errno

def denied(operation, *errors):
    try:
        operation()
    except OSError as error:
        assert error.errno in (errors or (errno.EACCES, errno.EPERM)), error
    else:
        raise AssertionError("unexpected permission")
"""


@dataclass(frozen=True)
class World:
    tree: Path
    outside: Path
    readonly: Path
    records: Path

    def request(self, argv, **policy):
        fields = {"write_roots": (self.tree,), "read_roots": (self.readonly,), "timeout": 10, **policy}
        return sandbox.ExecRequest(tuple(map(str, argv)), self.tree, sandbox.ExecPolicy(**fields),
                                   uuid.uuid4().hex, self.records)

    def python(self, source, *args, **policy):
        return self.request((_PYTHON, "-I", "-S", "-c", source, *args), **policy)

    def probe(self, source, *args, **policy):
        return completed(sandbox.run(self.python(source, *args, **policy)))


@pytest.fixture
def world(tmp_path):
    root = tmp_path.resolve()
    tree, outside, readonly = (root / name for name in ("tree", "outside", "readonly"))
    for path in (tree, outside, readonly):
        path.mkdir()
    return World(tree, outside, readonly, root / "records")


def completed(result, code=0):
    assert result.status == "completed" and result.exit_code == code, result
    assert not result.quarantined, result
    return result.output


def host(*argv, check=True, **kwargs):
    return subprocess.run(list(map(str, argv)), check=check, capture_output=True, timeout=10, **kwargs)


def kill_left_over(world, pid):
    version = quarantine._darwin_idversion(pid)
    if version is not None and any(seatbelt._marker_pair(pid, (directory / "allow", directory / "deny")) == (0, 1)
                                   for directory in world.records.glob(".markers-*")):
        seatbelt._signal_generation(pid, version, signal.SIGKILL)


def eventually(predicate, seconds=5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.025)
    return False


def test_self_test_passes_unconfined():
    if not seatbelt.available():
        pytest.fail(f"self-test: {seatbelt._SELF_TEST_FAILURE!r}")


def test_profile_controls_file_access_and_read_only_link_targets(world):
    inside, outside, readonly = world.tree / "inside", world.outside / "outside", world.readonly / "read"
    for path in (inside, outside, readonly):
        path.write_bytes(b"control")
        assert path.read_bytes() == b"control"
    alias = world.tree / "alias"
    alias.symlink_to(outside)
    assert alias.read_bytes() == b"control"
    with (world.outside / "write-control").open("wb") as file:
        assert file.write(b"control") == 7
    assert world.probe(_DENIAL + """\
import os
import sys
from pathlib import Path

inside, outside, readonly, alias = map(Path, sys.argv[1:])
assert inside.read_bytes() == readonly.read_bytes() == b"control"
inside.write_bytes(b"changed")
assert inside.read_bytes() == b"changed"
inside.with_name("fresh").write_bytes(b"new file")
os.link(inside, inside.with_name("permitted-link"))
assert inside.samefile(inside.with_name("permitted-link"))
assert os.readlink(alias) == str(outside)
for path in (outside, alias):
    denied(path.read_bytes)
    denied(lambda: path.write_bytes(b"unexpected"))
for path in (outside, readonly):
    denied(lambda: os.link(path, inside.with_name("forbidden-link")))
denied(lambda: outside.with_name("new").write_bytes(b"unexpected"))
print("file probe ran")
""", inside, outside, readonly, alias) == b"file probe ran\n"
    assert outside.read_bytes() == readonly.read_bytes() == b"control"
    assert not (world.outside / "new").exists()
    assert not (world.tree / "forbidden-link").exists()


def test_real_profile_quoting_and_deny_override(world):
    quoted = world.readonly / 'name") (allow default) (literal "\\suffix'
    quoted.mkdir()
    control, private = quoted / "control", quoted / "Private"
    control.write_bytes(b"control")
    private.write_bytes(b"private")
    assert private.read_bytes() == b"private"
    case_variant = private.with_name("PRIVATE")
    # Case-sensitive volumes have no alternate spelling. Probe the real vnode on either volume.
    deny = case_variant if case_variant.exists() else private
    world.probe(_DENIAL + """\
import sys
from pathlib import Path
control, private = map(Path, sys.argv[1:])
assert control.read_bytes() == b"control"
denied(private.read_bytes)
""", control, private, read_roots=(quoted,), deny_roots=(deny,))


def test_hidden_root_looks_absent_and_keeps_the_marker_check(world, monkeypatch):
    inside, outside, readonly = world.tree / "inside", world.outside / "outside", world.readonly / "read"
    denied = world.outside / "denied"
    for path in (inside, outside, readonly, denied):
        path.write_bytes(b"control")
        assert path.read_bytes() == b"control"
    policy = {"hidden_roots": (world.tree.parent,), "deny_roots": (denied,)}
    source = _DENIAL + """\
import os
import sys
from pathlib import Path

inside, outside, readonly, forbidden = map(Path, sys.argv[1:])
assert inside.read_bytes() == readonly.read_bytes() == b"control"
inside.write_bytes(b"changed")
assert Path.cwd() == inside.parent and os.listdir(readonly.parent) == ["read"]
for operation in (outside.read_bytes, outside.stat, lambda: os.listdir(outside.parent.parent)):
    denied(operation, errno.ENOENT)
assert not outside.is_file()
denied(forbidden.read_bytes)
for path in (outside, outside.with_name("new"), readonly, forbidden):
    denied(lambda: path.write_bytes(b"unexpected"))
print("hidden probe ran")
"""
    arguments = inside, outside, readonly, denied
    assert world.probe(source, *arguments, **policy) == b"hidden probe ran\n"
    assert outside.read_bytes() == readonly.read_bytes() == denied.read_bytes() == b"control"
    assert not outside.with_name("new").exists()
    render = seatbelt.render_profile
    monkeypatch.setattr(seatbelt, "render_profile", lambda *args: render(*args).replace(
        "(deny default)", "(allow default)", 1,
    ))
    inside.write_bytes(b"control")
    result = sandbox.run(world.python(source, *arguments, **policy))
    assert result.status == "blocked" and "sandbox marker check failed" in result.reason, result
    assert inside.read_bytes() == b"control"


def test_preexisting_external_hard_link_blocks_before_command(world):
    sentinel, external, link = world.tree / "ran", world.outside / "secret", world.tree / "link"
    external.write_bytes(b"private")
    script = """\
import sys
from pathlib import Path
sentinel, link = map(Path, sys.argv[1:])
sentinel.touch()
link.write_bytes(b"changed")
"""
    link.write_bytes(b"internal")
    completed(sandbox.run(world.python(script, sentinel, link)))
    assert sentinel.exists() and link.read_bytes() == b"changed"
    sentinel.unlink()
    link.unlink()
    link.hardlink_to(external)
    assert link.samefile(external)
    result = sandbox.run(world.python(script, sentinel, link))
    assert result.status == "blocked" and result.exit_code is None and str(link) in result.reason, result
    assert not sentinel.exists() and external.read_bytes() == b"private"


def test_shell_and_python_children_and_exact_environment(world):
    allowed, forbidden = world.tree / "allowed", world.outside / "forbidden"
    for path in allowed, forbidden:
        path.write_bytes(b"control\n")
        assert path.read_bytes() == b"control\n"
    python_probe = _DENIAL + """\
import sys
from pathlib import Path
allowed, forbidden = map(Path, sys.argv[1:])
assert allowed.read_bytes() == b"control\\n"
denied(forbidden.read_bytes)
print("python ran")
"""
    output = world.probe(r"""
import os
import subprocess
import sys

expected = {"LC_ALL": "C", "TEST_VALUE": '$(echo no) "quote"\nsecond line'}
assert dict(os.environ) == expected, dict(os.environ)
python, allowed, forbidden, python_probe = sys.argv[1:]
shell_probe = '''
IFS= read -r value < "$2" && [ "$value" = control ] || exit 1
if { IFS= read -r value < "$3"; } 2>/dev/null; then exit 1; fi
printf "%s" "$1"
'''
assert subprocess.check_output(["/bin/sh", "-c", shell_probe, "sh", "sh ran", allowed, forbidden]) == b"sh ran"
assert subprocess.check_output([python, "-I", "-S", "-c", python_probe, allowed, forbidden]) == b"python ran\n"
assert open("/dev/urandom", "rb").read(8)
with open("/dev/null", "wb") as null:
    assert null.write(b"control") == 7
print("children ran")
""", _PYTHON, allowed, forbidden, python_probe, env={"LC_ALL": "C", "TEST_VALUE": '$(echo no) "quote"\nsecond line'})
    assert output == b"children ran\n"


@pytest.mark.parametrize("tool", ["uv", "node", "git"])
def test_measured_tool_starts_in_profile(world, tool):
    installed = shutil.which(tool)
    assert installed, f"{tool} must be installed on the macOS CI runner"
    executable = Path(installed).resolve()
    grants = [executable]
    if executable.is_relative_to("/opt/homebrew"):
        grants.append(Path("/opt/homebrew"))
    if tool == "git" and executable == Path("/usr/bin/git"):
        grants.append(Path(os.fsdecode(host("/usr/bin/xcode-select", "-p").stdout.strip())))
    expected = host(executable, "--version").stdout
    assert expected
    output = completed(sandbox.run(world.request((executable, "--version"), read_roots=tuple(grants))))
    assert output == expected


@pytest.mark.parametrize("family", [socket.AF_INET, socket.AF_INET6, socket.AF_UNIX])
def test_sockets_denied_with_live_listeners(world, family, monkeypatch):
    with socket.socket(family) as listener:
        if family == socket.AF_UNIX:
            # sun_path holds 104 bytes, fewer than pytest's temporary paths. The profile's own
            # grants cover the tree, so the denial below is about the socket.
            monkeypatch.chdir(world.tree)
            listener.bind("socket")
        else:
            listener.bind(("127.0.0.1" if family == socket.AF_INET else "::1", 0))
        listener.listen()
        listener.settimeout(2)
        address = listener.getsockname()
        with socket.socket(family) as control:
            control.connect(address)
            with listener.accept()[0]:
                pass
        output = world.probe(_DENIAL + """\
import ast
import socket
import sys
def connect():
    with socket.socket(int(sys.argv[1])) as client:
        client.connect(ast.literal_eval(sys.argv[2]))
denied(connect)
print("connect probe ran")
""", int(family), repr(address))
        assert output == b"connect probe ran\n"


def test_localhost_port_rule_has_an_allowed_and_a_denied_port(world, monkeypatch):
    with socket.socket() as allowed, socket.socket() as denied:
        for listener in (allowed, denied):
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(2)
        allowed_port, denied_port = allowed.getsockname()[1], denied.getsockname()[1]
        with socket.create_connection(("127.0.0.1", denied_port), timeout=2), denied.accept()[0]:
            pass
        assert seatbelt.available()
        render = seatbelt.render_profile

        def with_port(*args):
            return render(*args) + f'(allow network-outbound (remote ip "localhost:{allowed_port}"))\n'

        monkeypatch.setattr(seatbelt, "render_profile", with_port)
        world.probe(_DENIAL + """\
import socket
import sys
allowed, forbidden = (("127.0.0.1", int(port)) for port in sys.argv[1:])
with socket.create_connection(allowed, timeout=2):
    pass
with socket.socket() as client:
    denied(lambda: client.connect(forbidden))
""", allowed_port, denied_port)
        with allowed.accept()[0]:
            pass


_SYSCTL = """\
import ctypes as c
import sys

call = c.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True).sysctl
call.argtypes = (c.POINTER(c.c_int), c.c_uint, c.c_void_p, c.POINTER(c.c_size_t), c.c_void_p, c.c_size_t)
call.restype = c.c_int
"""


_PROCARGS = _SYSCTL + """\
pid = int(sys.argv[1])
token = sys.argv[2].encode()
mib = (c.c_int * 3)(1, int(sys.argv[3]), pid)  # CTL_KERN, KERN_PROCARGS or KERN_PROCARGS2, own fixture PID
buf = c.create_string_buffer(1024 * 1024)
size = c.c_size_t(len(buf))
rc = call(mib, len(mib), buf, c.byref(size), None, 0)
print("token-visible" if rc == 0 and token in buf.raw[:size.value] else "token-hidden")
if rc == 0 and pid != __import__("os").getpid() and token not in buf.raw[:size.value]:
    raise AssertionError("fixture environment read succeeded without the expected control token")
"""


_PROC_ALL = _SYSCTL + """\
import errno
mib = (c.c_int * 3)(1, 14, 0)  # CTL_KERN, KERN_PROC, KERN_PROC_ALL
size = c.c_size_t()
rc = call(mib, len(mib), None, c.byref(size), None, 0)
if rc == 0:
    data = c.create_string_buffer(max(size.value * 2, 1024 * 1024))
    size.value = len(data)
    rc = call(mib, len(mib), data, c.byref(size), None, 0)
if sys.argv[1] == "control":
    assert rc == 0 and size.value > 0, (rc, c.get_errno(), size.value)
else:
    assert rc == -1 and c.get_errno() in (errno.EPERM, errno.EACCES), (rc, c.get_errno(), size.value)
print("process list probe ran")
"""


def test_outside_process_list_is_hidden(world):
    assert host(_PYTHON, "-I", "-S", "-c", _PROC_ALL, "control").stdout == b"process list probe ran\n"
    assert world.probe(_PROC_ALL, "deny") == b"process list probe ran\n"


@pytest.mark.parametrize("name", [38, 49], ids=["procargs", "procargs2"])
def test_outside_process_environment_is_hidden(world, name):
    token = "AH_PROC_CONTROL=" + uuid.uuid4().hex
    with subprocess.Popen([_PYTHON, "-I", "-S", "-c", "import time; time.sleep(30)"],
                          env=dict([token.split("=", 1)])) as target:
        try:
            assert host(_PYTHON, "-I", "-S", "-c", _PROCARGS, target.pid, token, name).stdout == b"token-visible\n"
            assert world.probe(_PROCARGS, target.pid, token, name) == b"token-hidden\n"
            assert target.poll() is None
        finally:
            target.terminate()


def test_signal_cannot_reach_outside_process(world):
    observed = world.outside / "observed"
    ready = world.outside / "ready"
    with subprocess.Popen([_PYTHON, "-I", "-S", "-c", """\
import signal
import sys
import time
from pathlib import Path
observed, ready = map(Path, sys.argv[1:])
signal.signal(signal.SIGUSR1, lambda *_: observed.touch())
ready.touch()
time.sleep(30)
""", str(observed), str(ready)]) as target:
        try:
            assert eventually(ready.exists)
            os.kill(target.pid, signal.SIGUSR1)
            assert eventually(observed.exists)
            observed.unlink()
            world.probe(_DENIAL + """\
import os
import signal
import sys
assert os.getpid() > 0
denied(lambda: os.kill(int(sys.argv[1]), signal.SIGUSR1), errno.EPERM)
""", target.pid)
            assert target.poll() is None and not observed.exists()
        finally:
            target.terminate()


def test_descriptors_and_controlling_terminal(world):
    secret = world.outside / "secret"
    secret.write_bytes(b"fd control")
    with secret.open("rb") as file:
        fd = fcntl.fcntl(file, fcntl.F_DUPFD, 64)
        try:
            os.set_inheritable(fd, True)
            probe = _DENIAL + """\
import os
import sys
assert os.read(0, 10) == b""
assert os.getsid(0) == os.getpid(), "the command must lead its own session"
denied(lambda: os.fstat(int(sys.argv[1])), errno.EBADF)
denied(lambda: os.open("/dev/tty", os.O_RDWR), errno.ENXIO, errno.ENODEV, errno.EPERM, errno.EACCES)
print("descriptor probe ran")
"""
            control = """\
import fcntl
import os
import pty
import sys
import termios
from pathlib import Path
assert os.read(int(sys.argv[1]), 10) == b"fd control"
master, slave = pty.openpty()
os.setsid()
fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
os.close(os.open("/dev/tty", os.O_RDWR))
print("tty and descriptor controls worked")
sys.path.insert(0, sys.argv[2])
from agent_harness.core import sandbox
tree, records = map(Path, sys.argv[3:5])
python, probe = sys.argv[5:]
request = sandbox.ExecRequest((python, "-I", "-S", "-c", probe, sys.argv[1]), tree,
                              sandbox.ExecPolicy(write_roots=(tree,)), "tty", records)
result = sandbox.run(request)
assert result.status == "completed" and result.exit_code == 0 and not result.quarantined, result
assert result.output == b"descriptor probe ran\\n", result
"""
            assert host(_PYTHON, "-I", "-S", "-c", control, fd, _SOURCE, world.tree, world.records,
                        _PYTHON, probe, pass_fds=(fd,)).stdout.startswith(b"tty")
        finally:
            os.close(fd)


def test_launchd_bootstrap_kickstart_and_bootout(world, monkeypatch):
    uid = os.getuid()
    label = f"org.agent-harness.seatbelt-test.{uuid.uuid4().hex}"
    marker = world.tree / "started"
    plist = world.tree / f"{label}.plist"
    plist.write_bytes(plistlib.dumps({
        "Label": label,
        "ProgramArguments": ["/bin/sh", "-c", 'echo ran >> "$1"; exec /bin/sleep 60', "test", str(marker)],
    }))
    ctl = "/bin/launchctl"

    def command(*argv):
        return host(ctl, *argv, check=False)

    domains = [domain for domain in (f"gui/{uid}", f"user/{uid}") if command("print", domain).returncode == 0]
    assert domains, "macOS CI has no usable gui/<uid> or user/<uid> launchd domain"
    errors = []
    for domain in domains:
        service = f"{domain}/{label}"
        try:
            bootstrap = command("bootstrap", domain, plist)
            if bootstrap.returncode:
                errors.append((domain, bootstrap.stderr))
                continue
            assert command("print", service).returncode == 0
            kickstart = sandbox.run(world.request((ctl, "kickstart", service)))
            assert (kickstart.status == "completed" and kickstart.exit_code is not None
                    and kickstart.exit_code > 0), kickstart
            assert any(message in kickstart.output.lower() for message in (
                b"could not kickstart", b"kickstart failed", b"could not find service",
            )), kickstart
            assert command("print", service).returncode == 0
            assert not marker.exists()
            assert command("kickstart", service).returncode == 0
            assert eventually(marker.exists)

            bootout = sandbox.run(world.request((ctl, "bootout", service)))
            assert bootout.status == "completed" and bootout.exit_code is not None and bootout.exit_code > 0, bootout
            assert b"boot-out failed" in bootout.output.lower(), bootout
            assert command("print", service).returncode == 0
            assert command("bootout", service).returncode == 0
            assert eventually(lambda target=service: command("print", target).returncode != 0)

            sandbox_bootstrap = sandbox.run(world.request((ctl, "bootstrap", domain, plist)))
            assert (sandbox_bootstrap.status == "completed" and sandbox_bootstrap.exit_code is not None
                    and sandbox_bootstrap.exit_code > 0), sandbox_bootstrap
            assert b"bootstrap failed" in sandbox_bootstrap.output.lower(), sandbox_bootstrap
            assert command("print", service).returncode != 0
            assert command("bootstrap", domain, plist).returncode == 0
            assert command("print", service).returncode == 0

            marker.unlink()
            launcher = seatbelt._LAUNCHER.replace(
                'if not task.value or lib.task_set_special_port(task, 4, 0) != 0:\n'
                '    raise SystemExit("could not clear the task bootstrap port")\n', "", 1,
            )
            assert launcher != seatbelt._LAUNCHER
            monkeypatch.setattr(seatbelt, "_LAUNCHER", launcher)
            completed(sandbox.run(world.request((ctl, "kickstart", service))))
            assert eventually(marker.exists)
            return
        finally:
            command("bootout", service)
            assert eventually(lambda target=service: command("print", target).returncode != 0), (
                f"could not remove {service}"
            )
    pytest.fail(f"macOS CI could not bootstrap the throwaway job in any usable launchd domain: {errors}")


_DETACH = """\
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

def worker(name):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(name).write_text(str(os.getpid()))
    time.sleep(20)
    os._exit(0)

python, outcome = sys.argv[1:]
if os.fork() == 0:
    os.setsid()
    worker("setsid.pid")
middle = os.fork()
if middle == 0:
    if os.fork() == 0:
        worker("double.pid")
    os._exit(0)
os.waitpid(middle, 0)
if os.fork() == 0:
    if os.fork() == 0:
        if os.fork() == 0:
            worker("chain-leaf.pid")
        worker("chain-middle.pid")
    worker("chain-root.pid")
# /usr/bin/nohup itself needs a Mach service and cannot start in the profile.
subprocess.Popen(["/bin/sh", "-c", 'trap "" HUP; exec "$@"', "sh", python, "-I", "-S", "-c",
                  "import os, signal, time; from pathlib import Path; "
                  "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                  "Path('no-hangup.pid').write_text(str(os.getpid())); time.sleep(20)"])
names = ("setsid", "double", "chain-leaf", "chain-middle", "chain-root", "no-hangup")
deadline = time.monotonic() + 6
while not all(Path(name + ".pid").exists() and Path(name + ".pid").stat().st_size for name in names):
    if time.monotonic() >= deadline:
        raise AssertionError("detached children did not report their PIDs")
    time.sleep(0.01)
Path("children-ready").touch()
while outcome != "completed" or not Path("parent-may-exit").exists():
    time.sleep(0.01)
"""


def _alive(pid):
    result = host("/bin/ps", "-o", "stat=", "-p", pid, check=False)
    state = result.stdout.strip()
    return result.returncode == 0 and bool(state) and not state.startswith(b"Z")


@pytest.mark.parametrize("outcome", ["completed", "timeout", "cancelled"])
def test_detached_children_are_reaped_without_signalling_unrelated_process(world, outcome):
    request = world.python(_DETACH, _PYTHON, outcome, timeout=6 if outcome == "timeout" else 12)
    cancelled = threading.Event()
    results = []
    pids = []
    with subprocess.Popen(["/bin/sleep", "25"], start_new_session=True) as unrelated:
        runner = threading.Thread(target=lambda: results.append(sandbox.run(request, cancel=cancelled)), daemon=True)
        try:
            runner.start()
            assert eventually((world.tree / "children-ready").exists, seconds=5), results
            pids = sorted(int(path.read_text()) for path in world.tree.glob("*.pid"))
            assert len(set(pids)) == 6 and all(_alive(pid) for pid in pids), pids
            assert _alive(unrelated.pid)
            if outcome == "completed":
                (world.tree / "parent-may-exit").touch()
            if outcome == "cancelled":
                cancelled.set()
            runner.join(timeout=12)
            assert not runner.is_alive(), "descendants or their output pipes held up the harness"
            result, = results
            assert result.status == outcome and result.exit_code is not None and not result.quarantined, result
            if outcome == "completed":
                assert result.exit_code == 0, result
            assert eventually(lambda: not any(_alive(pid) for pid in pids)), pids
            assert unrelated.poll() is None
            assert quarantine.check(world.records, world.tree) == []
        finally:
            cancelled.set()
            if runner.is_alive():
                runner.join(timeout=10)
            unrelated.terminate()


@pytest.mark.parametrize("fault", [
    "permissive", "allow-default", "broken", "no-ack", "unreadable-root", "unidentified", "no-creator",
])
def test_startup_failures_do_not_release_command(world, monkeypatch, fault):
    sentinel = world.tree / "sentinel"
    request = world.python("import sys; from pathlib import Path; Path(sys.argv[1]).touch()", sentinel)
    completed(sandbox.run(request))
    assert sentinel.exists()
    sentinel.unlink()
    if fault == "permissive":
        monkeypatch.setattr(seatbelt, "render_profile", lambda *args: "(version 1)(allow default)")
    elif fault == "allow-default":
        render = seatbelt.render_profile
        monkeypatch.setattr(seatbelt, "render_profile", lambda *args: render(*args).replace(
            "(deny default)", "(allow default)", 1,
        ))
    elif fault == "broken":
        monkeypatch.setattr(seatbelt, "render_profile", lambda *args: "(version 1)(broken form")
    elif fault == "unreadable-root":
        render = seatbelt.render_profile
        monkeypatch.setattr(seatbelt, "render_profile", lambda *args: render(*args).replace(
            '(allow file-read* (literal "/"))', '(deny file-read* (literal "/"))',
        ))
    elif fault == "unidentified":
        launch, identity, launched = seatbelt._launch, quarantine._darwin_identity, []
        monkeypatch.setattr(seatbelt, "_launch", lambda *args: launched.append(launch(*args)) or launched[0])
        monkeypatch.setattr(quarantine, "_darwin_identity", lambda pid, **options: (
            None if launched and pid == launched[0].pid else identity(pid, **options)
        ))
    elif fault == "no-creator":  # as before macOS 15.4
        identity = quarantine._darwin_identity
        monkeypatch.setattr(quarantine, "_darwin_identity", lambda pid, **options: (
            (found := identity(pid, **options)) and found._replace(creator=0)
        ))
    else:
        monkeypatch.setattr(seatbelt, "_TRAMPOLINE", "printf A; exec /bin/sleep 15")
        monkeypatch.setattr(seatbelt, "_STARTUP_SECONDS", 0.5)
    result = sandbox.run(replace(request, execution_id=uuid.uuid4().hex))
    assert result.status == "blocked" and result.exit_code is None and not result.quarantined, result
    assert not sentinel.exists()
    if fault == "allow-default":
        assert "sandbox marker check failed" in result.reason, result
    if fault in ("unidentified", "no-creator"):
        assert "which process created another" in result.reason, result


def test_verify_runs_while_the_write_scope_is_reserved(world):
    sentinel = world.tree / "sentinel"
    request = world.python("import sys; from pathlib import Path; Path(sys.argv[1]).touch()", sentinel)
    states = []

    def verify():
        states.extend(record.state for record in quarantine.check(world.records, world.tree))
        if refuse:
            raise ValueError("the tree changed")

    refuse = True
    result = sandbox.run(request, verify=verify)
    assert result.status == "blocked" and result.reason == "the tree changed" and result.exit_code is None, result
    assert result.admitted and not result.quarantined and not sentinel.exists()
    refuse = False
    result = sandbox.run(replace(request, execution_id=uuid.uuid4().hex), verify=verify)
    completed(result)
    assert result.admitted and sentinel.exists() and states == ["running", "running"]
    assert quarantine.check(world.records, world.tree) == []


def test_cancel_before_release_never_runs_the_command(world, monkeypatch):
    assert seatbelt.available()
    sentinel = world.tree / "sentinel"
    monkeypatch.setattr(seatbelt, "_TRAMPOLINE", "exec /bin/sleep 15")
    cancelled = threading.Event()
    timer = threading.Timer(0.5, cancelled.set)
    timer.start()
    try:
        result = sandbox.run(world.request(("/usr/bin/touch", sentinel)), cancel=cancelled)
    finally:
        timer.cancel()
    assert result.status == "cancelled" and result.exit_code is None and not result.quarantined, result
    assert not sentinel.exists() and quarantine.check(world.records, world.tree) == []


def test_cancel_while_the_host_verifies_the_sandbox(world, monkeypatch):
    assert seatbelt.available()
    sentinel = world.tree / "sentinel"
    cancelled = threading.Event()
    watch = seatbelt._watch_exec

    def cancel_during_watch(*args):
        watch(*args)
        cancelled.set()

    monkeypatch.setattr(seatbelt, "_watch_exec", cancel_during_watch)
    result = sandbox.run(world.request(("/usr/bin/touch", sentinel)), cancel=cancelled)
    assert result.status == "cancelled" and result.exit_code is None and not result.quarantined, result
    assert not sentinel.exists()


def test_survivor_missed_by_the_scan_but_holding_the_output_is_quarantined(world, monkeypatch):
    assert seatbelt.available()
    monkeypatch.setattr(seatbelt._Hunt, "scan", lambda hunt, deadline: True)
    monkeypatch.setattr(seatbelt, "_OUTPUT_SECONDS", 0.3)
    pid_file = world.tree / "survivor.pid"
    try:
        result = sandbox.run(world.python("""\
import os
import time
from pathlib import Path
if os.fork() == 0:
    os.setsid()
    Path("survivor.tmp").write_text(str(os.getpid()))
    os.rename("survivor.tmp", "survivor.pid")
    time.sleep(20)
    os._exit(0)
while not Path("survivor.pid").exists():
    time.sleep(0.01)
"""))
        assert _alive(int(pid_file.read_text()))
        assert result.status == "blocked" and result.quarantined and result.truncated, result
        record, = quarantine.check(world.records, world.tree)
        assert record.state == "quarantined"
    finally:
        if pid_file.exists():
            kill_left_over(world, int(pid_file.read_text()))


_STORM = """\
#include <fcntl.h>
#include <signal.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void touch(const char *name) {
    int fd = open(name, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    write(fd, "x", 1);
    close(fd);
}

int main(int argc, char **argv) {
    const char *mode = argv[1];
    time_t end = time(0) + 50;  /* it ends by itself if cleanup fails */
    signal(SIGTERM, SIG_IGN);
    signal(SIGHUP, SIG_IGN);
    signal(SIGCHLD, SIG_IGN);
    for (unsigned turn = 0, full = 0; time(0) < end; turn++) {
        if (turn % 64 == 0) touch("beat");
        if (!strcmp(mode, "resume")) kill(0, SIGCONT);
        pid_t child = fork();
        if (child < 0 && !full++) touch("full");
        if (child > 0 && !strcmp(mode, "chain")) _exit(0);
        if (child == 0 && !strcmp(mode, "sessions")) setsid();
        if (child == 0 && !strcmp(mode, "groups")) setpgid(0, 0);
    }
    return 0;
}
"""


@pytest.mark.parametrize(("mode", "processes"), (
    ("tree", 100), ("sessions", 256), ("groups", 256), ("resume", 100), ("resume", 256), ("chain", 100),
))
def test_fork_storm_is_limited_and_nothing_is_left(world, monkeypatch, capsys, mode, processes):
    """`resume` keeps waking all others up; in `chain` every process forks once and ends."""
    assert seatbelt.available(), seatbelt._SELF_TEST_FAILURE
    scans, killed, filled = [], [], []
    scan, send, full = seatbelt._Hunt.scan, seatbelt._signal_generation, seatbelt._full

    def timed_scan(*args):
        start = time.monotonic()
        try:
            return scan(*args)
        finally:
            scans.append((start, time.monotonic()))

    def counted_signal(*args):
        delivered = send(*args)
        killed.extend([args] * delivered)
        return delivered

    monkeypatch.setattr(seatbelt._Hunt, "scan", timed_scan)
    monkeypatch.setattr(seatbelt, "_signal_generation", counted_signal)
    monkeypatch.setattr(seatbelt, "_full", lambda count: filled.append(time.monotonic()) or full(count))
    source, storm, beat = world.outside / "storm.c", world.tree / "storm", world.tree / "beat"
    source.write_text(_STORM)
    host("/usr/bin/cc", "-O1", "-o", storm, source)
    present = len(seatbelt._own_pids())
    cancelled, results = threading.Event(), []
    request = world.request((storm, mode), timeout=20, rlimits=sandbox.RLimits(processes=processes))
    runner = threading.Thread(target=lambda: results.append(sandbox.run(request, cancel=cancelled)), daemon=True)
    runner.start()
    try:
        if mode == "chain":  # the command itself ends at once
            runner.join(timeout=30)
        else:
            assert eventually((world.tree / "full").exists, seconds=15), (results, len(seatbelt._own_pids()))
            assert len(seatbelt._own_pids()) <= present + processes + 20  # other programs come and go
            host("/usr/bin/true")  # the user can still start programs
            last = beat.stat().st_mtime_ns
            assert eventually(lambda: beat.stat().st_mtime_ns != last)
    finally:
        cancelled.set()
        runner.join(timeout=50)
    result, = results
    with capsys.disabled():
        print(f" cleanup {scans[-1][1] - scans[0][0]:.2f}s, {len(scans)} scans, the longest "
              f"{max(end - start for start, end in scans):.2f}s, {len(killed)} killed, filled {bool(filled)}", end=" ")
    assert result.status == ("completed" if mode == "chain" else "cancelled") and not result.quarantined, result
    last = beat.stat().st_mtime_ns
    time.sleep(0.5)
    assert beat.stat().st_mtime_ns == last
    assert quarantine.check(world.records, world.tree) == []
    assert eventually(lambda: len(seatbelt._own_pids()) <= present + 20), len(seatbelt._own_pids())


def test_kernel_numbers_identify_descendants():
    """What cleanup relies on: numbers and generations ascend. An exec changes the generation, and the parent of an
    orphan, but neither the number of a process nor the generation of its creator."""
    source = """\
import os
import time
if os.fork() == 0:
    os.setsid()
    print(os.getpid(), flush=True)
    while os.getppid() != 1:
        time.sleep(0.001)
    os.execv("/bin/sleep", ["sleep", "5"])
os.read(0, 1)
"""
    identity, own = quarantine._darwin_identity, quarantine._darwin_identity(os.getpid())
    with subprocess.Popen([_PYTHON, "-I", "-S", "-c", source], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as middle:
        pid = int(middle.stdout.readline())
        first, second = identity(middle.pid), identity(pid)
        assert own.number == first.parent < first.number == second.parent < second.number
        assert own.generation == first.creator < first.generation == second.creator < second.generation
        assert not quarantine._darwin_exited(middle.pid)
        middle.stdin.write(b"x")
        middle.stdin.flush()
        assert eventually(lambda: quarantine._darwin_exited(middle.pid))
        assert identity(middle.pid) is None and identity(middle.pid, ended=True).number == first.number
        assert eventually(lambda: identity(pid).generation != second.generation)
        third = identity(pid)
        assert (third.number, third.parent, third.creator) == (second.number, 1, second.creator)
        assert third.generation > second.generation
        middle.wait()
        assert identity(middle.pid, ended=True) is None and identity(pid) == third
        os.kill(pid, signal.SIGKILL)


def test_orphan_that_starts_another_program_is_killed(world, monkeypatch):
    """It gets launchd as its parent while the command still runs, and nothing else shows that it was left behind."""
    killed, send = [], seatbelt._signal_generation

    def noted_signal(pid, *args):
        delivered = send(pid, *args)
        killed.extend([pid] * delivered)
        return delivered

    monkeypatch.setattr(seatbelt, "_signal_generation", noted_signal)
    pid = int(world.probe("""\
import os
import time
running, report = os.pipe()
if os.fork() == 0:
    if os.fork() == 0:
        os.setsid()
        while os.getppid() != 1:
            time.sleep(0.001)
        print(os.getpid(), flush=True)
        null = os.open("/dev/null", os.O_RDWR)
        for descriptor in range(3):
            os.dup2(null, descriptor)
        os.execv("/bin/sleep", ["sleep", "20"])
    os._exit(0)
os.close(report)
os.read(running, 1)  # returns when the exec closes the other end
"""))
    assert pid in killed and not _alive(pid)
    assert quarantine.check(world.records, world.tree) == []


def test_run_waits_for_the_system_calls_of_killed_processes(world, monkeypatch):
    cleanup, clone, seen = seatbelt._cleanup, world.tree / "clone", []

    def noted_cleanup(*args):
        failure = cleanup(*args)
        seen.append(clone.exists())
        return failure

    assert seatbelt.available(), seatbelt._SELF_TEST_FAILURE
    monkeypatch.setattr(seatbelt, "_cleanup", noted_cleanup)
    world.probe("""\
import ctypes
import os
import threading
import time
os.mkdir("many")
for number in range(20_000):  # a copy takes much longer than it takes to kill the process
    os.close(os.open(f"many/{number}", os.O_CREAT | os.O_WRONLY))
system = ctypes.CDLL(None)
os.mkdir("few")
assert system.clonefile(b"few", b"copy", 0) == 0
running, report = os.pipe()
if os.fork() == 0:
    null = os.open("/dev/null", os.O_RDWR)
    for descriptor in range(3):
        os.dup2(null, descriptor)
    threading.Thread(target=lambda: (os.write(report, b"x"), system.clonefile(b"many", b"clone", 0))).start()
    time.sleep(20)
    os._exit(0)
os.read(running, 1)
time.sleep(0.01)
""", timeout=60)
    time.sleep(1)
    assert seen == [clone.exists()]


def test_run_cannot_have_its_processes_traced(world):
    """A stopped process whose tracer does not answer ignores SIGKILL: cleanup could never end it."""
    source = """\
import ctypes
import os
import sys
lib = ctypes.CDLL(None, use_errno=True)
child = os.fork()
if child == 0:
    result = lib.ptrace(0, 0, None, 0)  # PT_TRACE_ME
    os._exit(0 if result == 0 else ctypes.get_errno())
print(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""
    assert host(_PYTHON, "-I", "-S", "-c", source).stdout == b"0\n"
    assert world.probe(source) == b"%d\n" % errno.EPERM


def test_run_ends_before_the_disk_is_full(world):
    assert seatbelt.available(), seatbelt._SELF_TEST_FAILURE
    refused = sandbox.run(world.request(("/usr/bin/touch", "started"), rlimits=sandbox.RLimits(free_space=1 << 62)))
    assert refused.status == "blocked" and "is free on the volume" in refused.reason, refused
    assert not refused.quarantined and not (world.tree / "started").exists()
    volume = os.statvfs(world.tree)
    reserve = volume.f_bavail * volume.f_frsize - 300 * 1024**2
    result = sandbox.run(world.python("""\
import os
import time
block = os.urandom(8 * 1024**2)
for number in range(200):
    with open(f"part-{number}", "wb") as file:
        file.write(block)
    time.sleep(0.03)
""", timeout=30, rlimits=sandbox.RLimits(free_space=reserve)))
    assert result.status == "blocked" and "stopped: less than" in result.reason and not result.quarantined, result
    assert 0 < len(list(world.tree.glob("part-*"))) < 200


def test_run_ends_when_memory_is_critically_short(world, monkeypatch):
    assert seatbelt.available(), seatbelt._SELF_TEST_FAILURE
    assert seatbelt._memory_pressure() in (1, 2, 4)
    started = world.tree / "started"
    monkeypatch.setattr(seatbelt, "_memory_pressure", lambda: 4 if started.exists() else 1)
    result = sandbox.run(world.request(("/bin/sh", "-c", "touch started; exec sleep 8")))
    assert result.status == "blocked" and "stopped: the system is critically short of memory" in result.reason, result
    assert not result.quarantined


def test_exit_65_exec_failure_and_forged_ack(world):
    assert completed(sandbox.run(world.python("raise SystemExit(65)")), 65) == b""
    result = sandbox.run(world.request((world.tree / "missing-executable",)))
    assert result.status == "blocked" and result.exit_code is None, result
    assert completed(sandbox.run(world.request(("/bin/sh", "-c", "printf A; exit 65"))), 65) == b"A"


def test_ignored_sigchld_does_not_turn_a_failed_command_into_success(world):
    helper = """\
import signal
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from agent_harness.core import sandbox, seatbelt
tree, records = map(Path, sys.argv[2:])
assert seatbelt.available(), seatbelt._SELF_TEST_FAILURE
policy = sandbox.ExecPolicy(write_roots=(tree,))
control = sandbox.run(sandbox.ExecRequest(("/usr/bin/false",), tree, policy, "control", records))
assert control.status == "completed" and control.exit_code == 1, control
signal.signal(signal.SIGCHLD, signal.SIG_IGN)
result = sandbox.run(sandbox.ExecRequest(("/usr/bin/false",), tree, policy, "ignored", records))
assert result.status == "blocked" and result.exit_code is None and "exit status was lost" in result.reason, result
print("lost exit status blocked")
"""
    assert host(_PYTHON, "-I", "-S", "-c", helper, _SOURCE, world.tree, world.records).stdout == (
        b"lost exit status blocked\n"
    )


def test_cleanup_kills_direct_child_when_every_scan_fails(world, monkeypatch):
    assert seatbelt.available(), seatbelt._SELF_TEST_FAILURE

    def fail_scan(hunt, deadline):
        raise OSError("injected process scan failure")

    monkeypatch.setattr(seatbelt._Hunt, "scan", fail_scan)
    monkeypatch.setattr(seatbelt, "_CLEANUP_SECONDS", 0.6)
    result = sandbox.run(world.python("""\
import os
import signal
import time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path("direct.pid").write_text(str(os.getpid()))
time.sleep(10)
""", timeout=2))
    assert result.status == "blocked" and result.quarantined, result
    assert "injected process scan failure" in result.reason, result
    assert result.exit_code == -signal.SIGKILL, result
    pid = int((world.tree / "direct.pid").read_text())
    assert not _alive(pid)
    record, = quarantine.check(world.records, world.tree)
    assert record.state == "quarantined"


def test_output_is_drained_and_bounded(world):
    result = sandbox.run(world.python("""\
import sys
sys.stdout.buffer.write(b"HEAD" + b"x" * 1000000)
sys.stdout.flush()
sys.stderr.buffer.write(b"y" * 1000000 + b"TAIL")
""", output_cap=8))
    assert completed(result) == b"HEADTAIL"
    assert result.truncated and result.bytes_seen == 2_000_008


def test_rlimits_apply_to_the_command(world):
    world.probe("""\
import resource
assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
assert resource.getrlimit(resource.RLIMIT_NOFILE) == (96, 96)
assert resource.getrlimit(resource.RLIMIT_FSIZE) == (1024, 1024)
import os
import sys
assert os.getpriority(os.PRIO_PROCESS, 0) == int(sys.argv[1]) + 5, (os.getpriority(os.PRIO_PROCESS, 0), sys.argv)
""", os.getpriority(os.PRIO_PROCESS, 0), rlimits=sandbox.RLimits(open_files=96, file_size=1024))


def test_nested_run_is_blocked(world):
    assert seatbelt.available(), "unconfined availability control failed"
    tree, state = world.tree / "inner", world.tree / "inner-records"
    tree.mkdir()
    result = world.probe("""\
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from agent_harness.core import sandbox
tree, state = map(Path, sys.argv[2:])
request = sandbox.ExecRequest(("/bin/sh", "-c", "touch should-not-exist"), tree,
                              sandbox.ExecPolicy(write_roots=(tree,)), "nested", state)
result = sandbox.run(request)
assert result.status == "blocked" and result.exit_code is None, result
assert result.reason == "Seatbelt is unavailable or its self-test failed", result
print("nested run blocked")
""", _SOURCE, tree, state, read_roots=(_SOURCE,), env={"HOME": str(world.outside)})
    assert result == b"nested run blocked\n"
    assert not (tree / "should-not-exist").exists() and not state.exists()


def test_killed_harness_owner_leaves_quarantine(world):
    marker = world.tree / "started"
    code = """\
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from agent_harness.core import sandbox
tree, state = map(Path, sys.argv[2:4])
request = sandbox.ExecRequest(
    (sys.argv[4], "-I", "-S", "-c",
     "import os, time; from pathlib import Path; "
     "Path('started').write_text(str(os.getpid())); time.sleep(20)"),
    tree, sandbox.ExecPolicy(write_roots=(tree,), timeout=18), "crash", state)
result = sandbox.run(request)
raise AssertionError(result)
"""
    with subprocess.Popen([_PYTHON, "-I", "-S", "-c", code, str(_SOURCE), str(world.tree),
                           str(world.records), _PYTHON], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as owner:
        try:
            assert eventually(lambda: marker.exists() and marker.stat().st_size > 0, seconds=10), (
                owner.communicate(timeout=1) if owner.poll() is not None else "command did not reach its marker"
            )
            pid = int(marker.read_text())
            assert _alive(pid)
            running, = quarantine.check(world.records, world.tree)
            assert running.state == "running" and running.owner_pid == owner.pid
            owner.kill()
            assert owner.wait(timeout=5) == -signal.SIGKILL
            blocked, = quarantine.check(world.records, world.tree)
            assert blocked.state == "quarantined" and blocked.owner_pid == owner.pid
            result = sandbox.run(world.python("raise AssertionError('must not start')"))
            assert result.status == "blocked" and result.quarantined and result.exit_code is None, result
        finally:
            if owner.poll() is None:
                owner.kill()
            if marker.exists() and marker.stat().st_size:
                pid = int(marker.read_text())
                if _alive(pid):
                    kill_left_over(world, pid)


_POSIX_IPC = """\
import ctypes as c
import errno
import mmap
import os
import sys

lib = c.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
name = sys.argv[1].encode()
lib.sem_open.argtypes = (c.c_char_p, c.c_int)
lib.sem_open.restype = c.c_void_p
lib.sem_close.argtypes = (c.c_void_p,)
lib.shm_open.argtypes = (c.c_char_p, c.c_int)
lib.shm_open.restype = c.c_int
sem = lib.sem_open(name, 0)
sem_errno = c.get_errno()
fd = lib.shm_open(name, os.O_RDONLY)
shm_errno = c.get_errno()
if sys.argv[2] == "control":
    assert sem != c.c_void_p(-1).value and sem is not None, sem_errno
    assert fd >= 0, shm_errno
    with mmap.mmap(fd, 3, access=mmap.ACCESS_READ) as memory:
        assert memory[:] == b"IPC"
    assert lib.sem_close(sem) == 0
    os.close(fd)
else:
    assert sem == c.c_void_p(-1).value, "outside semaphore opened"
    assert fd == -1, "outside shared memory opened"
    assert sem_errno in (errno.EACCES, errno.EPERM), sem_errno
    assert shm_errno in (errno.EACCES, errno.EPERM), shm_errno
print("IPC probe ran")
"""


def test_posix_semaphore_and_shared_memory_are_denied(world):
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    # sem_open and shm_open take variadic arguments on Darwin. Specify only the fixed arguments.
    lib.sem_open.argtypes = (ctypes.c_char_p, ctypes.c_int)
    lib.sem_open.restype = ctypes.c_void_p
    lib.sem_close.argtypes = (ctypes.c_void_p,)
    lib.shm_open.argtypes = (ctypes.c_char_p, ctypes.c_int)
    name = "/ah-" + uuid.uuid4().hex[:16]
    raw = name.encode()
    sem = lib.sem_open(raw, os.O_CREAT | os.O_EXCL, ctypes.c_uint(0o600), ctypes.c_uint(1))
    assert sem not in (None, ctypes.c_void_p(-1).value), os.strerror(ctypes.get_errno())
    fd = -1
    try:
        fd = lib.shm_open(raw, os.O_RDWR | os.O_CREAT | os.O_EXCL, ctypes.c_uint(0o600))
        assert fd >= 0, os.strerror(ctypes.get_errno())
        os.ftruncate(fd, 3)
        with mmap.mmap(fd, 3) as memory:
            memory[:] = b"IPC"
            assert host(_PYTHON, "-I", "-S", "-c", _POSIX_IPC, name, "control").stdout == b"IPC probe ran\n"
            assert world.probe(_POSIX_IPC, name, "deny") == b"IPC probe ran\n"
            assert memory[:] == b"IPC"
    finally:
        if fd >= 0:
            os.close(fd)
            assert lib.shm_unlink(raw) == 0
        assert lib.sem_close(sem) == 0
        assert lib.sem_unlink(raw) == 0


def test_notifyd_post_is_denied(world):
    name = b"org.agent-harness.seatbelt-test." + uuid.uuid4().hex.encode()
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.notify_register_check.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_int))
    lib.notify_check.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    lib.notify_post.argtypes = (ctypes.c_char_p,)
    lib.notify_cancel.argtypes = (ctypes.c_int,)
    token, changed = ctypes.c_int(), ctypes.c_int()
    assert lib.notify_register_check(name, ctypes.byref(token)) == 0

    def observed():
        assert lib.notify_check(token, ctypes.byref(changed)) == 0
        return changed.value != 0

    try:
        observed()
        assert lib.notify_post(name) == 0 and eventually(observed)
        assert world.probe("""\
import ctypes as c
import sys
lib = c.CDLL("/usr/lib/libSystem.B.dylib")
lib.notify_post.argtypes = (c.c_char_p,)
assert lib.notify_post(sys.argv[1].encode()) != 0
print("notify probe ran")
""", name.decode()) == b"notify probe ran\n"
        assert not observed()
    finally:
        assert lib.notify_cancel(token) == 0


def test_throwaway_keychain_read_is_denied(world):
    security = "/usr/bin/security"
    keychain = world.outside / ("test-" + uuid.uuid4().hex + ".keychain-db")
    password = uuid.uuid4().hex
    service = "org.agent-harness.seatbelt-test"
    value = uuid.uuid4().hex
    host(security, "create-keychain", "-p", password, keychain)
    try:
        host(security, "unlock-keychain", "-p", password, keychain)
        host(security, "add-generic-password", "-a", "test", "-s", service, "-w", value, "-T", security, keychain)
        argv = (security, "find-generic-password", "-a", "test", "-s", service, "-w", keychain)
        assert host(*argv).stdout.strip() == value.encode()
        result = sandbox.run(world.request(argv, read_roots=(keychain,)))
        assert result.status == "completed" and result.exit_code is not None and result.exit_code > 0, result
        assert any(operation in result.output for operation in (
            b"SecKeychainSearchCopyNext:", b"SecKeychainSearchCreateFromAttributes:",
            b"SecKeychainFindGenericPassword:", b"SecItemCopyMatching:", b"SecKeychainOpen ",
        )), result
        assert value.encode() not in result.output
        help_argv = (security, "help", "find-generic-password")
        control = host(*help_argv)
        assert b"find-generic-password" in control.stdout + control.stderr
        assert b"find-generic-password" in completed(sandbox.run(world.request(help_argv)))
    finally:
        host(security, "delete-keychain", keychain)


def test_native_markers_distinguish_two_runs_and_outside_pids(world):
    script = """\
import os
import time
from pathlib import Path
Path("pid").write_text(str(os.getpid()))
while not Path("release").exists():
    time.sleep(0.025)
"""
    other = world.tree.with_name("second-tree")
    other.mkdir()
    trees = world.tree, other
    markers = []
    pids = []
    results = []
    runners = []
    discovered = set()
    try:
        for tree in trees:
            request = replace(world.python(script, timeout=12), cwd=tree,
                              policy=sandbox.ExecPolicy(write_roots=(tree,), timeout=12))
            runner = threading.Thread(target=lambda req=request: results.append(sandbox.run(req)), daemon=True)
            runners.append(runner)
            runner.start()
            pid_file = tree / "pid"
            assert eventually(lambda path=pid_file: path.exists() and path.stat().st_size > 0), results
            pids.append(int(pid_file.read_text()))
            current = set(world.records.glob(".markers-*"))
            directory, = current - discovered
            discovered = current
            markers.append((directory / "allow", directory / "deny"))
        check, _ = seatbelt._sandbox_api()
        assert check(os.getpid(), None, 0) == 0
        assert seatbelt._marker_pair(os.getpid(), markers[0]) == (0, 0)
        for index, pid in enumerate(pids):
            assert check(pid, None, 0) == 1
            assert seatbelt._marker_pair(pid, markers[index]) == (0, 1)
            assert seatbelt._marker_pair(pid, markers[1 - index]) == (1, 1)
        (trees[1] / "release").touch()
        runners[1].join(timeout=5)
        assert not runners[1].is_alive()
        assert seatbelt._marker_pair(pids[1], markers[0]) == (1, 1)
    finally:
        for tree in trees:
            (tree / "release").touch()
        for runner in runners:
            runner.join(timeout=8)
    assert len(results) == 2
    for result in results:
        completed(result)
