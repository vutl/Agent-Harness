"""Darwin Seatbelt backend for explicitly requested, isolated executions."""

import ctypes
import errno
import json
import os
import resource
import select
import selectors
import signal
import socket
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import replace
from functools import cache
from pathlib import Path

from . import quarantine
from .sandbox import (
    Cancellation,
    ExecPolicy,
    ExecRequest,
    ExecResult,
    Status,
    overlaps,
    path_text,
    policy_hash,
    validate_policy,
    validate_request,
)

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_SYSTEM_EXEC = (
    "/System/Library", "/usr/lib", "/usr/bin", "/bin", "/private/var/db/dyld", "/private/var/select",
)
_SYSTEM_READ = ("/usr/share", "/private/etc/ssl")
_LITERAL_READ = ("/", "/dev/urandom", "/dev/random")
_METADATA = ("/tmp", "/var", "/etc", "/private")
_SCAN_ENTRIES = 200_000
_SCAN_SECONDS = 5
_STARTUP_SECONDS = 5
_CLEANUP_SECONDS = 30
_FILL_SECONDS = 0.3
_OUTPUT_SECONDS = 2
_PROCESS_RESERVE = 128  # processes that the user can still start while a run uses all of its own
_PROCESS_MINIMUM = 64
_PROCESS_MARGIN = 64  # the user's own programs come and go during a cleanup
_INVOKED_PYTHON = Path(os.path.abspath(sys.executable))
_PYTHON = _INVOKED_PYTHON.resolve()
_PACKAGE = Path(__file__).absolute().parents[1]
_SELF_TEST_LOCK = threading.Lock()
_SELF_TEST_FAILURE: str | None = None  # None: not run yet, "": passed, otherwise why the last one failed
_SELF_TESTS = 0


def _reset_self_test() -> None:
    global _SELF_TEST_LOCK, _SELF_TEST_FAILURE
    _SELF_TEST_LOCK = threading.Lock()
    _SELF_TEST_FAILURE = None


if sys.platform == "darwin":
    os.register_at_fork(after_in_child=_reset_self_test)


class _Cancelled(Exception):
    pass

# These strings are harness code. Request data is passed separately on argv. In particular, the
# launcher, sandbox-exec, shell and final exec shim all start with an empty environment.
_LAUNCHER = """\
import ctypes
import os
import resource
import sys

def limit(name, value):
    kind = getattr(resource, name)
    requested = int(value)
    _, hard = resource.getrlimit(kind)
    ceiling = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
    resource.setrlimit(kind, (ceiling, ceiling))

for name, value in zip(("RLIMIT_CORE", "RLIMIT_NOFILE", "RLIMIT_FSIZE", "RLIMIT_NPROC"), sys.argv[1:5]):
    limit(name, value)
os.nice(5)  # the user's programs and the harness, which has to stop this, come first
lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
task = ctypes.c_uint.in_dll(lib, "mach_task_self_")
lib.task_set_special_port.argtypes = (ctypes.c_uint, ctypes.c_int, ctypes.c_uint)
lib.task_set_special_port.restype = ctypes.c_int
if not task.value or lib.task_set_special_port(task, 4, 0) != 0:
    raise SystemExit("could not clear the task bootstrap port")
os.execve("/usr/bin/sandbox-exec", sys.argv[5:], {})
"""

# Runs outside the sandbox. Ended processes count for RLIMIT_NPROC until their parent reaps them.
_FILLER = """\
import os
import resource
import select
import signal
import sys

signal.signal(signal.SIGCHLD, signal.SIG_DFL)
resource.setrlimit(resource.RLIMIT_NPROC, (int(sys.argv[1]), resource.getrlimit(resource.RLIMIT_NPROC)[1]))
while True:
    try:
        if os.fork() == 0:
            os._exit(0)
    except BlockingIOError:
        if select.select([0], [], [], 0.002)[0]:
            break  # the harness has finished or is gone
"""

_TRAMPOLINE = 'exec "$@"'
_EXEC_SHIM = """\
import json
import os
import sys

ack, release = map(int, sys.argv[1:3])
os.chdir(sys.argv[3])
env = json.loads(sys.argv[4])
argv = sys.argv[5:]
os.write(ack, b"A")
if os.read(release, 1) != b"R":
    raise SystemExit("missing sandbox release")
os.close(ack)
os.close(release)
try:
    os.execvpe(argv[0], argv, env)
except (OSError, ValueError):
    raise SystemExit("command could not be executed") from None
"""


def _quote(path: Path | str) -> str:
    return '"' + path_text(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rule(action: str, operations: str, selector: str, path: Path | str) -> str:
    return f"({action} {operations} ({selector} {_quote(path)}))"


def _read_grant(path: Path) -> str:
    return _rule("allow", "file-read* file-map-executable", "subpath" if path.is_dir() else "literal", path)


def _hide(root: Path, markers: tuple[Path, Path]) -> str:
    # A rule that covered the markers would deny the negative one even in a permissive profile.
    return (f"(deny file-read* (require-all (subpath {_quote(root)}) "
            f"(require-not (subpath {_quote(markers[0].parent)}))) (with errno ENOENT))")


def render_profile(policy: ExecPolicy, markers: tuple[Path, Path], runtime: tuple[Path, ...] = ()) -> str:
    policy = validate_policy(policy)
    roots = (*policy.read_roots, *policy.write_roots, *runtime)
    builtins = tuple(Path(path) for path in (*_SYSTEM_EXEC, *_SYSTEM_READ, *_LITERAL_READ, "/dev/null"))
    ancestors = {str(parent) for path in (*roots, *markers, *builtins) for parent in path.parents}
    metadata = sorted(ancestors | set(_METADATA))
    rules = [
        "(version 1)", "(deny default)",
        *(_hide(path, markers) for path in policy.hidden_roots),  # before every grant: the last match wins
        "(allow process-fork process-exec* sysctl-read)",
        # Close both process-info and sysctl routes to outside process details.
        "(deny process-info*)", "(allow process-info* (target self))",
        '(deny sysctl-read (sysctl-name-prefix "kern.proc"))',
        "(allow signal (target same-sandbox))", "(deny mach*)",
    ]
    rules.extend(_rule("allow", "file-read* file-map-executable", "subpath", path) for path in _SYSTEM_EXEC)
    rules.extend(_rule("allow", "file-read*", "subpath", path) for path in _SYSTEM_READ)
    rules.extend(_rule("allow", "file-read*", "literal", path) for path in _LITERAL_READ)
    rules.extend(_rule("allow", "file-read-metadata", "literal", path) for path in metadata)
    rules.append(_rule("allow", "file-read* file-write-data", "literal", "/dev/null"))
    rules.extend(_read_grant(path) for path in roots)
    rules.extend(_rule("allow", "file-write*", "subpath", path) for path in policy.write_roots)
    # The roots themselves stay in place: a worktree swapped for a link would mislead the next admission.
    rules.extend(_rule("deny", "file-write-unlink", "literal", path) for path in policy.write_roots)
    # The negative marker depends on default deny and detects a permissive profile.
    rules.append(_rule("allow", "file-read-data", "literal", markers[0]))
    rules.extend(_rule("deny", "file-read* file-write* file-map-executable", "subpath", path)
                 for path in policy.deny_roots)
    return "\n".join(rules) + "\n"


@cache
def _sandbox_api():
    lib = ctypes.CDLL("/usr/lib/system/libsystem_sandbox.dylib")
    check = lib.sandbox_check
    # The first three arguments are fixed. Darwin arm64 passes the variadic path on the stack.
    check.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
    check.restype = ctypes.c_int
    return check, ctypes.c_int.in_dll(lib, "SANDBOX_CHECK_NO_REPORT").value


def _marker_pair(pid: int, markers: tuple[Path, Path]) -> tuple[int, int]:
    check, no_report = _sandbox_api()
    allow, deny = markers
    return (
        check(pid, b"file-read-data", 1 | no_report, ctypes.c_char_p(os.fsencode(allow))),
        check(pid, b"file-read-data", 1 | no_report, ctypes.c_char_p(os.fsencode(deny))),
    )


@cache
def _audit_signal():
    send = quarantine._libproc().proc_signal_with_audittoken
    send.argtypes = (ctypes.POINTER(ctypes.c_uint32), ctypes.c_int)
    send.restype = ctypes.c_int
    return send


def _signal_generation(pid: int, version: int, sig: int) -> bool:
    """Whether that generation was still there."""
    token = (ctypes.c_uint32 * 8)()
    token[5], token[7] = pid, version
    error = _audit_signal()(token, sig)
    if error not in (0, errno.ESRCH):
        raise OSError(error, f"cannot signal PID {pid}: {os.strerror(error)}")
    return error == 0


def _prerequisite_failure() -> str:
    if sys.platform != "darwin":
        return "Seatbelt requires macOS 15.4 or later"
    if not os.access(SANDBOX_EXEC, os.X_OK):
        return f"cannot execute {SANDBOX_EXEC}"
    try:
        check, _ = _sandbox_api()
        if check(os.getpid(), None, 0) != 0:
            return "already inside a sandbox"
        _audit_signal()
    except (OSError, AttributeError, ValueError) as exc:
        return f"Seatbelt private API unavailable: {exc}"
    return ""


def unavailable_reason() -> str:
    global _SELF_TEST_FAILURE, _SELF_TESTS
    if reason := _prerequisite_failure():
        return reason
    before = _SELF_TESTS
    with _SELF_TEST_LOCK:
        # Only success lasts, because a busy or full host can recover. Who waited here shares the result.
        if _SELF_TEST_FAILURE is None or _SELF_TEST_FAILURE and _SELF_TESTS == before:
            try:
                _SELF_TEST_FAILURE = _self_test()
            except Exception as exc:
                _SELF_TEST_FAILURE = f"{type(exc).__name__}: {exc}"
            _SELF_TESTS += 1
        return f"Seatbelt self-test failed: {_SELF_TEST_FAILURE}" if _SELF_TEST_FAILURE else ""


def available() -> bool:
    return not unavailable_reason()


def _runtime() -> tuple[Path, ...]:
    prefix = Path(sys.base_prefix)
    libdir = Path(sysconfig.get_config_var("LIBDIR") or prefix / "lib")
    library = sysconfig.get_config_var("LDLIBRARY") or ""
    paths = [Path(sysconfig.get_path("stdlib")), prefix / "Python"]
    if library:
        paths.append(libdir / library)
    # The interpreter, stdlib and its dylib are harness assets, including for a venv.
    return tuple(dict.fromkeys((_PYTHON, *(path.resolve(strict=True) for path in paths if path.exists()))))


def _traversed(path: Path) -> tuple[Path, ...]:
    """Every symlink that resolving `path` follows, and the result. Changing one changes what runs."""
    links: list[Path] = []
    current, pending = Path("/"), list(path.parts[1:])
    while pending:
        part = pending.pop(0)
        step = current.parent if part == ".." else current / part
        if part == ".." or not step.is_symlink():
            current = step
            continue
        links.append(step)
        if len(links) > 64:
            raise ValueError("too many symlinks in a trusted path")
        target = Path(os.readlink(step))
        if target.is_absolute():
            current = Path("/")
        pending[:0] = target.parts[target.is_absolute():]
    return (*links, current)


def _scan_write_roots(roots: tuple[Path, ...]) -> None:
    deadline = time.monotonic() + _SCAN_SECONDS
    entries_left = _SCAN_ENTRIES
    findings: list[str] = []
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def visit(fd: int, path: Path, device: int, links: dict[int, tuple[int, int, Path]], depth: int) -> None:
        nonlocal entries_left
        if depth > 128 or time.monotonic() >= deadline:
            raise ValueError("hard-link scan limit exceeded")
        with os.scandir(fd) as entries:
            for entry in entries:
                entries_left -= 1
                if entries_left < 0 or time.monotonic() >= deadline:
                    raise ValueError("hard-link scan limit exceeded")
                info = entry.stat(follow_symlinks=False)
                child = path / entry.name
                if info.st_dev != device:
                    raise ValueError(f"write root crosses a device boundary at {child}")
                if stat.S_ISDIR(info.st_mode):
                    child_fd = os.open(entry.name, flags, dir_fd=fd)
                    try:
                        actual = os.fstat(child_fd)
                        if (actual.st_dev, actual.st_ino) != (info.st_dev, info.st_ino):
                            raise ValueError("write root changed during hard-link scan")
                        visit(child_fd, child, device, links, depth + 1)
                    finally:
                        os.close(child_fd)
                elif not stat.S_ISLNK(info.st_mode) and info.st_nlink > 1:
                    count, expected, first = links.get(info.st_ino, (0, info.st_nlink, child))
                    if info.st_nlink != expected:
                        raise ValueError("link count changed during hard-link scan")
                    links[info.st_ino] = (count + 1, expected, first)

    for root in roots:
        links: dict[int, tuple[int, int, Path]] = {}
        fd = os.open(root, flags)
        try:
            visit(fd, root, os.fstat(fd).st_dev, links, 0)
        finally:
            os.close(fd)
        for count, expected, path in links.values():
            if count != expected and len(findings) < 5:
                findings.append(str(path))
    if findings:
        raise ValueError("hard links extend outside a write root: " + ", ".join(findings))
    if time.monotonic() >= deadline:
        raise ValueError("hard-link scan limit exceeded")


class _Output:
    def __init__(self, cap: int):
        self.head = bytearray()
        self.tail = bytearray()
        self.bytes_seen = 0
        self.head_cap = (cap + 1) // 2
        self.tail_cap = cap // 2
        self.eof = False
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None

    def add(self, chunk: bytes) -> None:
        self.bytes_seen += len(chunk)
        head = min(len(chunk), self.head_cap - len(self.head))
        self.head.extend(chunk[:head])
        if self.tail_cap:
            self.tail.extend(chunk[head:])
            del self.tail[:max(0, len(self.tail) - self.tail_cap)]

    def start(self, fd: int) -> None:
        owned_fd = os.dup(fd)
        try:
            reader = threading.Thread(target=self._read, args=(owned_fd,), daemon=True)
            reader.start()
        except Exception:
            os.close(owned_fd)
            raise
        self._reader = reader

    def _read(self, fd: int) -> None:
        try:
            os.set_blocking(fd, False)
            with selectors.PollSelector() as selector:
                selector.register(fd, selectors.EVENT_READ)
                while not self._stop.is_set():
                    if not selector.select(0.025):
                        continue
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        self.eof = True
                        return
                    self.add(chunk)
        except OSError:
            pass
        finally:
            os.close(fd)

    def result(self) -> dict:
        output = bytes(self.head + self.tail)
        return {"output": output, "bytes_seen": self.bytes_seen, "truncated": self.bytes_seen > len(output)}

    def finish(self, result: ExecResult) -> ExecResult:
        complete = True
        if self._reader is not None:
            self._reader.join(timeout=_OUTPUT_SECONDS)
            complete = self.eof
            self._stop.set()
            self._reader.join()  # The reader only uses nonblocking I/O and a short poll.
        result = replace(result, **self.result())
        result = replace(result, cut=len(self.head) if result.truncated else None)
        if not complete:
            reason = "sandbox output capture ended before EOF"
            if result.reason:
                reason = f"{reason} ({result.reason})"
            result = replace(result, status="blocked", reason=reason, truncated=True)
        return result


def _own_pids() -> list[int]:
    """Of this user. A confined process cannot become another user's: it may not run a setuid program."""
    list_pids = quarantine._libproc().proc_listpids
    size = list_pids(5, os.getuid(), None, 0)  # PROC_RUID_ONLY; without a buffer, the size for all processes
    if size <= 0:
        raise OSError("cannot size process enumeration")
    width = ctypes.sizeof(ctypes.c_int)
    buffer = (ctypes.c_int * (2 * size // width + 1024))()
    used = list_pids(5, os.getuid(), buffer, ctypes.sizeof(buffer))
    if not 0 < used < ctypes.sizeof(buffer):
        raise OSError("failed or incomplete process enumeration")
    return [pid for pid in buffer[:used // width] if pid > 0]


def _process_limits(extra: int) -> tuple[int, int]:
    """The RLIMIT_NPROC that lets a run add `extra` processes, and the number of processes at which none of them can
    fork any more, not even after all others of the run were killed. The kernel compares the limit with all processes
    of the user."""
    if os.getuid() == 0:
        raise ValueError("a process limit has no effect on root; run as an ordinary user")
    present = len(_own_pids())
    room = resource.getrlimit(resource.RLIMIT_NPROC)[0] - _PROCESS_RESERVE - present
    share = min(extra, (room - _PROCESS_MARGIN) // 2)
    if share < min(extra, _PROCESS_MINIMUM):
        raise ValueError(f"too many processes are running ({present}) to start another run")
    return present + share, present + 2 * share + _PROCESS_MARGIN


@cache
def _sysctl():
    read = ctypes.CDLL("/usr/lib/libSystem.B.dylib").sysctlbyname
    read.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
                     ctypes.c_size_t)
    read.restype = ctypes.c_int
    return read


def _memory_pressure() -> int:
    """As macOS reports it: 1 is normal, 2 a warning and 4 critical."""
    level, size = ctypes.c_int(), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    if _sysctl()(b"kern.memorystatus_vm_pressure_level", ctypes.byref(level), ctypes.byref(size), None, 0):
        raise OSError("cannot read the memory pressure")
    return level.value


def _shortage(policy: ExecPolicy) -> str:
    """What the host is too short of for a run to start or to go on, or an empty string."""
    for root in policy.write_roots:
        volume = os.statvfs(root)
        if volume.f_bavail * volume.f_frsize < policy.rlimits.free_space:
            return f"less than {policy.rlimits.free_space / 1024**3:.1f} GiB is free on the volume of {root}"
    return "the system is critically short of memory" if _memory_pressure() >= 4 else ""


class _Hunt:
    """Finds and kills the processes of one run.

    A process belongs to the run if its parent does. It does not if it is older than the launched process, or if the
    generation of its creator shows that a process outside the run created it. When neither is known, because its
    creator has ended, the markers decide. Asking for them is slow, above all while a run forks in a loop.
    """

    def __init__(self, markers: tuple[Path, Path], launched: quarantine.Identity | None):
        self.markers = markers
        self.launched = launched  # as it was before the command was released; if unknown, only the markers decide
        self.ours = {launched.number} if launched else set()
        self.others: set[int] = set()
        self.creators: set[int] = set()  # generations of others
        self.ended: set[int] = set()
        self.passed: set[int] = set()  # PIDs, which can be used again
        self.busy = False

    def _kill(self, pid: int, process: quarantine.Identity) -> bool:
        with suppress(OSError):  # every scan finds it again until the deadline
            return _signal_generation(pid, process.generation, signal.SIGKILL)
        return False

    def _claim(self, process: quarantine.Identity) -> bool:
        if process.number in self.ours or process.parent in self.ours:
            self.ours.add(process.number)
            return True
        return False

    def _foreign(self, process: quarantine.Identity) -> bool:
        if process.number in self.others or self.launched and (
            process.number < self.launched.number or process.creator < self.launched.generation
            or process.creator in self.creators
        ):
            self.others.add(process.number)
            self.creators.add(process.generation)
            return True
        return False

    def _pair(self, pid: int) -> tuple[int, int]:
        pair = _marker_pair(pid, self.markers)
        if pair == (0, 1):
            pair = _marker_pair(pid, self.markers)  # one that confines itself in between looks like this once
        return pair

    def _outside(self, pid: int, process: quarantine.Identity) -> bool:
        """Kill it unless the markers show that it does not belong to the run."""
        pair = self._pair(pid)
        if pair == (0, 1):
            if self._kill(pid, process):  # so it was this process that the markers were checked for
                self.ours.add(process.number)
            return False
        if quarantine._darwin_idversion(pid) != process.generation:
            return False
        if pair not in {(0, 0), (1, 1)}:
            raise OSError("unexpected Seatbelt marker result")
        self.others.add(process.number)
        return True

    def scan(self, deadline: float) -> bool:
        """Kill what is found of the run. True if there was nothing and nothing can have been missed: a process that
        had ended, or was not ready yet, when it was looked at may have a child that is not in the list.

        Every question to the kernel can take long while a run forks in a loop. A scan that cannot be the last one,
        because it or the one before found something, therefore leaves out the PIDs of processes it knows."""
        quick, busy = self.busy, False
        undecided = []
        for pid in _own_pids():
            if time.monotonic() >= deadline:
                raise OSError("process enumeration exceeded cleanup deadline")
            if (quick or busy) and pid in self.passed:
                continue
            process = quarantine._darwin_identity(pid, ended=True)
            if process is None:
                busy = True
            elif process.number in self.ended or not self._claim(process) and self._foreign(process):
                self.passed.add(pid)
            elif process.number in self.ours and self._kill(pid, process):
                busy = True
            else:
                undecided.append((process, pid))
        for process, pid in sorted(undecided):  # parents before their children
            if time.monotonic() >= deadline:
                raise OSError("process enumeration exceeded cleanup deadline")
            if self._claim(process):
                self._kill(pid, process)
            elif self._foreign(process) or quarantine._darwin_idversion(pid) and self._outside(pid, process):
                continue
            busy = True
            if quarantine._darwin_exited(pid):
                self.ended.add(process.number)  # its children are in the next list
        self.busy = busy
        return not (quick or busy)

    def remaining(self, deadline: float, *, stop: bool) -> list[int]:
        """Without the original launch identity, require fresh marker evidence for each generation."""
        found = []
        self.busy = False
        for pid in _own_pids():
            if time.monotonic() >= deadline:
                raise OSError("process enumeration exceeded cleanup deadline")
            generation = quarantine._darwin_idversion(pid)
            if generation is None:
                self.busy |= not quarantine._darwin_exited(pid)
                continue
            pair = self._pair(pid)
            if quarantine._darwin_idversion(pid) != generation:
                self.busy = True
            elif pair == (0, 1):
                found.append(pid)
                if stop:
                    _signal_generation(pid, generation, signal.SIGKILL)
            elif pair not in {(0, 0), (1, 1)}:
                raise OSError("unexpected Seatbelt marker result")
        return sorted(found)


def _marker_prefix(execution_id: str) -> str:
    return f".markers-{execution_id}-"


def leftovers(record: quarantine.Record, *, stop: bool = False, release: bool = False) -> tuple[Path, list[int]]:
    """Inspect a single execution, optionally stopping it or checking that it can be released."""
    if sys.platform != "darwin":
        raise ValueError("sandbox process inspection requires macOS")
    if record.worktree is None or not quarantine.EXECUTION_ID.fullmatch(record.path.stem):
        raise quarantine.NoMarkers("unreadable or invalid execution record")
    if stop and (record.state != "quarantined" or quarantine.process_start(record.owner_pid) == record.owner_start):
        raise ValueError("execution owner is still alive")
    directory = record.path.parent
    quarantine._directory(directory)
    prefix = _marker_prefix(record.path.stem)
    # mkdtemp adds eight characters. An execution id can itself contain hyphens.
    matches = [path for path in directory.iterdir() if path.name.startswith(prefix)
               and len(path.name) == len(prefix) + 8]
    if len(matches) != 1:
        raise quarantine.NoMarkers("marker directory is missing" if not matches else "ambiguous marker directories")
    marker_dir = matches[0]
    try:
        quarantine._directory(marker_dir)
        markers = marker_dir / "allow", marker_dir / "deny"
        for marker in markers:
            info = marker.lstat()
            if not stat.S_ISREG(info.st_mode) or not quarantine._private(info, 0o600):
                raise ValueError("invalid marker")
    except (OSError, ValueError) as exc:
        raise quarantine.NoMarkers("markers are missing or not private to the user") from exc
    hunt = _Hunt(markers, None)
    deadline = time.monotonic() + _CLEANUP_SECONDS
    empty = 0
    while time.monotonic() < deadline:
        found = hunt.remaining(deadline, stop=stop)
        if not stop and (found or not release):
            return marker_dir, found
        empty = 0 if found or hunt.busy else empty + 1
        if empty == 2:
            return marker_dir, []
        time.sleep(0.01)
    raise OSError("could not confirm that sandbox processes ended before the cleanup deadline")


@contextmanager
def _full(processes: int) -> Iterator[subprocess.Popen]:
    """Keep the user at this number of processes, with some that have ended and are not reaped."""
    filler = subprocess.Popen([str(_PYTHON), "-I", "-S", "-c", _FILLER, str(processes)], cwd="/", env={},
                              stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              start_new_session=True)
    try:
        yield filler
    finally:
        filler.kill()
        filler.stdin.close()
        filler.wait()


class _Child:
    def __init__(self, process: subprocess.Popen):
        self.process = process
        self.launched: quarantine.Identity | None = None
        self.status_lost = False

    def reap(self) -> bool:
        if self.status_lost or self.process.returncode is not None:
            return True
        try:
            pid, status = os.waitpid(self.process.pid, os.WNOHANG)
        except ChildProcessError:
            self.status_lost = True
            self.process.returncode = -1  # keeps Popen from waiting on a PID that is no longer ours
            return True
        if pid == 0:
            return False
        self.process.returncode = os.waitstatus_to_exitcode(status)
        return True

    def signal(self, sig: int) -> None:
        # Other code in this process may reap the child at any time. It is still unreaped after
        # the generation was read, so that generation is the child's and never a successor's.
        version = quarantine._darwin_idversion(self.process.pid)
        if version is not None and not self.reap():
            _signal_generation(self.process.pid, version, sig)


def _cleanup(child: _Child, markers: tuple[Path, Path], full: int) -> str:
    deadline = time.monotonic() + _CLEANUP_SECONDS
    failure = ""
    try:
        if not child.reap():
            grace = min(deadline, time.monotonic() + 0.2)
            try:
                child.signal(signal.SIGTERM)
            except OSError as exc:
                failure = str(exc)
            while time.monotonic() < grace and not child.reap():
                time.sleep(0.025)
    except OSError as exc:
        failure = str(exc)
    hunt = _Hunt(markers, child.launched)
    empty = 0
    filler = None
    fill_at = time.monotonic() + _FILL_SECONDS
    with ExitStack() as stack:
        while time.monotonic() < deadline:
            pause = True
            try:
                exited = child.reap()
                if not exited:
                    try:
                        child.signal(signal.SIGKILL)
                    except OSError as exc:
                        failure = str(exc)
                pause = nothing = hunt.scan(deadline)
                empty = empty + 1 if exited and nothing else 0
                if empty == 2:
                    return failure
            except OSError as exc:
                failure = str(exc)
                empty = 0
            # A killed process makes room for a new one, and killing alone may never come to an end. Without room no
            # process of the run can fork, whatever else it does.
            if time.monotonic() >= fill_at:
                if filler is None or filler.poll() is not None:
                    with suppress(OSError):  # the run may have used up something else: try again
                        filler = stack.enter_context(_full(full))
                fill_at = time.monotonic() + _FILL_SECONDS
            if pause:
                time.sleep(0.01)
    return failure or "sandbox processes survived the cleanup deadline"


def _pipe(stack: ExitStack):
    left, right = os.pipe()
    return stack.enter_context(os.fdopen(left, "rb", buffering=0)), stack.enter_context(
        os.fdopen(right, "wb", buffering=0)
    )


def _await_ack(fd: int, deadline: float, cancel: Cancellation | None) -> bool:
    with selectors.PollSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while (remaining := deadline - time.monotonic()) > 0:
            if cancel is not None and cancel.is_set():
                return False
            if selector.select(min(remaining, 0.025)):
                return os.read(fd, 2) == b"A"
    return False


def _watch_exec(queue, pid: int) -> None:
    queue.control([select.kevent(pid, filter=select.KQ_FILTER_PROC, flags=select.KQ_EV_ADD,
                                fflags=select.KQ_NOTE_EXEC | select.KQ_NOTE_EXIT)], 0, 0)


def _did_exec(queue) -> bool:
    return any(event.fflags & select.KQ_NOTE_EXEC for event in queue.control(None, 2, 0))


def _wait(child: _Child, queue, deadline: float, cancel: Cancellation | None,
          policy: ExecPolicy) -> tuple[Status, str, bool]:
    started = False
    while True:
        exited = child.reap()
        started = _did_exec(queue) or started
        if exited:
            return ("completed", "", True) if started else ("blocked", "could not verify command exec", False)
        if cancel is not None and cancel.is_set():
            return "cancelled", "", started
        if time.monotonic() >= deadline:
            return "timeout", "", started
        if short := _shortage(policy):
            return "blocked", f"stopped: {short}", started
        time.sleep(0.01)


def _launch(request: ExecRequest, profile: str, processes: int, ack: int, release: int) -> subprocess.Popen:
    limits = request.policy.rlimits
    python = str(_PYTHON)
    argv = [
        python, "-I", "-S", "-c", _LAUNCHER, "0", str(limits.open_files), str(limits.file_size), str(processes),
        SANDBOX_EXEC, "-p", profile, "/bin/sh", "-c", _TRAMPOLINE, "sandbox-trampoline",
        python, "-I", "-S", "-c", _EXEC_SHIM, str(ack), str(release), str(request.cwd),
        json.dumps(dict(request.policy.env)), *request.argv,
    ]
    return subprocess.Popen(argv, cwd="/", env={}, start_new_session=True, close_fds=True,
                            pass_fds=(ack, release), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def _execute(request: ExecRequest, cancel: Cancellation | None, start: float,
             verify: Callable[[], None] | None = None) -> ExecResult:
    digest = policy_hash(request.policy)
    result = ExecResult("blocked", backend="seatbelt", policy_hash=digest)
    runtime = _runtime()
    internal_roots = (*runtime, *(Path(path) for path in (*_SYSTEM_EXEC, *_SYSTEM_READ)))
    protected = (*(step for path in (_INVOKED_PYTHON, Path(sys.prefix), _PACKAGE) for step in _traversed(path)),
                 _PYTHON, *runtime)
    if any(overlaps(request.record_directory, path) for path in internal_roots) or any(
        overlaps(write, path) for write in request.policy.write_roots for path in protected
    ):
        return replace(result, reason="record directory or write root overlaps trusted launcher files")
    record = quarantine.begin(request.record_directory, request.worktree, request.execution_id, digest,
                              write_roots=request.policy.write_roots, cancel=cancel,
                              project_directory=request.project_directory)
    result = replace(result, admitted=True)
    cleanup_reason = ""
    marker_dir = None
    try:
        if verify is not None:
            verify()
        _scan_write_roots(request.policy.write_roots)
        if cancel is not None and cancel.is_set():
            raise _Cancelled
        if short := _shortage(request.policy):
            raise ValueError(f"stopped: {short}")
        processes, full = _process_limits(request.policy.rlimits.processes)
        marker_dir = Path(tempfile.mkdtemp(prefix=_marker_prefix(request.execution_id), dir=request.record_directory))
        markers = marker_dir / "allow", marker_dir / "deny"
        for path in markers:
            path.touch(mode=0o600, exist_ok=False)
        profile = render_profile(request.policy, markers, runtime)
        output = _Output(request.policy.output_cap)
        with ExitStack() as stack:
            ack_in, ack_out = _pipe(stack)
            release_in, release_out = _pipe(stack)
            queue = stack.enter_context(closing(select.kqueue()))
            released = started = False
            child = None
            cleanup_reason = "cleanup did not complete"
            try:
                process = _launch(request, profile, processes, ack_out.fileno(), release_in.fileno())
                child = _Child(process)
                stack.enter_context(process.stdout)
                launched = quarantine._darwin_identity(process.pid, ended=True)
                if launched and launched.creator == quarantine._darwin_idversion(os.getpid()):
                    child.launched = launched  # before macOS 15.4 the kernel does not tell the creator
                ack_out.close()
                release_in.close()
                output.start(process.stdout.fileno())
                process.stdout.close()
                deadline = time.monotonic() + request.policy.timeout
                startup_deadline = min(deadline, time.monotonic() + _STARTUP_SECONDS)
                acknowledged = _await_ack(ack_in.fileno(), startup_deadline, cancel)
                if cancel is not None and cancel.is_set():
                    result = replace(result, status="cancelled", reason="cancelled before release")
                elif not acknowledged:
                    result = replace(result, reason="sandbox trampoline did not acknowledge")
                elif _marker_pair(process.pid, markers) != (0, 1):
                    result = replace(result, reason="sandbox marker check failed")
                elif child.launched is None:
                    result = replace(result, reason="cannot tell which process created another: needs macOS 15.4")
                else:
                    _watch_exec(queue, process.pid)
                    if cancel is not None and cancel.is_set():
                        result = replace(result, status="cancelled", reason="cancelled before release")
                    elif time.monotonic() >= startup_deadline:
                        result = replace(result, reason="sandbox startup expired before release")
                    else:
                        release_out.write(b"R")
                        released = True
                        release_out.close()
                        status, reason, started = _wait(child, queue, deadline, cancel, request.policy)
                        result = replace(result, status=status, reason=reason)
            except Exception as exc:
                if child is None:
                    cleanup_reason = ""
                result = replace(result, reason=f"sandbox execution failed ({type(exc).__name__})")
            finally:
                try:
                    release_out.close()
                    if child is not None:
                        cleanup_reason = _cleanup(child, markers, full)
                    if released:
                        started = _did_exec(queue) or started
                except Exception:
                    cleanup_reason = cleanup_reason or "could not complete sandbox cleanup"
                finally:
                    if child is not None and child.status_lost:
                        lost = "sandbox child exit status was lost"
                        if result.reason.startswith("stopped:"):
                            lost = f"{result.reason} ({lost})"
                        result = replace(result, status="blocked", exit_code=None, reason=lost)
                    elif started:
                        result = replace(result, exit_code=process.returncode)
                    result = output.finish(result)
                    if child is not None and not output.eof:
                        # Something still holds the pipe, whatever the process scan said.
                        cleanup_reason = cleanup_reason or "a process may still hold the command's output"
    except _Cancelled:
        result = replace(result, status="cancelled")
    except (OSError, ValueError) as exc:
        result = replace(result, reason=str(exc))
    finally:
        try:
            quarantine.finish(record, reason=cleanup_reason)
        except Exception as exc:
            cleanup_reason = f"could not persist the execution cleanup state ({exc})"
        if marker_dir is not None and not cleanup_reason:
            with suppress(OSError):
                for path in marker_dir.iterdir():
                    path.unlink()
                marker_dir.rmdir()
    if cleanup_reason:
        if result.reason.startswith("stopped:"):
            cleanup_reason = f"{result.reason} ({cleanup_reason})"
        elif result.reason:
            cleanup_reason = f"{cleanup_reason} ({result.reason})"
        result = replace(result, status="blocked", reason=cleanup_reason, quarantined=True)
    return replace(result, duration=time.monotonic() - start)


def run(request: ExecRequest, *, cancel: Cancellation | None = None,
        verify: Callable[[], None] | None = None) -> ExecResult:
    start = time.monotonic()
    digest = ""
    quarantined = False
    try:
        request = validate_request(request)
        digest = policy_hash(request.policy)
        blocking = quarantine.check(request.record_directory, request.worktree, write_roots=request.policy.write_roots)
        if blocking:
            quarantined = any(record.state == "quarantined" for record in blocking)
            ids = ", ".join(record.path.stem for record in blocking)
            reason = f"write scope has an active or quarantined execution record ({ids})"
        elif cancel is not None and cancel.is_set():
            return ExecResult("cancelled", backend="seatbelt", policy_hash=digest, duration=time.monotonic() - start)
        elif available():
            return _execute(request, cancel, start, verify)
        else:
            reason = "Seatbelt is unavailable or its self-test failed"
            if _SELF_TEST_FAILURE:
                reason += f" ({_SELF_TEST_FAILURE})"
    except quarantine.AdmissionCancelled:
        return ExecResult("cancelled", backend="seatbelt", policy_hash=digest, duration=time.monotonic() - start)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        reason = str(exc)
    return ExecResult("blocked", backend="seatbelt", policy_hash=digest, reason=reason, quarantined=quarantined,
                      duration=time.monotonic() - start)


_SELF_TEST = """\
import errno
import socket
import sys
from pathlib import Path

def denied(action):
    try:
        action()
    except OSError as error:
        assert error.errno in (errno.EACCES, errno.EPERM), error
    else:
        raise AssertionError("operation was allowed")

def connect():
    with socket.socket() as client:
        client.connect(("127.0.0.1", int(sys.argv[3])))

inside, outside = Path(sys.argv[1]), Path(sys.argv[2])
assert inside.read_bytes() == b"inside"
inside.write_bytes(b"written")
assert inside.read_bytes() == b"written"
denied(outside.read_bytes)
denied(lambda: outside.write_bytes(b"unexpected"))
denied(connect)
print("sandbox self-test passed")
"""


def _self_test() -> str:
    """Return why the self-test failed, or an empty string."""
    with tempfile.TemporaryDirectory(prefix="ah-seatbelt-") as temporary, socket.socket() as listener:
        root = Path(temporary).resolve(strict=True)
        worktree = root / "tree"
        worktree.mkdir()
        inside, outside = worktree / "inside", root / "outside"
        inside.write_bytes(b"inside")
        outside.write_bytes(b"outside")
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(2)
        host, port = listener.getsockname()
        with socket.create_connection((host, port), timeout=2), listener.accept()[0]:
            pass
        request = validate_request(ExecRequest(
            (str(_PYTHON), "-I", "-S", "-c", _SELF_TEST, str(inside), str(outside), str(port)),
            worktree, ExecPolicy(write_roots=(worktree,), timeout=5), uuid.uuid4().hex, root / "records",
        ))
        result = _execute(request, None, time.monotonic())
        if result.status != "completed" or result.exit_code != 0:
            return f"{result.status}, exit {result.exit_code}, {result.reason} {result.output[-500:]!r}"
        if not result.output.endswith(b"sandbox self-test passed\n"):
            return "the probe did not report success"
        if inside.read_bytes() != b"written" or outside.read_bytes() != b"outside":
            return "the probe's files do not match its report"
        return ""
