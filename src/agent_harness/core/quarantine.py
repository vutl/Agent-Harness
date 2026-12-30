"""Durable records for worktrees that may still have a live sandbox execution."""

import ctypes
import errno
import fcntl
import json
import os
import re
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Literal, NamedTuple

from .cancel import Cancellation
from .sandbox import EXECUTION_ID, follow, overlaps, path_text

State = Literal["running", "clean", "quarantined", "released"]
_MAX_RECORD = 32 * 1024
_LOCK_SECONDS = 5
_PROJECT_LOCK_SECONDS = 30
_project_locks = threading.local()
_START_TIME = re.compile(r"(?:[0-9]+\.[0-9]{6}|[a-f0-9-]{36}:[0-9]+)")


class _ProcBSDInfo(ctypes.Structure):
    # Darwin's proc_bsdinfo from sys/proc_info.h.
    _fields_ = (
        ("flags", ctypes.c_uint32), ("status", ctypes.c_uint32), ("pid_fields", ctypes.c_uint32 * 3),
        ("uid", ctypes.c_uint32), ("gid", ctypes.c_uint32), ("ruid", ctypes.c_uint32),
        ("credentials", ctypes.c_uint32 * 4), ("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32),
        ("bookkeeping", ctypes.c_uint32 * 6), ("seconds", ctypes.c_uint64), ("microseconds", ctypes.c_uint64),
    )


class _ProcShortBSDInfo(ctypes.Structure):
    _fields_ = (
        ("process", ctypes.c_uint32 * 3), ("status", ctypes.c_uint32),
        ("comm", ctypes.c_char * 16), ("flags", ctypes.c_uint32),
        ("uid", ctypes.c_uint32), ("gid", ctypes.c_uint32), ("ruid", ctypes.c_uint32),
        ("credentials", ctypes.c_uint32 * 4),
    )


class _ProcUniqueIdentifierInfo(ctypes.Structure):
    _fields_ = (
        ("uuid", ctypes.c_ubyte * 16), ("uniqueid", ctypes.c_uint64), ("parent_uniqueid", ctypes.c_uint64),
        ("idversion", ctypes.c_uint32), ("original_parent_idversion", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 2),
    )


@cache
def _libproc() -> ctypes.CDLL:
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    lib.proc_pidinfo.restype = ctypes.c_int
    lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    lib.proc_listpids.restype = ctypes.c_int
    return lib


def _darwin_info(pid: int, flavor: int, info, arg: int = 0) -> bool:
    ctypes.set_errno(0)
    size = _libproc().proc_pidinfo(pid, flavor, arg, ctypes.byref(info), ctypes.sizeof(info))
    if size == ctypes.sizeof(info):
        return True
    if size <= 0 and ctypes.get_errno() == errno.ESRCH:
        return False
    raise OSError(f"cannot read process identity for PID {pid}")


class Identity(NamedTuple):
    """The kernel counts numbers and generations up and uses none twice. A process keeps its number. An exec gives it
    a new generation, and the number of its parent at that time, which for an orphan is launchd. The generation that
    its creator had when it created the process never changes."""

    number: int
    parent: int
    generation: int
    creator: int


def _darwin_identity(pid: int, *, ended: bool = False) -> Identity | None:
    """With `ended`, also of a process that is exiting or was not reaped yet."""
    info = _ProcUniqueIdentifierInfo()
    if not _darwin_info(pid, 17, info, int(ended)):  # PROC_PIDUNIQIDENTIFIERINFO
        return None
    return Identity(info.uniqueid, info.parent_uniqueid, info.idversion, info.original_parent_idversion)


def _darwin_idversion(pid: int) -> int | None:
    identity = _darwin_identity(pid)
    return None if identity is None else identity.generation


def _darwin_exited(pid: int) -> bool:
    """It has ended for good. Before that, an exiting process can still finish the system calls of its threads."""
    info = _ProcShortBSDInfo()
    return _darwin_info(pid, 13, info, 1) and info.status == 5  # PROC_PIDT_SHORTBSDINFO with zombies, SZOMB


def _start(info: _ProcBSDInfo) -> str:
    if not info.seconds:
        raise OSError("process start time is unavailable")
    return f"{info.seconds}.{info.microseconds:06d}"


def process_start(pid: int) -> str | None:
    if sys.platform == "darwin":
        info = _ProcBSDInfo()
        return _start(info) if _darwin_info(pid, 3, info) and info.status != 5 else None  # PROC_PIDTBSDINFO, SZOMB
    if sys.platform == "linux":
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except FileNotFoundError:
            return None
        if fields[0] in {"Z", "X"}:
            return None
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot_id}:{fields[19]}"  # starttime, field 22
    raise OSError("process identity API unavailable")


@dataclass(frozen=True)
class Record:
    path: Path
    worktree: Path | None
    state: State
    owner_pid: int = 0
    owner_start: str = ""
    policy_hash: str = ""
    reason: str = ""
    scope: tuple[tuple[Path, int], ...] | None = None  # None when the full scope is unknown


class NoMarkers(ValueError):
    """Nothing can tell which processes belong to an execution: it ended before it had markers, or they are unsafe."""


class AdmissionCancelled(Exception):
    pass


def _private(stat_result: os.stat_result, mode: int) -> bool:
    return stat_result.st_uid == os.getuid() and stat.S_IMODE(stat_result.st_mode) == mode


def _directory(directory: Path) -> None:
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or not _private(info, 0o700):
        raise ValueError("execution record directory must be owned by the caller with mode 0700")


@contextmanager
def _locked(directory: Path, cancel: Cancellation | None = None) -> Iterator[None]:
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        pass
    _directory(directory)
    with _file_lock(directory / ".lock", _LOCK_SECONDS, "execution record", cancel):
        yield


@contextmanager
def project_lock(directory: Path, cancel: Cancellation | None = None) -> Iterator[None]:
    """Serialize admission and worktree changes for one project, with same-thread nesting."""
    key = (os.getpid(), directory)
    held = _project_locks.__dict__.setdefault("held", set())
    if key in held:
        yield
        return
    with _file_lock(directory / ".admission.lock", _PROJECT_LOCK_SECONDS, "sandbox admission", cancel):
        held.add(key)
        try:
            yield
        finally:
            held.remove(key)


@contextmanager
def _file_lock(path: Path, seconds: float, description: str, cancel: Cancellation | None) -> Iterator[None]:
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not _private(info, 0o600):
            raise ValueError(f"invalid {description} lock")
        deadline = time.monotonic() + seconds
        while True:
            if cancel is not None and cancel.is_set():
                raise AdmissionCancelled
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{description} lock acquisition timed out")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(min(0.025, remaining))
        yield
    finally:
        os.close(fd)


def _write(record: Record) -> None:
    data = asdict(record)
    del data["path"]
    data["worktree"] = str(record.worktree) if record.worktree is not None else None
    if record.scope is not None:
        data["scope"] = [(str(path), inode) for path, inode in record.scope]
    raw = json.dumps(data, sort_keys=True).encode()
    if len(raw) > _MAX_RECORD:
        raise ValueError("execution record exceeds size limit")
    directory = record.path.parent
    fd, temporary = tempfile.mkstemp(prefix=".record-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(raw)
            file.flush()
            _sync(file.fileno())
        os.replace(temporary, record.path)
        _sync_directory(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _sync(fd: int) -> None:
    os.fsync(fd)
    if sys.platform == "darwin":
        # Darwin's fsync may leave data in the drive cache, which a power loss drops. Some
        # filesystems do not support the full flush; the plain one has succeeded by then.
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        except OSError as exc:
            if exc.errno not in {errno.ENOTSUP, errno.EINVAL, errno.ENOTTY}:
                raise


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _sync(fd)
    finally:
        os.close(fd)


def _record_path(path) -> Path:
    if not isinstance(path, str):
        raise ValueError("invalid scope path")
    parsed = Path(path_text(path))
    if not parsed.is_absolute() or ".." in parsed.parts or str(parsed) != path:
        raise ValueError("invalid scope path")
    return parsed


def _read(path: Path) -> Record:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or not _private(info, 0o600) or info.st_size > _MAX_RECORD:
                raise ValueError("unsafe record file")
            data = json.loads(file.read(_MAX_RECORD + 1))
        if not isinstance(data, dict):
            raise ValueError("invalid record fields")
        scope_data = data.pop("scope", None)
        if set(data) != {"worktree", "state", "owner_pid", "owner_start", "policy_hash", "reason"}:
            raise ValueError("unexpected record fields")
        owner = data["owner_pid"]
        state = data["state"]
        tree = None if data["worktree"] is None else _record_path(data["worktree"])
        start, digest, reason = data["owner_start"], data["policy_hash"], data["reason"]
        if not (state in ("running", "clean", "quarantined", "released")
                and isinstance(reason, str) and type(owner) is int and 0 <= owner < (1 << 31)
                and isinstance(start, str) and isinstance(digest, str)):
            raise ValueError("invalid record fields")
        if state != "released" and (
            tree is None or not owner or not _START_TIME.fullmatch(start) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("missing execution identity")
        scope = None
        if scope_data is not None:
            if not isinstance(scope_data, list) or not scope_data:
                raise ValueError("invalid record scope")
            scope = tuple((_record_path(root), inode) for root, inode in scope_data)
            if scope[0][0] != tree or any(type(inode) is not int or inode <= 0 for _, inode in scope):
                raise ValueError("invalid record scope")
        return Record(path, tree, state, owner, start, digest, reason, scope)
    except (OSError, ValueError, TypeError, RecursionError):
        # An unreadable record has unknown scope and blocks every tree in this directory.
        return Record(path, None, "quarantined", reason="unreadable or malformed execution record")


def _blocking(record: Record) -> Record:
    if record.state == "running":
        try:
            if process_start(record.owner_pid) == record.owner_start:
                return record
        except (OSError, ValueError, IndexError):
            pass
        return replace(record, state="quarantined", reason="execution owner is gone or cannot be identified")
    return record


def _gone(path: Path) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        pass  # it may still be there
    return False


def _records(directory: Path) -> list[Record]:
    """Every record. A directory that cannot be read gives one record of unknown scope."""
    try:
        _directory(directory)
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return [Record(directory, None, "quarantined", reason="execution record directory is unsafe or unreadable")]
    try:
        paths = sorted(path for path in directory.iterdir() if path.suffix == ".json")
    except OSError:
        return [Record(directory, None, "quarantined", reason="execution record directory cannot be listed")]
    # An admission deletes clean records, perhaps since the listing: a name that is gone blocks nothing.
    return [record for path in paths if (record := _read(path)).worktree is not None or not _gone(path)]


def _overlapping(records: list[Record], worktree: Path, write_roots: tuple[Path, ...]) -> list[Record]:
    # Also as given: a link put there since must not hide the record of what was there.
    roots = {root for path in map(Path, (worktree, *write_roots))
             for root in (path.absolute(), follow(path, missing=True))}
    inodes = set()
    for path in {parent for root in roots for parent in (root, *root.parents)}:
        try:
            info = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if stat.S_ISDIR(info.st_mode):
            inodes.add(info.st_ino)
    return [_blocking(record) for record in records if record.state in ("running", "quarantined")
            and (record.scope is None or any(inode in inodes or any(overlaps(root, recorded) for root in roots)
                                             for recorded, inode in record.scope))]


def check(directory: Path, worktree: Path, *, write_roots: tuple[Path, ...] = ()) -> list[Record]:
    """Return overlapping active or quarantined executions, including records of unknown scope."""
    return _overlapping(_records(Path(directory)), worktree, write_roots)


def blocking_records(directory: Path) -> list[Record]:
    """All reservations and quarantines, including running records whose owner has disappeared."""
    return [_blocking(record) for record in _records(directory) if record.state in ("running", "quarantined")]


def _inode(root: Path) -> int:
    """Of a directory that the policy grants. The record must name that path and not what a link leads to."""
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or follow(root) != root:
        raise ValueError(f"write scope {root} must be a directory and not lead through a symlink")
    return info.st_ino


def begin(directory: Path, worktree: Path, execution_id: str, policy_hash: str, *,
          write_roots: tuple[Path, ...] = (), cancel: Cancellation | None = None,
          project_directory: Path | None = None) -> Record:
    if not EXECUTION_ID.fullmatch(execution_id):
        raise ValueError("invalid execution id")
    roots = tuple(dict.fromkeys((worktree, *write_roots)))
    state_directory = directory.resolve()
    if any(overlaps(state_directory, root) for root in roots):
        raise ValueError("execution record directory overlaps the write scope")
    admission = nullcontext() if project_directory is None else project_lock(project_directory, cancel)
    with admission, _locked(directory, cancel):
        records = _records(directory)
        if _overlapping(records, worktree, roots[1:]):
            raise ValueError("write scope has an active or quarantined execution record")
        path = directory / f"{execution_id}.json"
        if os.path.lexists(path):
            raise ValueError("execution id already has a record")
        pid = os.getpid()
        start = process_start(pid)
        if start is None:
            raise OSError("cannot identify execution owner")
        scope = tuple((root, _inode(root)) for root in roots)
        record = Record(path, worktree, "running", pid, start, policy_hash, scope=scope)
        # Clean records have served their purpose. Kept, they would slow down every later admission.
        for old in records:
            if old.state == "clean":
                with suppress(OSError):
                    old.path.unlink()
        # The record directory itself may have been created by this call.
        _sync_directory(directory.parent)
        try:
            _write(record)
        except BaseException:
            # Nothing has run. A record left here would block the scope while this process lives.
            path.unlink(missing_ok=True)
            raise
        return record


def finish(record: Record, *, reason: str = "") -> None:
    with _locked(record.path.parent):
        if record.state != "running" or _read(record.path) != record:
            raise ValueError("execution record changed during the run")
        if reason:
            _write(replace(record, state="quarantined", reason=reason))
        else:
            try:
                _write(replace(record, state="clean", reason=""))
            except Exception:
                with suppress(Exception):
                    _write(replace(record, state="quarantined", reason="could not persist clean execution state"))
                raise


def release(record: Record, note: str) -> None:
    """Explicitly release a quarantined record and retain the decision on disk."""
    if not note.strip() or record.path.suffix != ".json":
        raise ValueError("release requires an execution record and a note")
    with _locked(record.path.parent):
        current = _blocking(_read(record.path))
        if current.state != "quarantined" or current != record:
            raise ValueError("execution record is no longer quarantined or has changed")
        _write(replace(current, state="released", reason=note))
