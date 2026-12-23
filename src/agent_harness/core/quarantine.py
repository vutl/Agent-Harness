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
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Literal

from .sandbox import EXECUTION_ID, overlaps, path_text

State = Literal["running", "clean", "quarantined", "released"]
_MAX_RECORD = 32 * 1024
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
        ("process", ctypes.c_uint32 * 4), ("comm", ctypes.c_char * 16), ("flags", ctypes.c_uint32),
        ("uid", ctypes.c_uint32), ("gid", ctypes.c_uint32), ("ruid", ctypes.c_uint32),
        ("credentials", ctypes.c_uint32 * 4),
    )


@cache
def _libproc() -> ctypes.CDLL:
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    lib.proc_pidinfo.restype = ctypes.c_int
    lib.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.proc_listallpids.restype = ctypes.c_int
    return lib


def _darwin_info(pid: int, flavor: int, info) -> bool:
    ctypes.set_errno(0)
    size = _libproc().proc_pidinfo(pid, flavor, 0, ctypes.byref(info), ctypes.sizeof(info))
    if size == ctypes.sizeof(info):
        return True
    if size <= 0 and ctypes.get_errno() == errno.ESRCH:
        return False
    raise OSError(f"cannot read process identity for PID {pid}")


def _darwin_credentials(pid: int) -> tuple[int, int] | None:
    info = _ProcShortBSDInfo()
    if _darwin_info(pid, 13, info):  # PROC_PIDT_SHORTBSDINFO, available across users
        return info.uid, info.ruid
    return None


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


def _private(stat_result: os.stat_result, mode: int) -> bool:
    return stat_result.st_uid == os.getuid() and stat.S_IMODE(stat_result.st_mode) == mode


def _directory(directory: Path) -> None:
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or not _private(info, 0o700):
        raise ValueError("execution record directory must be owned by the caller with mode 0700")


@contextmanager
def _locked(directory: Path) -> Iterator[None]:
    try:
        directory.mkdir(mode=0o700)
    except FileExistsError:
        pass
    _directory(directory)
    fd = os.open(directory / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not _private(info, 0o600):
            raise ValueError("invalid execution record lock")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write(record: Record) -> None:
    data = asdict(record)
    del data["path"]
    data["worktree"] = str(record.worktree) if record.worktree is not None else None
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
        with suppress(OSError):
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _sync(fd)
    finally:
        os.close(fd)


def _read(path: Path) -> Record:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or not _private(info, 0o600) or info.st_size > _MAX_RECORD:
                raise ValueError("unsafe record file")
            data = json.loads(file.read(_MAX_RECORD + 1))
        if set(data) != {"worktree", "state", "owner_pid", "owner_start", "policy_hash", "reason"}:
            raise ValueError("unexpected record fields")
        owner = data["owner_pid"]
        state = data["state"]
        tree = data["worktree"]
        start, digest, reason = data["owner_start"], data["policy_hash"], data["reason"]
        if not (state in ("running", "clean", "quarantined", "released")
                and isinstance(reason, str) and type(owner) is int and 0 <= owner < (1 << 31)
                and isinstance(start, str) and isinstance(digest, str)
                and (tree is None or isinstance(tree, str) and Path(tree).is_absolute() and "\0" not in tree)):
            raise ValueError("invalid record fields")
        if tree is not None and (".." in Path(tree).parts or path_text(tree) != str(Path(tree))):
            raise ValueError("invalid worktree path")
        if state != "released" and (
            tree is None or not owner or not _START_TIME.fullmatch(start) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("missing execution identity")
        return Record(path, None if tree is None else Path(tree), state, owner, start, digest, reason)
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


def check(directory: Path, worktree: Path) -> list[Record]:
    """Return overlapping active or quarantined executions, including records of unknown scope."""
    directory = Path(directory)
    tree = Path(worktree).resolve()
    try:
        _directory(directory)
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return [Record(directory, None, "quarantined", reason="execution record directory is unsafe or unreadable")]
    try:
        records = sorted(path for path in directory.iterdir() if path.suffix == ".json")
    except OSError:
        return [Record(directory, None, "quarantined", reason="execution record directory cannot be listed")]
    return [_blocking(record) for path in records if (record := _read(path)).state in ("running", "quarantined")
            and (record.worktree is None or overlaps(record.worktree, tree))]


def begin(directory: Path, worktree: Path, execution_id: str, policy_hash: str) -> Record:
    if not EXECUTION_ID.fullmatch(execution_id):
        raise ValueError("invalid execution id")
    worktree = worktree.resolve()
    if overlaps(directory.resolve(), worktree):
        raise ValueError("execution record directory overlaps the worktree")
    with _locked(directory):
        if check(directory, worktree):
            raise ValueError("worktree has an active or quarantined execution record")
        path = directory / f"{execution_id}.json"
        if os.path.lexists(path):
            raise ValueError("execution id already has a record")
        pid = os.getpid()
        start = process_start(pid)
        if start is None:
            raise OSError("cannot identify execution owner")
        record = Record(path, worktree, "running", pid, start, policy_hash)
        # The record directory itself may have been created by this call.
        _sync_directory(directory.parent)
        _write(record)
        return record


def finish(record: Record, *, reason: str = "") -> None:
    with _locked(record.path.parent):
        if record.state != "running" or _read(record.path) != record:
            raise ValueError("execution record changed during the run")
        _write(replace(record, state="quarantined" if reason else "clean", reason=reason))


def release(record: Record, note: str) -> None:
    """Explicitly release a quarantined record and retain the decision on disk."""
    if not note.strip() or record.path.suffix != ".json":
        raise ValueError("release requires an execution record and a note")
    with _locked(record.path.parent):
        current = _blocking(_read(record.path))
        if current.state != "quarantined" or current != record:
            raise ValueError("execution record is no longer quarantined or has changed")
        _write(replace(current, state="released", reason=note))
