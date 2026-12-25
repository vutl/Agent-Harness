"""Policy and results for isolated execution. No host fallback."""

import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol

Status = Literal["completed", "timeout", "cancelled", "blocked"]
EXECUTION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


@dataclass(frozen=True)
class RLimits:
    open_files: int = 256
    file_size: int = 64 * 1024 * 1024
    # How many processes the run may add to those the user has when it starts.
    processes: int = 256
    # Less free space than this on a volume with a write root blocks the run, or ends it.
    free_space: int = 0


@dataclass(frozen=True)
class ExecPolicy:
    # The caller trusts read roots. Deny rules match by path, so another name of a denied file
    # inside a read root remains readable.
    read_roots: tuple[Path, ...] = ()
    write_roots: tuple[Path, ...] = ()
    deny_roots: tuple[Path, ...] = ()
    # Grants nothing. What no other rule grants in here looks missing (ENOENT) instead of forbidden, so
    # that a tool which searches parent directories for its configuration carries on. May contain other roots.
    hidden_roots: tuple[Path, ...] = ()
    # Opening the network is a separate permission that no one has yet. An unrestricted rule would
    # also reach Unix sockets (container daemons, credential agents), which is a way out.
    network: Literal["deny"] = "deny"
    env: Mapping[str, str] = field(default_factory=dict)
    timeout: float = 120
    output_cap: int = 64 * 1024
    rlimits: RLimits = field(default_factory=RLimits)

    def __post_init__(self):
        for name in ("read_roots", "write_roots", "deny_roots", "hidden_roots"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))


@dataclass(frozen=True)
class ExecRequest:
    argv: tuple[str, ...]
    cwd: Path
    policy: ExecPolicy
    execution_id: str
    # Runs exclude each other, and see each other's quarantine, only within one record directory.
    # Every caller of the same user must pass the same one.
    record_directory: Path
    run_label: str = ""
    role_label: str = ""
    worktree: Path | None = None  # supply the tree explicitly when cwd is a subdirectory
    project_directory: Path | None = None  # private sandbox state for the admission lock

    def __post_init__(self):
        object.__setattr__(self, "argv", tuple(self.argv))


@dataclass(frozen=True)
class ExecResult:
    status: Status
    exit_code: int | None = None
    output: bytes = b""
    truncated: bool = False
    bytes_seen: int = 0
    reason: str = ""
    duration: float = 0
    backend: str = ""
    policy_hash: str = ""
    quarantined: bool = False
    # This run reserved its write scope. A quarantined result without it reports an earlier run's quarantine.
    admitted: bool = False
    execution_id: str = ""
    cut: int | None = None  # where the output lacks its middle, in bytes


class Cancellation(Protocol):
    def is_set(self) -> bool: ...


class Backend(Protocol):
    def available(self) -> bool: ...

    def unavailable_reason(self) -> str: ...

    def run(self, request: ExecRequest, *, cancel: Cancellation | None = None,
            verify: Callable[[], None] | None = None) -> ExecResult: ...


def path_text(path: Path | str) -> str:
    value = os.fspath(path)
    if any(unicodedata.category(char) in {"Cc", "Cs", "Zl", "Zp"} for char in value):
        raise ValueError("path contains an unsupported character")
    return value


def follow(path: Path | str, *, missing: bool = False) -> Path:
    """Resolve symlinks, but no more of them than the kernel follows: realpath sets no limit of its own, and a
    long enough chain exhausts Python's stack."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        if not missing:
            raise
    try:
        return Path(os.path.realpath(path, strict=not missing))
    except RecursionError as exc:  # the chain appeared since
        raise ValueError("path leads through too many symlinks") from exc


def real_path(path: Path | str, *, missing: bool = False, no_symlinks: bool = False) -> Path:
    value = path_text(path)
    if not os.path.isabs(value):
        raise ValueError("path must be absolute")
    if no_symlinks:
        current = Path("/")
        for part in Path(value).parts[1:]:
            current /= part
            if current.is_symlink():
                raise ValueError("write root traverses a symlink")
    resolved = Path(path_text(follow(value, missing=missing)))
    # Admit missing leaves while still rejecting loops and inaccessible ancestors.
    for ancestor in (resolved, *resolved.parents):
        try:
            os.stat(ancestor)
        except FileNotFoundError:
            if not missing:
                raise
            continue
        break
    if sys.platform == "darwin":
        # Seatbelt matches vnode paths. Recover the on-disk spelling even when the
        # caller used different case or Unicode normalization on an APFS volume.
        import fcntl

        # O_NONBLOCK: a worker can put a FIFO here, and even an O_EVTONLY open waits for its writer.
        fd = os.open(ancestor, os.O_EVTONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            raw = fcntl.fcntl(fd, 50, bytes(1024))  # F_GETPATH, MAXPATHLEN
        finally:
            os.close(fd)
        spelling = Path(os.fsdecode(raw.split(b"\0", 1)[0]))
        if not spelling.is_absolute():
            raise ValueError("cannot determine the on-disk path")
        return Path(path_text(spelling / resolved.relative_to(ancestor)))
    return resolved


def within(path: Path, root: Path) -> bool:
    parts, prefix = path.parts, root.parts
    if sys.platform == "darwin":
        parts = tuple(unicodedata.normalize("NFD", part).casefold() for part in parts)
        prefix = tuple(unicodedata.normalize("NFD", part).casefold() for part in prefix)
    return parts[:len(prefix)] == prefix


def overlaps(left: Path, right: Path) -> bool:
    return within(left, right) or within(right, left)


def validate_policy(policy: ExecPolicy) -> ExecPolicy:
    reads = tuple(real_path(path) for path in policy.read_roots)
    writes = tuple(real_path(path, no_symlinks=True) for path in policy.write_roots)
    denies = tuple(real_path(path, missing=True) for path in policy.deny_roots)
    hidden = tuple(real_path(path) for path in policy.hidden_roots)
    home = Path.home().resolve()
    for path in writes:
        if not path.is_dir():
            raise ValueError("write root must be a directory")
        if path == Path("/") or within(home, path):
            raise ValueError("write root contains the home directory or is the filesystem root")
        if any(within(deny, path) for deny in denies):
            raise ValueError("write root contains a deny root")
    if policy.network != "deny":
        raise ValueError("network access is not supported")
    if not math.isfinite(policy.timeout) or policy.timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if type(policy.output_cap) is not int or policy.output_cap < 0:
        raise ValueError("output cap must be a nonnegative integer")
    limits = policy.rlimits
    for limit in (limits.open_files, limits.file_size, limits.processes):
        if type(limit) is not int or not 0 < limit < (1 << 63):
            raise ValueError("resource limits must be positive integers")
    if type(limits.free_space) is not int or limits.free_space < 0:
        raise ValueError("free space must be a nonnegative integer")
    for key, value in policy.env.items():
        if not isinstance(key, str) or not isinstance(value, str) or not key or "=" in key or "\0" in key + value:
            raise ValueError("invalid environment entry")
    return replace(policy, read_roots=reads, write_roots=writes, deny_roots=denies, hidden_roots=hidden)


def policy_hash(policy: ExecPolicy) -> str:
    fields = (policy.read_roots, policy.write_roots, policy.deny_roots, policy.hidden_roots, policy.network,
              dict(policy.env), policy.timeout, policy.output_cap, vars(policy.rlimits))
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=os.fspath).encode()).hexdigest()


def validate_request(request: ExecRequest) -> ExecRequest:
    if not request.argv or not request.argv[0] or any(
        not isinstance(arg, str) or "\0" in arg for arg in request.argv
    ):
        raise ValueError("invalid argument vector")
    if not EXECUTION_ID.fullmatch(request.execution_id):
        raise ValueError("invalid execution id")
    cwd = real_path(request.cwd)
    tree = real_path(request.worktree if request.worktree is not None else cwd)
    if not cwd.is_dir() or not within(cwd, tree):
        raise ValueError("cwd must be a directory inside the worktree")
    state = real_path(request.record_directory, missing=True)
    policy = validate_policy(request.policy)
    if overlaps(state, tree) or any(overlaps(state, root) for root in (
        *policy.read_roots, *policy.write_roots, *policy.deny_roots
    )):
        raise ValueError("record directory must be outside the worktree and all policy roots")
    return replace(request, cwd=cwd, worktree=tree, record_directory=state, policy=policy)


def _backend() -> Backend | None:
    if sys.platform == "darwin":
        from . import seatbelt

        return seatbelt
    return None


def unavailable_reason() -> str:
    """An empty reason means the backend passed its checks."""
    try:
        backend = _backend()
    except ImportError as exc:
        return f"cannot load Seatbelt: {exc}"
    if backend is None:
        return "no sandbox backend available (Seatbelt requires macOS 15.4 or later)"
    return backend.unavailable_reason()


def leftovers(record, *, stop: bool = False, release: bool = False) -> tuple[Path, list[int]]:
    """The marker directory of a recorded execution and the processes of it that are alive, optionally stopping them."""
    if sys.platform != "darwin":
        raise ValueError("sandbox process inspection requires macOS")
    from . import seatbelt

    return seatbelt.leftovers(record, stop=stop, release=release)


def run(request: ExecRequest, *, cancel: Cancellation | None = None,
        verify: Callable[[], None] | None = None) -> ExecResult:
    """Run once. ``verify`` is called when no other run can hold the write scope any more, before anything starts;
    a ValueError or OSError from it blocks the run."""
    start = time.monotonic()
    try:
        backend = _backend()
    except ImportError:
        backend = None
    if backend is None:
        digest = ""
        reason = "no sandbox backend available"
        try:
            digest = policy_hash(validate_policy(request.policy))
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            reason = str(exc)
        return ExecResult("blocked", reason=reason, policy_hash=digest, duration=time.monotonic() - start)
    return backend.run(request, cancel=cancel, verify=verify)
