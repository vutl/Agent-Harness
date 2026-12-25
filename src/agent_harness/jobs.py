"""Background harness jobs (``ah do``, ``ah review``, ``ah research``) started by the MCP server.

Each job gets ``<state>/jobs/<id>.json`` (argv, pid, start time), ``<id>.log`` (its output) and
``<id>.exit`` (its exit code, written by the runner when it ends). A job survives the client that
started it. Its status is read from these files, so another session can check it later.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from .config import Settings
from .core import hostexec, quarantine
from .gitops import path_occupied

_START_JOB = b"1"
_CANCEL_WAIT = 3.0
ACTIVE_STATES = ("running", "cancelling")


class JobCollision(ValueError):
    pass


def jobs_dir(settings: Settings) -> Path:
    path = settings.state_dir / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_name(settings: Settings, job_id: str) -> Path:
    validate_id(job_id)
    directory = jobs_dir(settings)
    for suffix in (".json", ".log", ".exit"):
        if path_occupied(directory / f"{job_id}{suffix}"):
            raise JobCollision(f"job {job_id!r} already exists")
    return directory


def start(settings: Settings, job_id: str, kind: str, argv: list[str], *, cwd: Path) -> dict[str, Any]:
    directory = check_name(settings, job_id)
    meta_path = directory / f"{job_id}.json"
    log_path = directory / f"{job_id}.log"
    # -P: `-m` would otherwise put the current directory (the repository) first on sys.path, and a planted
    # agent_harness/ there would run on the host. -E: PYTHONPATH, PYTHONHOME, PYTHONSTARTUP... are ignored (they
    # would run code before our first line); the user site stays (`pip install --user` installs keep working).
    command = [sys.executable, "-P", "-E", "-m", "agent_harness.jobs", str(directory / f"{job_id}.exit"), *argv]
    env = {**os.environ, "AGENT_HARNESS_SURFACE": "mcp"}
    owned: list[Path] = []
    process = None

    def reserve(path: Path) -> IO[str]:
        try:
            handle = path.open("x", encoding="utf-8")
        except FileExistsError as exc:
            raise JobCollision(f"job {job_id!r} already exists") from exc
        owned.append(path)
        return handle

    try:
        reserve(meta_path).close()
        with reserve(log_path) as log:
            process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.PIPE, bufsize=0, env=env, start_new_session=True)
        assert process.stdin is not None
        with process.stdin as launch:
            meta = {"id": job_id, "kind": kind, "argv": argv, "pid": process.pid,
                    "cwd": str(cwd), "started": time.time(), "process_start": _process_start(process.pid)}
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stored:
                pending = Path(stored.name)
                owned.append(pending)
                json.dump(meta, stored, indent=1)
            pending.replace(meta_path)
            launch.write(_START_JOB)
    except BaseException:
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        for path in reversed(owned):
            path.unlink(missing_ok=True)
        raise
    _children[job_id] = process
    return meta


_children: dict[str, subprocess.Popen] = {}


def validate_id(job_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", job_id) or job_id in (".", ".."):
        raise ValueError("invalid run id")


def _process_start(pid: int) -> str | None:
    with contextlib.suppress(OSError):
        return quarantine.process_start(pid)


def _job_alive(meta: dict[str, Any]) -> bool:
    pid = meta.get("pid")
    if type(pid) is not int or pid <= 0:
        return False
    child = _children.get(meta["id"])
    own_child = child is not None and child.pid == pid
    if own_child and child.poll() is not None:  # reap our own child
        return False
    started = meta.get("process_start")
    return _process_start(pid) == started if started else own_child


@contextlib.contextmanager
def _open_metadata(path: Path) -> Iterator[IO[str] | None]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ELOOP):
            raise
        yield None
        return
    try:
        if stat.S_ISREG(os.fstat(fd).st_mode):
            with open(fd, encoding="utf-8", closefd=False) as handle:
                yield handle
        else:
            yield None
    finally:
        os.close(fd)


def _read_metadata(path: Path, job_id: str) -> dict[str, Any] | None:
    with _open_metadata(path) as handle:
        raw = handle.read() if handle is not None else ""
    if not raw:  # reserved by a job that has not published its metadata yet
        return None
    meta = json.loads(raw)
    return meta if isinstance(meta, dict) and meta.get("id") == job_id else None


def status(settings: Settings, job_id: str) -> dict[str, Any] | None:
    validate_id(job_id)
    directory = jobs_dir(settings)
    meta = _read_metadata(directory / f"{job_id}.json", job_id)
    if meta is None:
        return None
    exit_file = directory / f"{job_id}.exit"
    alive = _job_alive(meta)  # asked first: a job that ends in between has written its exit file
    ended = exit_file.exists()  # and then its process number may belong to somebody else
    if ended:
        meta["exit_code"] = int(exit_file.read_text().strip() or -1)
    if meta.get("cancelled"):  # written by versions that did not wait for the job to end
        meta["state"] = "cancelled"
    elif meta.get("cancel_requested"):
        meta["state"] = "cancelled" if ended or not alive else "cancelling"
    elif ended:
        meta["state"] = "finished"
    elif alive:
        meta["state"] = "running"
    else:
        meta["state"] = "lost"   # killed without writing an exit code
    log = directory / f"{job_id}.log"
    meta["log"] = str(log)
    meta["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-3000:] if log.exists() else ""
    return meta


def running(settings: Settings, kinds: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    result = []
    for path in sorted(jobs_dir(settings).glob("*.json")):
        meta = status(settings, path.stem)
        if meta and meta["state"] in ACTIVE_STATES and (not kinds or meta["kind"] in kinds):
            result.append(meta)
    return result


def _store_metadata(path: Path, record: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            json.dump(record, pending, indent=1)
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def _cancel_lock(directory: Path) -> Iterator[None]:
    """On the directory, because the metadata file is replaced while the lock is held."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def cancel(settings: Settings, job_id: str) -> bool:
    validate_id(job_id)
    directory = jobs_dir(settings)
    path = directory / f"{job_id}.json"
    with _cancel_lock(directory):
        meta = status(settings, job_id)
        if not meta or meta["state"] not in ACTIVE_STATES:
            return False
        record = _read_metadata(path, job_id)
        if (record is None or record.get("pid") != meta["pid"]
                or record.get("process_start") != meta.get("process_start")):
            return False
        if record.get("cancel_signalled"):
            return True
        if not record.get("cancel_requested"):
            record["cancel_requested"] = time.time()
            _store_metadata(path, record)
        # Stored after the signal: a request that was recorded and never delivered is delivered by the next cancel.
        if _job_alive(meta):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(meta["pid"], signal.SIGTERM)
            record["cancel_signalled"] = time.time()
            _store_metadata(path, record)

    # The job's run may be waiting for a host-test approval: it is not waiting any more (the job id is the run id).
    hostexec.expire_run_approvals(settings, job_id)
    deadline = time.monotonic() + _CANCEL_WAIT
    while _job_alive(meta) and (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(0.05, remaining))
    return True


def _run(exit_file: str, argv: list[str]) -> int:
    """Runner: run the command, then record its exit code (also on SIGTERM)."""
    stopping = False

    def stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    # Cancellation signals the whole group. Keep the runner alive to reap the command and
    # write its exit code. Forward only if the signal could have arrived before the child existed.
    signal.signal(signal.SIGTERM, stop)
    # The parent sends this byte only after the job can be polled. EOF aborts the launch.
    if sys.stdin.buffer.read(1) != _START_JOB or stopping:
        return 1
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
    if stopping:
        child.send_signal(signal.SIGTERM)
    code = child.wait()
    Path(exit_file).write_text(str(code), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(_run(sys.argv[1], sys.argv[2:]))
