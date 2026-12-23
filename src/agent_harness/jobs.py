"""Background harness jobs (``ah do``, ``ah review``, ``ah research``) started by the MCP server.

Each job gets ``<state>/jobs/<id>.json`` (argv, pid, start time), ``<id>.log`` (its output) and
``<id>.exit`` (its exit code, written by the runner when it ends). A job survives the client that
started it. Its status is read from these files, so another session can check it later.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO, Any

from .config import Settings
from .core import hostexec
from .gitops import path_occupied

_START_JOB = b"1"


class JobCollision(ValueError):
    pass


def jobs_dir(settings: Settings) -> Path:
    path = settings.state_dir / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_name(settings: Settings, job_id: str) -> None:
    directory = jobs_dir(settings)
    for suffix in (".json", ".log", ".exit"):
        if path_occupied(directory / f"{job_id}{suffix}"):
            raise JobCollision(f"job {job_id!r} already exists")


def start(settings: Settings, job_id: str, kind: str, argv: list[str], *, cwd: Path) -> dict[str, Any]:
    directory = jobs_dir(settings)
    check_name(settings, job_id)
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
                    "cwd": str(cwd), "started": time.time()}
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


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def status(settings: Settings, job_id: str) -> dict[str, Any] | None:
    directory = jobs_dir(settings)
    path = directory / f"{job_id}.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    if not raw:  # reserved by a job that has not published its metadata yet
        return None
    meta = json.loads(raw)
    exit_file = directory / f"{job_id}.exit"
    child = _children.get(job_id)
    if child is not None:
        child.poll()          # reap our own child so it does not linger as a zombie
    if exit_file.exists():
        meta["state"], meta["exit_code"] = "finished", int(exit_file.read_text().strip() or -1)
    elif meta.get("cancelled"):
        meta["state"] = "cancelled"
    elif _alive(meta["pid"]) and not (child is not None and child.returncode is not None):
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
        if meta and meta["state"] == "running" and (not kinds or meta["kind"] in kinds):
            result.append(meta)
    return result


def cancel(settings: Settings, job_id: str) -> bool:
    meta = status(settings, job_id)
    if not meta or meta["state"] != "running":
        return False
    try:
        os.killpg(meta["pid"], signal.SIGTERM)
    except ProcessLookupError:
        return False
    path = jobs_dir(settings) / f"{job_id}.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["cancelled"] = time.time()
    path.write_text(json.dumps(stored, indent=1), encoding="utf-8")
    # The job's run may be waiting for a host-test approval: it is not waiting any more (the job id is the run id).
    hostexec.expire_run_approvals(settings, job_id)
    return True


def _run(exit_file: str, argv: list[str]) -> int:
    """Runner: run the command, then record its exit code (also on SIGTERM)."""
    # The parent sends this byte only after the job can be polled. EOF aborts the launch.
    if sys.stdin.buffer.read(1) != _START_JOB:
        return 1
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL)

    def forward(signum: int, _frame: Any) -> None:
        child.send_signal(signum)

    signal.signal(signal.SIGTERM, forward)
    code = child.wait()
    Path(exit_file).write_text(str(code), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(_run(sys.argv[1], sys.argv[2:]))
