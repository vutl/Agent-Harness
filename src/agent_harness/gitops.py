"""Git operations with guard rails.

Agents never run a bare ``git add``. The harness stages only regular files the
agent changed, and refuses symlinks, protected paths and large files. Before a
push or merge it checks the branch for symlinks and protected paths, and a local
merge is refused when the branch adds a path that exists, untracked or ignored,
in the main checkout: git would replace that local directory and its contents
would be lost.
A worktree with uncommitted changes or commits not on the base branch or a remote
branch is not removed without force.

A linked worktree's ``.git`` is a file inside a directory a worker may write, so no git call of the harness
trusts it. Every call whose working directory is a worktree of a trusted repository (``trust_repository``) runs
with ``GIT_DIR`` / ``GIT_COMMON_DIR`` / ``GIT_WORK_TREE`` pinned to the directory git itself registered under
``<common>/worktrees/<name>`` (``pin_for``), and first checks that ``.git`` is still the plain pointer file git
wrote there (``GitTamperError`` otherwise). A rewritten pointer, a replacement directory or a symlink can then
neither be read nor run: the configuration of a crafted git directory (``filter.*``, ``diff.*``,
``core.sshCommand``, ``include`` ...) is never loaded.

Submodules are the other way in. When the index or HEAD has a gitlink at ``sub/`` and ``sub/.git`` exists, git starts
a child ``git status`` inside ``sub/`` with the repository variables stripped; the child follows ``sub/.git`` (a file
the worker wrote) to a git directory the worker wrote and runs its ``filter.*``. So harness git never asks git to
look inside a submodule: every call passes ``diff.ignoreSubmodules=all`` and friends (``_SUBMODULE_CONFIG``), a
comparison with the work tree names ``SUBMODULES_SKIP``, ``SUBMODULES_SEE`` is used only where git compares trees
or the index with a tree (it is needed there to see a gitlink and runs nothing), and a nested repository or gitlink
is never added or removed with ``git add`` / ``git rm`` (``stage_safely`` refuses it). Every path argument is
literal (``GIT_LITERAL_PATHSPECS=1``): without it a file a worker names ``*`` or ``s*`` is a pattern that matches a
populated gitlink, and ``git add -- '*'`` would refresh it. ``gh`` runs git too: ``git_environment`` gives it the pin,
the same settings (``gitsafe.GIT_SAFE_CONFIG``, through ``GIT_CONFIG_COUNT``) and literal pathspecs.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import os
import secrets
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import gitsafe

if TYPE_CHECKING:
    from .config import Settings

SYMLINK_MODE = "120000"
GITLINK_MODE = "160000"
# Where git compares trees with trees, or the index with a tree (``diff --cached``, ``diff A B``, ``log --raw``), a
# gitlink is only a name, a mode and a hash: nothing is opened, so ``SUBMODULES_SEE`` is safe and needed, because
# ``diff.ignoreSubmodules = all`` (every harness call sets it, and so may a repository) would hide the gitlink; the
# explicit option wins over both. NEVER use it where git compares with the WORK TREE (``status``, ``diff <rev>``
# without ``--cached``, ``diff`` with no rev): there git starts a child ``git status`` inside a populated submodule,
# which runs the configuration of a git directory a worker wrote. Those calls use ``SUBMODULES_SKIP``.
SUBMODULES_SEE = "--ignore-submodules=none"
SUBMODULES_SKIP = "--ignore-submodules=all"
# Passed to every harness git call, whatever it runs: the settings that stop git from looking inside a submodule.
_SUBMODULE_CONFIG = ("-c", "diff.ignoreSubmodules=all", "-c", "submodule.recurse=false",
                     "-c", "status.submoduleSummary=false", "-c", "push.recurseSubmodules=no",
                     "-c", "fetch.recurseSubmodules=no")
# For ``bounded_process``: the system's own. PATH and user-installed links can lead to files that a worker writes to.
_HOST_GIT = "/usr/bin/git"
_BOUNDED_ENV = ("GIT_CONFIG_NOSYSTEM", "GIT_NO_REPLACE_OBJECTS", "GIT_LITERAL_PATHSPECS", "GIT_DIR", "GIT_COMMON_DIR",
                "GIT_WORK_TREE", "GIT_CEILING_DIRECTORIES", "HOME")
# Git before 2.45 may ignore GIT_NO_LAZY_FETCH. With no protocol allowed, a fetch it starts fails before it connects.
_BOUNDED_SETTINGS = {"PATH": "/usr/bin:/bin", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_NO_LAZY_FETCH": "1",
                     "GIT_ALLOW_PROTOCOL": "none"}
_BOUNDED_SECONDS = 10
_BOUNDED_BYTES = 64 * 1024 * 1024
NESTED_REASON = "nested repository or submodule"
# ``<PROJECT_DIR>/state/wt`` (``config.PROJECT_DIR``): where ``Settings.state_dir`` puts the worktrees of a checkout.
_WORKTREE_DIRS = (".agent-harness", "state", "wt")


class GitError(RuntimeError):
    pass


class WorktreeCollision(GitError):
    pass


class GitFingerprintError(GitError):
    pass


class GitTamperError(GitError):
    """The git directory of a harness worktree is not the one git registered for it.

    Raised before any git process starts in that worktree. A caller that reaches a run's end turns it into status
    ``blocked``; nothing is staged, committed, pushed or merged. It is a ``GitError``, so a handler that fails
    closed on ``GitError`` also fails closed here."""

    blocked_by = "worktree_git_dir"


class SandboxQuarantineError(GitTamperError):
    blocked_by = "sandbox_quarantine"


def check_quarantine(worktree: Path | None, *, verifying: str | None = None) -> bool:
    """Refuse a run's worktree before touching it. With no path, report whether a registry lookup is needed.

    Only the bounded policy recheck may read its own reservation.
    """
    from .testbox import blocking_records

    try:
        records = blocking_records(worktree)
    except (OSError, ValueError) as exc:
        raise SandboxQuarantineError(f"cannot check sandbox records for {worktree}: {exc}") from exc
    if worktree is None:
        return bool(records)  # A repository-wide operation only needs a registry lookup when records exist.
    for record in records:
        if (verifying and record.state == "running" and record.owner_pid == os.getpid()
                and record.path.stem == verifying and record.worktree == worktree):
            continue
        raise SandboxQuarantineError(f"sandbox record {record.path.stem} ({record.state}) blocks {worktree}: "
                                     f"{record.reason or 'execution still active'}")
    return False


@contextmanager
def quarantine_operation(root: Path, worktree: Path | None = None) -> Iterator[None]:
    from .testbox import PolicyRefused, admission_lock

    with ExitStack() as lock:
        try:
            with suppress(PolicyRefused):  # others may write there: no sandboxed run is admitted in this project either
                lock.enter_context(admission_lock(_real(root)))
        except (OSError, ValueError) as exc:
            raise SandboxQuarantineError(f"cannot lock sandbox admission for {root}: {exc}") from exc
        if worktree is not None:
            check_quarantine(worktree)
        yield


class NestedRepositoryError(GitTamperError):
    """A gitlink the run's base does not have reached the index (``drop_staged_gitlinks`` removed it again).

    A ``GitTamperError``, so every caller that ends a run ``blocked`` for a changed worktree does so here too: the
    worker is not asked to fix it, nothing is committed from the round."""

    blocked_by = "nested_repository"


# Variables that choose which repository, index or object store git uses. The harness sets the ones it wants; what
# the calling process (a git hook, a wrapper script) exported must not choose the repository.
_REPOSITORY_ENV = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_PREFIX", "GIT_CEILING_DIRECTORIES",
)


GitProcess = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class _Trusted:
    root: Path        # the main checkout (resolved)
    common: Path      # its common git directory (resolved); ``worktrees/<name>`` entries live in it
    worktrees: Path   # ``<state>/wt``: everything below it is a harness worktree and must be a registered one


@dataclass(frozen=True)
class WorktreePin:
    """Where git itself says a linked worktree lives, read from the main repository and never from the worktree."""
    worktree: Path    # resolved
    git_dir: Path     # ``<common>/worktrees/<name>``
    common: Path


_TRUSTED: dict[Path, _Trusted] = {}
# Roots with a worktree outside the checkout (a resumed run's): for these every path is looked up in the registry.
# For the others only a path inside the checkout can be in one of their worktrees, which keeps a call cheap.
_EXTERNAL: set[Path] = set()


def _real(path: str | Path) -> Path:
    return Path(os.path.realpath(path))


def _fold(path: Path) -> str:
    """A comparable spelling: normalised, and case-folded on macOS where ``.GIT`` and ``.git`` are one directory."""
    text = os.path.normpath(str(path))
    return text.casefold() if sys.platform == "darwin" else text


def _under(path: Path, parent: Path) -> bool:
    child, base = _fold(path), _fold(parent)
    return child == base or child.startswith(base.rstrip(os.sep) + os.sep)


def _spots(cwd: Path) -> list[Path]:
    """The two spellings of ``cwd`` that matter: as written (a symlink inside a worktree is not followed out of it)
    and fully resolved."""
    path = Path(cwd)
    return [Path(os.path.abspath(path)), _real(path)]


def harness_checkout(path: str | Path) -> Path | None:
    """``X`` when ``path`` is ``X/.agent-harness/state/wt/<name>`` or below it, as written or fully resolved; else None.

    Where a harness worktree lives, whether or not a trusted repository is known (``pin_for`` needs one). The
    leftmost match counts: a worker may create a ``.agent-harness/state/wt`` of its own inside its worktree."""
    wanted = [_fold(Path(part)) for part in _WORKTREE_DIRS]
    for spot in _spots(Path(path)):
        parts = spot.parts
        for index in range(len(parts) - len(wanted)):
            if [_fold(Path(part)) for part in parts[index:index + len(wanted)]] == wanted:
                return Path(*parts[:index]) if index else Path(parts[0])
    return None


def trust_repository(root: Path, state_dir: Path) -> None:
    """Treat the main checkout ``root`` as the source of truth for its linked worktrees.

    Called when the configuration is loaded and again by ``_root``; idempotent. From then on every ``git_process``
    whose working directory lies in a worktree registered in that repository is pinned to the git directory git
    created for it, and a path below ``<state_dir>/wt`` that git did not register is refused (``GitTamperError``)."""
    resolved = _real(root)
    worktrees = _real(state_dir) / "wt"
    known = _TRUSTED.get(resolved)
    if known is not None and known.worktrees == worktrees:
        return
    done = git_process("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=resolved)
    out = done.stdout.strip()
    if done.returncode != 0 or not out or not Path(out).is_absolute():
        return
    _TRUSTED[resolved] = _Trusted(resolved, _real(out), worktrees)


def _registered_worktrees(common: Path) -> list[tuple[Path, Path]]:
    """``(git dir, worktree)`` of every linked worktree git registered, read from ``<common>/worktrees/*/gitdir``.

    That file sits next to the repository's own data, outside every worktree, and is where ``git worktree add``
    wrote the location of the worktree's ``.git`` pointer."""
    base = common / "worktrees"
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    found = []
    for name in names:
        entry = base / name
        try:
            with open(entry / "gitdir", encoding="utf-8") as handle:
                pointer = handle.read(4096).rstrip("\n")
        except (OSError, ValueError):
            continue
        if not pointer:
            continue
        path = Path(pointer)
        if not path.is_absolute():
            path = entry / path
        found.append((entry, Path(os.path.normpath(path)).parent))
    return found


def pin_for(cwd: Path) -> WorktreePin | None:
    """The pin of the registered worktree that contains ``cwd``; None when ``cwd`` is in no harness worktree.

    Raises ``GitTamperError`` for a path below the state directory's ``wt`` that git has no worktree entry for
    (a directory made to look like one), and when two entries claim the same place."""
    if not _TRUSTED:
        return None
    spots = _spots(cwd)
    for trusted in list(_TRUSTED.values()):
        if trusted.root not in _EXTERNAL and not any(_under(spot, trusted.root) for spot in spots):
            continue
        found = []
        for entry, worktree in _registered_worktrees(trusted.common):
            homes = (worktree, _real(worktree))
            if any(_under(spot, home) for spot in spots for home in homes):
                found.append(WorktreePin(_real(worktree), entry, trusted.common))
        if len(found) > 1:
            raise GitTamperError(f"{cwd}: more than one registered worktree claims this path")
        if found:
            return found[0]
        if any(_under(spot, trusted.worktrees) and _fold(spot) != _fold(trusted.worktrees) for spot in spots):
            raise GitTamperError(f"{cwd} is below {trusted.worktrees} but is not a worktree of {trusted.root}; "
                                 "not running git there")
    return None


def _check_pin(pin: WorktreePin) -> None:
    """Fail unless the worktree's ``.git`` is still the pointer file git wrote, and the registration is intact."""
    dotgit, expected = pin.worktree / ".git", pin.git_dir
    try:
        info = os.lstat(dotgit)
    except FileNotFoundError:
        if not pin.worktree.is_dir():
            return  # nothing to run in: starting the process fails as it always did
        raise GitTamperError(f"{dotgit} is missing; git would fall back to a repository above {pin.worktree}") from None
    except OSError as exc:
        raise GitTamperError(f"cannot inspect {dotgit}: {exc}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise GitTamperError(f"{dotgit} is a symbolic link; it must be the file 'gitdir: {expected}'")
    if stat.S_ISDIR(info.st_mode):
        raise GitTamperError(f"{dotgit} is a directory (a repository of its own); it must be the file "
                             f"'gitdir: {expected}'")
    if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
        raise GitTamperError(f"{dotgit} is not the small regular file 'gitdir: {expected}'")
    try:
        # Not blocking, and checked again once open: a running worker could put a FIFO here after the check above.
        descriptor = os.open(dotgit, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise GitTamperError(f"{dotgit} is not the small regular file 'gitdir: {expected}'")
            text = os.read(descriptor, 4097).decode("utf-8")
        finally:
            os.close(descriptor)
    except (OSError, UnicodeDecodeError) as exc:
        raise GitTamperError(f"cannot read {dotgit}: {exc}") from exc
    line = text[:-1] if text.endswith("\n") else text
    spellings = {str(expected), str(_real(expected)), os.path.relpath(expected, pin.worktree)}
    if line not in {f"gitdir: {spelling}" for spelling in spellings}:
        raise GitTamperError(f"{dotgit} points somewhere else than {expected}: {line[:200]!r}")
    # Outside the worktree, so a worker cannot reach them; checked anyway.
    try:
        commondir = (expected / "commondir").read_text(encoding="utf-8").strip()
        back = (expected / "gitdir").read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as exc:
        raise GitTamperError(f"{expected}: cannot read commondir or gitdir: {exc}") from exc
    if not commondir or _real(expected / commondir) != pin.common:
        raise GitTamperError(f"{expected}/commondir does not point at the repository {pin.common}")
    if not back or _real(expected / back) != _real(dotgit):
        raise GitTamperError(f"{expected}/gitdir does not point back at {dotgit}")
    for name in ("config.worktree", "config"):
        if os.path.lexists(expected / name):
            raise GitTamperError(f"{expected / name} exists; the harness never creates a per-worktree git config")


def verified_worktree_pin(worktree: Path, *, root: Path | None = None) -> WorktreePin | None:
    """Check the pin, optionally requiring it to belong to the trusted main checkout ``root``."""
    pin = pin_for(worktree)
    if pin is None:
        return None
    if root is not None:
        trusted = _TRUSTED.get(_real(root))
        if trusted is None or pin.common != trusted.common:
            return None
    _check_pin(pin)
    return pin


def verify_worktree(worktree: Path) -> Path | None:
    """The verified git directory, or None when there is no pin."""
    pin = verified_worktree_pin(worktree)
    return pin.git_dir if pin else None


def sibling_worktrees(pin: WorktreePin) -> tuple[Path, ...]:
    """Other registered paths from the same trusted git directory."""
    return tuple(path for _, tree in _registered_worktrees(pin.common)
                 if (path := _real(tree)) != pin.worktree)


def expected_git_dir(worktree: Path) -> Path | None:
    """``<common>/worktrees/<name>`` for a registered worktree, read from the main repository (no check of ``.git``)."""
    pin = pin_for(worktree)
    return pin.git_dir if pin else None


def check_recorded_git_dir(worktree: Path, recorded: str | None) -> None:
    """A run that recorded its worktree's git directory (``run.json``) must find the same one registered now."""
    expected = expected_git_dir(worktree)
    if recorded and expected is not None and _fold(Path(recorded)) != _fold(expected):
        raise GitTamperError(f"{worktree} is registered with git directory {expected}, but the run recorded {recorded}")


def _host_path(path: str) -> str:
    """The entries of PATH that no worker can write: a program named ``git`` that it left in its worktree must never be
    the one the host starts. A relative entry (or an empty one) is looked up in the working directory."""
    return os.pathsep.join(entry for entry in path.split(os.pathsep)
                           if os.path.isabs(entry) and harness_checkout(entry) is None) or os.defpath


def _environment(cwd: Path, pin: WorktreePin | None) -> dict[str, str]:
    # GIT_NO_REPLACE_OBJECTS: a ``refs/replace`` ref (it travels with the object store) must not let a checked
    # commit look different from the one that a merge or a push really brings in.
    env = {key: value for key, value in os.environ.items() if key not in _REPOSITORY_ENV}
    if "PATH" in env:
        env["PATH"] = _host_path(env["PATH"])
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    # Every path argument is a file name, never a pattern: ``git add -- '*'`` (a file the worker named ``*``) would
    # otherwise match a populated gitlink and make git look inside it.
    env["GIT_LITERAL_PATHSPECS"] = "1"
    if pin is not None:
        # git never looks at the worktree's ``.git``: the repository, its shared config and the work tree are named.
        env.update(GIT_DIR=str(pin.git_dir), GIT_COMMON_DIR=str(pin.common), GIT_WORK_TREE=str(pin.worktree),
                   GIT_CEILING_DIRECTORIES=str(pin.worktree.parent))
        return env
    spots = _spots(cwd)
    for trusted in list(_TRUSTED.values()):
        if trusted.root.parent != trusted.root and any(_under(spot, trusted.root) for spot in spots):
            env["GIT_CEILING_DIRECTORIES"] = str(trusted.root.parent)  # discovery never climbs above the checkout
            break
    return env


def git_environment(cwd: Path) -> dict[str, str]:
    """The environment for any program that starts git in ``cwd`` (``gh`` reads remotes and the branch through it, the
    chat tool's shell runs git through it): the pinned one when ``cwd`` is a harness worktree, after the same check
    ``git_process`` makes, and the settings that stop git from looking inside a submodule or running a hook
    (``gitsafe.GIT_SAFE_CONFIG``, through ``GIT_CONFIG_COUNT``: such a program cannot be given ``-c``), with literal
    pathspecs. Any ``GIT_CONFIG_*`` the caller exported is replaced.

    A harness worktree with a populated gitlink (``populated_gitlinks``) gets no environment:
    ``NestedRepositoryError``. A ``submodule.<name>.ignore`` in the worktree's ``.gitmodules`` beats the
    ``diff.ignoreSubmodules`` of the environment, so a program that runs ``git status`` or ``git diff`` there starts a
    child git that follows the planted ``.git``. Only the harness's own calls (``--ignore-submodules=all`` on the
    command line) are safe in such a worktree."""
    pin = _checked_pin(cwd)
    if pin is not None:
        populated = populated_gitlinks(pin.worktree)
        if populated:
            raise NestedRepositoryError(_populated_message(populated, "not running git, gh or a shell through it"))
    return gitsafe.git_config_env(_environment(cwd, pin))


def guard_worktree(cwd: Path, *, verifying: str | None = None) -> WorktreePin | None:
    """Check the registered tree containing cwd, leaving the main checkout out of the scope query."""
    pin = pin_for(cwd)
    if pin is not None:
        check_quarantine(pin.worktree, verifying=verifying)
    return pin


def _checked_pin(cwd: Path, *, verifying: str | None = None) -> WorktreePin | None:
    """``pin_for(cwd)``, checked (``_check_pin``). Fails closed: a path in a harness worktree directory
    (``<checkout>/.agent-harness/state/wt/<name>``) that no trusted repository covers has no pin, and git there would
    follow the worktree's own ``.git`` (the ``trust_repository`` call that should have made one failed or never ran:
    ``config.load`` ignores an ``OSError``, ``trust_repository`` returns when ``rev-parse`` fails)."""
    pin = guard_worktree(cwd, verifying=verifying)
    if pin is not None:
        _check_pin(pin)
        return pin
    checkout = harness_checkout(cwd)
    if checkout is not None:
        raise GitTamperError(f"{cwd} is in a harness worktree directory of {checkout}, but git's own registry for "
                             "that repository could not be read; not running git there without a pin")
    return None


def _git_call(args: tuple[str, ...], cwd: Path, *, verifying: str | None = None) -> tuple[list[str], dict[str, str]]:
    pin = _checked_pin(cwd, verifying=verifying)
    return (["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=", *_SUBMODULE_CONFIG, *args],
            _environment(cwd, pin))


def git_process(*args: str, cwd: Path, errors: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run git; the caller reads the exit code (``git`` raises on a failure). ``errors="replace"`` decodes the output
    as UTF-8 with replacement characters, for text that only goes into a prompt (a non-UTF-8 file in a diff must not
    crash a run); path lists keep the strict default.

    In a harness worktree the call is pinned to the git directory git registered for it and refused with
    ``GitTamperError`` when the worktree's ``.git`` is no longer the pointer git wrote (see the module docstring).
    Every other call is a main-checkout call: user configuration applies, discovery stops at the checkout."""
    argv, env = _git_call(args, cwd)
    decoding: dict[str, Any] = {"encoding": "utf-8", "errors": errors} if errors else {"text": True}
    return subprocess.run(argv, cwd=cwd, capture_output=True, **decoding, env=env)


def bounded_process(*args: str, cwd: Path, verifying: str | None = None) -> subprocess.CompletedProcess[str]:
    """``git_process`` for a worktree whose code runs unattended: the system's git, limited in time and output, that
    fetches nothing. Unlike text mode it keeps a carriage return in a file name."""
    if not os.access(_HOST_GIT, os.X_OK):
        raise GitError(f"no git at {_HOST_GIT}")
    if verifying and args[0] not in ("ls-files", "ls-tree", "rev-parse", "symbolic-ref"):
        raise GitError("sandbox verification only permits read-only git inventory")
    argv, env = _git_call(args, cwd, verifying=verifying)
    # Nothing else of the environment: a loader path, for one, could name a directory that a worker writes to.
    env = {name: env[name] for name in _BOUNDED_ENV if name in env} | _BOUNDED_SETTINGS
    deadline = time.monotonic() + _BOUNDED_SECONDS
    process = subprocess.Popen([_HOST_GIT, *argv[1:]], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    output, errors = bytearray(), bytearray()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ, output)
            selector.register(process.stderr, selectors.EVENT_READ, errors)
            while (left := deadline - time.monotonic()) > 0 and len(output) + len(errors) <= _BOUNDED_BYTES:
                if not selector.get_map():
                    code = process.wait(left)
                    return subprocess.CompletedProcess(argv, code, os.fsdecode(bytes(output)),
                                                       os.fsdecode(bytes(errors[-2000:])))
                for key, _ in selector.select(left):
                    if chunk := os.read(key.fd, 65536):
                        key.data.extend(chunk)
                    else:
                        selector.unregister(key.fileobj)
    except subprocess.TimeoutExpired:
        pass
    finally:
        if process.returncode is None:  # not reaped, so its process group cannot be another one's
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        process.stdout.close()
        process.stderr.close()
    raise GitError(f"git {args[0]} exceeded its limit of {_BOUNDED_SECONDS} s or {_BOUNDED_BYTES} bytes")


def git(*args: str, cwd: Path, check: bool = True, process: GitProcess | None = None) -> str:
    completed = (process or git_process)(*args, cwd=cwd)
    if check and completed.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {completed.stderr.strip() or completed.stdout.strip()}")
    return completed.stdout if "-z" in args else completed.stdout.strip()


def check_ref(ref: str, what: str = "ref") -> str:
    """``ref`` unchanged when it can safely be a git argument; otherwise a ``GitError``.

    A name that starts with ``-`` would be read by git as an option (``--output=x`` writes a file,
    ``--upload-pack=...`` runs a program), so it is refused wherever a ref or remote name comes from a config file."""
    if not isinstance(ref, str) or not ref.strip() or ref.startswith("-") or any(c in ref for c in "\0\n\r"):
        raise GitError(f"refusing {what} {ref!r}: it must be a name that does not start with '-'")
    return ref


def configured_base(settings: Settings) -> str:
    """The ``[git] base`` branch name, checked with ``check_ref``."""
    return check_ref(str(settings.section("git").get("base", "main")), "[git] base")


def configured_remote(settings: Settings) -> str:
    """The ``[git] remote`` name, checked with ``check_ref``."""
    return check_ref(str(settings.section("git").get("remote", "origin")), "[git] remote")


def normalise_entries(entries: Any) -> list[str]:
    """Repo-relative entries without ``./``, duplicate or trailing slashes (``./data//`` → ``data``); no empty ones."""
    result: list[str] = []
    for entry in entries or []:
        parts = [part for part in str(entry).split("/") if part not in ("", ".")]
        if parts and "/".join(parts) not in result:
            result.append("/".join(parts))
    return result


def link_entries(settings: Settings) -> list[str]:
    """The normalised ``[worktree] link`` entries."""
    return normalise_entries(settings.section("worktree").get("link"))


def is_protected(path: str, patterns: list[str]) -> bool:
    """True when ``path`` or any of its parent directories matches a pattern. Case is ignored on every platform
    (macOS and Windows file systems ignore it, and a case-sensitive one still must not let ``.Claude/`` or
    ``.ENVRC`` through a pattern written ``.claude`` or ``.envrc``)."""
    path = path.strip("/").casefold()
    parts = path.split("/")
    candidates = ["/".join(parts[: index + 1]) for index in range(len(parts))]
    for pattern in patterns:
        pattern = pattern.strip("/").casefold()
        for candidate in candidates:
            if fnmatch.fnmatchcase(candidate, pattern) or fnmatch.fnmatchcase(candidate.rsplit("/", 1)[-1], pattern):
                return True
    return False


# --- worktrees ---------------------------------------------------------------

def worktree_names(settings: Settings, run: str, *, branch: str | None = None) -> tuple[Path, str]:
    prefix = settings.section("git").get("branch_prefix", "harness/")
    return settings.state_dir / "wt" / run, branch if branch is not None else f"{prefix}{run}"


def path_occupied(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _head_refs(cwd: Path, branch: str, format: str) -> list[str]:
    return git("for-each-ref", f"--format={format}", f"refs/heads/{branch}", cwd=cwd).splitlines()


def branch_exists(root: Path, branch: str) -> bool:
    return git_process("show-ref", "--verify", "--quiet", f"refs/heads/{branch}", cwd=root).returncode == 0


def check_worktree_names(settings: Settings, run: str, *, branch: str | None = None) -> None:
    worktree, target_branch = worktree_names(settings, run, branch=branch)
    check_quarantine(worktree)
    if path_occupied(worktree):
        raise WorktreeCollision(f"worktree path already occupied: {worktree}")
    if f"refs/heads/{target_branch}" in _head_refs(_root(settings), target_branch, "%(refname)"):
        raise WorktreeCollision(f"worktree branch already occupied: {target_branch}")


def create_worktree(settings: Settings, run: str, base_ref: str = "HEAD", *,
                    branch: str | None = None) -> tuple[Path, str, str]:
    """New branch ``branch`` (or ``<prefix><run>``) in ``state/wt/<run>``; links the configured runtime inputs."""
    root = _root(settings)
    if _real(root) not in _TRUSTED:
        # No registry to pin against: a worktree made now would run unpinned git calls. Fail before it exists.
        raise GitTamperError(f"cannot read the git directory of {root}; not creating a worktree whose git calls "
                             "could not be pinned")
    base = git("rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}", cwd=root)
    worktree, target_branch = worktree_names(settings, run, branch=branch)
    if not target_branch:
        raise GitError("branch name must not be empty")
    check_worktree_names(settings, run, branch=target_branch)
    worktree.parent.mkdir(parents=True, exist_ok=True)
    try:
        git("worktree", "add", "-q", "-b", target_branch, str(worktree), base, cwd=root)
    except GitError as error:
        # An unrelated failure may leave a branch created by Git itself.
        # Confirm occupancy only when Git also reported a name conflict.
        if not any(message in str(error) for message in (
            "already exists", "already registered", "already used by worktree", "not an empty directory",
        )):
            raise
        try:
            check_worktree_names(settings, run, branch=target_branch)
        except WorktreeCollision as collision:
            raise collision from error
        except GitError:
            raise error from None
        raise
    # The expected git directory comes from the main repository's registry, not from the new worktree: from here on
    # every git call in it is pinned to this directory (``git_process``), and a run records it (``run.json``).
    pin = pin_for(worktree)
    if pin is None:
        raise GitError(f"git did not register the new worktree {worktree}")
    _check_pin(pin)
    for relative in settings.section("worktree").get("link") or []:
        source, target = root / relative, worktree / relative
        if source.exists() and not target.exists() and not target.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source)
    return worktree, base, target_branch


def _worktree_entries(root: Path) -> list[dict[str, Any]]:
    raw = git("worktree", "list", "--porcelain", "-z", cwd=root)
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for token in raw.split("\0"):
        if not token:
            if current:
                entries.append(current)
                current = {}
            continue
        key, _, value = token.partition(" ")
        if key == "worktree":
            if current:
                entries.append(current)
            current = {"path": value, "prunable": False, "detached": False, "bare": False}
        elif key in ("prunable", "detached", "bare"):
            current[key] = True
        elif key in ("branch", "HEAD"):
            current[key] = value
    if current:
        entries.append(current)
    return entries


def checkout_of(root: Path, start: Path) -> Path:
    """The checkout of the repository ``root`` that contains ``start``: one of its linked worktrees, else ``root``.

    ``Settings.root`` is always the main checkout. A command about the code in front of the user asks here instead.
    The answer comes from the main repository's registry, never from a ``.git`` in ``start``. A quarantined worktree is
    refused before anything in it is read."""
    place, main = _real(start), _real(root)
    trees = [_real(entry["path"]) for entry in _worktree_entries(root)
             if not entry.get("bare") and not entry.get("prunable")]
    found = max((tree for tree in trees if _under(place, tree)), key=lambda tree: len(tree.parts), default=main)
    owner = harness_checkout(place)
    if found == main and owner is not None and _real(owner) == main:
        raise GitError(f"{start} is in a harness worktree directory, but not in a worktree git registered")
    if found == main:
        return root
    if not _under(found, main):
        _EXTERNAL.add(main)  # git calls there are pinned too, as in ``validate_resume_worktree``
    check_quarantine(found)
    return found


def prune_worktrees(root: Path) -> None:
    """Git prunes repository-wide. Leave the registry intact if a missing tree is still reserved."""
    with quarantine_operation(root):
        if check_quarantine(None):
            for entry in _worktree_entries(root):
                if entry.get("prunable"):
                    check_quarantine(Path(entry["path"]))
        git("worktree", "prune", cwd=root, check=False)


def validate_resume_worktree(settings: Settings, worktree: Path, expected_branch: str) -> Path:
    """Verify ``worktree`` is a live linked worktree of this repo with HEAD on ``expected_branch``."""
    root = _root(settings)
    try:
        resolved_wt = worktree.resolve(strict=True)
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise GitError(f"resume worktree does not exist: {worktree}") from exc
    if not resolved_wt.is_dir():
        raise GitError(f"resume worktree is not a directory: {resolved_wt}")
    if resolved_wt == resolved_root:
        raise GitError(f"cannot resume in main checkout: {resolved_wt}")
    check_quarantine(worktree)
    if not _under(resolved_wt, resolved_root):
        _EXTERNAL.add(resolved_root)  # git calls there are pinned too (``pin_for`` looks at every path)

    entries = _worktree_entries(root)
    match = next((entry for entry in entries if Path(entry["path"]).resolve() == resolved_wt), None)
    if match is None:
        raise GitError(f"worktree is not registered with repository {resolved_root}: {resolved_wt}")
    if match.get("prunable") or match.get("bare"):
        raise GitError(f"resume worktree is not a live linked worktree: {resolved_wt}")

    root_common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=root)).resolve()
    wt_common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=resolved_wt)).resolve()
    if wt_common != root_common:
        raise GitError(f"worktree {resolved_wt} does not share git common dir with {resolved_root}")

    expected_ref = f"refs/heads/{expected_branch}"
    if match.get("detached") or match.get("branch") != expected_ref:
        raise GitError(f"resume worktree {resolved_wt} is not on branch {expected_branch!r}")
    actual_ref = git("symbolic-ref", "-q", "HEAD", cwd=resolved_wt, check=False)
    if actual_ref != expected_ref:
        raise GitError(f"resume worktree {resolved_wt} HEAD is {actual_ref or 'detached'!r}, expected {expected_ref!r}")
    return resolved_wt


def unsaved_work(settings: Settings, worktree: Path, branch: str | None = None) -> list[str]:
    """Reasons removing this worktree would lose uncommitted or unmerged/unpushed work."""
    changes = changed_paths(worktree)
    links = set(link_entries(settings))
    paths = [path for _status, path in changes
             if not (path.strip("/") in links and (worktree / path).is_symlink())]
    reasons = []
    if paths:
        preview = ", ".join(paths[:3]) + (", …" if len(paths) > 3 else "")
        reasons.append(f"{len(paths)} uncommitted change{'s' if len(paths) != 1 else ''} ({preview})")

    base = configured_base(settings)
    base_ref = f"refs/heads/{base}"
    branch_refs = [f"refs/heads/{branch}"] if branch else []
    refs = git("for-each-ref", "--format=%(refname)", base_ref, *branch_refs, cwd=worktree).splitlines()
    tips = ["HEAD", *(ref for ref in branch_refs if ref in refs)]
    commits = git("log", "--format=%h %s", *tips, "--not",
                  *([base_ref] if base_ref in refs else []), "--remotes", cwd=worktree).splitlines()
    if commits:
        reason = f"{len(commits)} commit{'s' if len(commits) != 1 else ''} not merged or pushed ({commits[0]})"
        if base_ref not in refs:
            reason += f" — base branch '{base}' not found"
        reasons.append(reason)
    return reasons


@contextmanager
def unlink_runtime_links(worktree: Path, entries: list[str]) -> Iterator[None]:
    """Unlink runtime symlinks using verified parent fds, and restore them if Git refuses removal."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    unlinked = []
    with ExitStack() as opened:
        root_fd = None
        try:
            if entries:
                root_fd = os.open(worktree, flags)
                opened.callback(os.close, root_fd)
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise
        for relative in entries if root_fd is not None else ():
            path = Path(relative)
            if path.is_absolute() or not path.parts or ".." in path.parts:
                continue
            parent = root_fd
            try:
                for part in path.parts[:-1]:
                    parent = os.open(part, flags, dir_fd=parent)
                    opened.callback(os.close, parent)
                saved = os.readlink(path.name, dir_fd=parent)
                os.unlink(path.name, dir_fd=parent)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EINVAL):
                    raise
            else:
                unlinked.append((parent, path.name, saved))
        try:
            yield
        except GitError:
            for parent, name, saved in unlinked:
                with suppress(FileExistsError):
                    os.symlink(saved, name, dir_fd=parent)
            raise


def remove_worktree(settings: Settings, worktree: Path, branch: str | None = None, *,
                    delete_branch: bool = True, force: bool = False) -> None:
    root = _root(settings)
    with quarantine_operation(root, worktree):
        if not force:
            reasons = unsaved_work(settings, worktree, branch)
            if reasons:
                raise GitError("; ".join(reasons))
        with unlink_runtime_links(worktree, settings.section("worktree").get("link") or []):
            args = ("--force",) if force else ()
            git("worktree", "remove", *args, str(worktree), cwd=root, check=not force)
        if branch and delete_branch:
            git("branch", "-D", branch, cwd=root, check=not force)


# --- staging -----------------------------------------------------------------

@dataclass
class StageResult:
    staged: list[str] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)


def changed_paths(cwd: Path, *, untracked: bool = True) -> list[tuple[str, str]]:
    """(status, path) for every change in the working tree, untracked files listed one by one.

    ``untracked=False`` lists tracked changes only (staged or not).
    """
    mode = "--untracked-files=all" if untracked else "--untracked-files=no"
    raw = git("status", "--porcelain=v1", "-z", mode, SUBMODULES_SKIP, cwd=cwd)
    entries = raw.split("\0")
    result = []
    index = 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if not entry:
            continue
        status, path = entry[:2], entry[3:]
        if status[0] in "RC":
            index += 1  # the next field is the rename source
        result.append((status, path))
    return result


def _unborn_head(cwd: Path, process: GitProcess | None = None) -> bool:
    """True when HEAD names a branch that has no commit yet. A HEAD that is broken in any other way (a detached
    hash with no object, garbage) is not unborn: the caller then goes on to ``ls-tree`` and gets a ``GitError``."""
    process = process or git_process
    if process("rev-parse", "--verify", "-q", "HEAD", cwd=cwd).returncode == 0:
        return False
    return process("symbolic-ref", "-q", "HEAD", cwd=cwd).returncode == 0


def gitlink_paths(cwd: Path, *, process: GitProcess | None = None) -> set[str]:
    """Paths that are a gitlink (mode 160000) in the index or in HEAD, exactly as git lists them.

    It can only list git's own data and says nothing about the paths: a tree entry may be named ``..`` (``git mktree``
    accepts it), so a caller validates every path (``_unsafe_gitlink_path``) before it uses one on the file system or
    gives one to git. With no commit yet (HEAD names a branch that has no commit) only the index is listed; any
    other failure (a HEAD that cannot be resolved and is not an unborn branch, a failing ``ls-tree``) raises
    ``GitError``."""
    found: set[str] = set()
    listings = [git("ls-files", "-s", "-z", cwd=cwd, process=process)]
    if not _unborn_head(cwd, process):
        listings.append(git("ls-tree", "-r", "-z", "HEAD", cwd=cwd, process=process))
    for listing in listings:
        for entry in listing.split("\0"):
            meta, _, path = entry.partition("\t")
            if path and meta.startswith(GITLINK_MODE + " "):
                found.add(path)
    return found


def _unsafe_gitlink_path(path: str) -> bool:
    """True for a gitlink path that could leave the work tree or name git's own directory: an absolute path, an empty
    component, a ``.`` or ``..`` component, a backslash, a NUL, or a component that is ``.git`` in any case."""
    if not path or path.startswith("/") or "\\" in path or "\0" in path:
        return True
    return any(part in ("", ".", "..") or part.lower() == ".git" for part in path.split("/"))


def populated_gitlinks(cwd: Path, *, process: GitProcess | None = None) -> list[str]:
    """Gitlink paths (index or HEAD) whose work-tree directory has a ``.git`` (a file, a directory or a symlink).

    In that state git starts a child ``git status`` inside the directory. ``git worktree add`` never populates a
    submodule, so in a harness worktree it is something a worker did. ``cwd`` is the root of the work tree.
    A path that is unsafe (``_unsafe_gitlink_path``) is always reported and the file system is not touched for it:
    it fails closed, the run is blocked."""
    return sorted(link for link in gitlink_paths(cwd, process=process)
                  if _unsafe_gitlink_path(link) or os.path.lexists(cwd / link / ".git"))


def _populated_message(paths: list[str], outcome: str) -> str:
    return f"a submodule or nested repository is populated in the worktree ({', '.join(paths[:10])}); {outcome}"


def remove_planted_git(cwd: Path, link: str) -> bool:
    """Take the ``.git`` of the gitlink ``link`` out of the work tree without following a link; True when it is gone.

    No path is resolved after it was checked: the work-tree root is opened once and each component of ``link`` is
    opened with ``O_NOFOLLOW`` relative to the directory above it, so a process that swaps a directory for a symlink
    while this runs cannot redirect the removal (it keeps working on the directory it opened). A component that is a
    symlink (git would follow it into another directory's ``.git``) is itself the thing removed with ``unlink``; a
    missing one means nothing was planted. In the gitlink directory a ``.git`` file or symlink is unlinked (a link's
    target is not touched); a ``.git`` directory is first renamed to ``.git.ah-removed-<random>``, so it cannot be
    entered by its old name, and then removed with ``shutil.rmtree(..., dir_fd=...)``. Where ``rmtree`` cannot avoid
    symlink attacks nothing is removed and the result is False. True only when ``.git`` no longer exists in the
    opened directory; any other ``OSError`` gives False. An unsafe ``link`` (``_unsafe_gitlink_path``: ``..``, an
    absolute path, ...) gives False at once and touches nothing.

    ``_remove_planted_git`` is the same with a second result, for the message of a run that stays blocked."""
    return _remove_planted_git(cwd, link)[0]


def _remove_planted_git(cwd: Path, link: str) -> tuple[bool, str | None]:
    """``(removed, moved_to)``. ``moved_to`` is the work-tree path of the ``.git.ah-removed-<random>`` directory that
    ``.git`` was renamed to and that could not be deleted afterwards (it stays there: delete it by hand), else None."""
    if _unsafe_gitlink_path(link):
        return False, None
    guard_worktree(cwd)
    moved_to: str | None = None
    fds: list[int] = []
    try:
        fd = os.open(cwd, os.O_RDONLY | os.O_DIRECTORY)
        fds.append(fd)
        for part in link.split("/"):
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                return True, None
            except OSError as error:
                if error.errno not in (errno.ELOOP, errno.ENOTDIR):
                    raise
                if stat.S_ISLNK(os.lstat(part, dir_fd=fd).st_mode):
                    os.unlink(part, dir_fd=fd)
                return True, None  # a link was unlinked; otherwise a plain file: no ``.git`` can be below it
            fds.append(child)
            fd = child
        try:
            mode = os.lstat(".git", dir_fd=fd).st_mode
        except FileNotFoundError:
            return True, None
        if stat.S_ISDIR(mode):
            if not shutil.rmtree.avoids_symlink_attacks:
                return False, None
            quarantine = f".git.ah-removed-{secrets.token_hex(8)}"
            os.rename(".git", quarantine, src_dir_fd=fd, dst_dir_fd=fd)
            moved_to = f"{link}/{quarantine}"
            if stat.S_ISDIR(os.lstat(quarantine, dir_fd=fd).st_mode):
                shutil.rmtree(quarantine, dir_fd=fd)
            else:  # swapped for a link or file between the check and the rename: it is moved aside, unlink it
                os.unlink(quarantine, dir_fd=fd)
            moved_to = None
        else:
            os.unlink(".git", dir_fd=fd)
        try:
            os.lstat(".git", dir_fd=fd)
        except FileNotFoundError:
            return True, None
        return False, moved_to
    except OSError:
        return False, moved_to
    finally:
        for opened in fds:
            try:
                os.close(opened)
            except OSError:
                pass


def block_populated_gitlinks(cwd: Path) -> None:
    """Return when no gitlink of ``cwd`` (the root of the work tree) is populated. Otherwise remove each planted
    ``.git`` (``remove_planted_git``), take a gitlink that the index has and HEAD does not out of the index
    (``drop_staged_gitlinks``) and raise ``NestedRepositoryError``: the run ends ``blocked``, nothing is staged or
    committed from the worktree, and no later role, test or ``gh`` call starts in it."""
    populated = populated_gitlinks(cwd)
    if not populated:
        return
    stuck: list[str] = []
    moved: list[str] = []
    for link in populated:
        removed, moved_to = _remove_planted_git(cwd, link)
        if moved_to:
            moved.append(moved_to)
        elif not removed:
            stuck.append(link)
    dropped = drop_staged_gitlinks(cwd)
    outcome = "its .git was removed from the work tree"
    if stuck or moved:
        parts = []
        if stuck:
            parts.append(f"its .git could NOT be removed from {', '.join(stuck[:10])}; "
                         "remove it before using git there")
        if moved:
            parts.append(f"the planted .git was moved to {', '.join(moved[:10])} and could not be deleted; "
                         "delete that directory by hand")
        outcome = "; ".join(parts)
    if dropped:
        outcome += f"; a gitlink was removed from the index ({', '.join(dropped[:10])})"
    raise NestedRepositoryError(_populated_message(populated, outcome + "; nothing is committed from this worktree"))


def _nested(cwd: Path, path: str, status: str, gitlinks: set[str]) -> bool:
    """True when ``path`` (as ``changed_paths`` lists it) is, is inside, or has above it a nested repository or a
    gitlink. Such a path is never given to ``git add`` / ``git rm``: with a populated ``.git`` git would run a child
    ``git status`` inside it. A gitlink path that is unsafe (``_unsafe_gitlink_path``) is never used to look at the
    file system or given to git: it is only a name to compare with, and ``stage_safely`` has already blocked the run
    for it."""
    clean = path.strip("/")
    gitlinks = {link for link in gitlinks if not _unsafe_gitlink_path(link)}
    if not clean or clean in gitlinks or any(clean.startswith(link + "/") for link in gitlinks):
        return True
    full = cwd / clean
    if path.endswith("/") or (full.is_dir() and not full.is_symlink() and status.strip() != "D"):
        return True
    parts = clean.split("/")
    return any(os.path.lexists(cwd.joinpath(*parts[:depth], ".git")) for depth in range(1, len(parts) + 1))


def stage_safely(settings: Settings, cwd: Path) -> StageResult:
    """Stage the agent's changes path by path; refuse anything unsafe.

    A gitlink (in the index or in HEAD) whose directory has a ``.git`` (a worker planted one) ends the run first:
    ``block_populated_gitlinks`` removes the ``.git`` and raises ``NestedRepositoryError``, and nothing is staged.
    Any other nested repository or gitlink (the work-tree path is a directory, has a ``.git``, or is a gitlink in the
    index or in HEAD) is refused with ``NESTED_REASON`` and given to no git command that could look inside it."""
    root = _root(settings)
    operation = nullcontext() if _real(cwd) == _real(root) else quarantine_operation(root, cwd)
    with operation:
        protect = settings.protect() + list(settings.section("worktree").get("link") or [])
        max_bytes = int(float(settings.section("safety").get("max_file_mb", 5)) * 1024 * 1024)
        result = StageResult()
        block_populated_gitlinks(cwd)
        gitlinks = gitlink_paths(cwd)
        for status, path in changed_paths(cwd):
            full = cwd / path
            reason = None
            if is_protected(path, protect):
                reason = "protected path"
            elif full.is_symlink():
                reason = "symlink"
            elif _nested(cwd, path, status, gitlinks):
                reason = NESTED_REASON
            elif full.is_file() and full.stat().st_size > max_bytes:
                reason = f"larger than {max_bytes // (1024 * 1024)} MB"
            if reason:
                if (path.rstrip("/"), reason) not in result.refused and (path, reason) not in result.refused:
                    result.refused.append((path, reason))
                continue
            if status.strip() == "D" or not full.exists():
                git("rm", "-q", "--cached", "--ignore-unmatch", "--", path, cwd=cwd)
            else:
                git("add", "--", path, cwd=cwd)
            result.staged.append(path)
        return result


def _staged_entries(cwd: Path) -> list[tuple[str, str, str, str, str]]:
    """``(old mode, new mode, new sha, status, path)`` of what the index changes against HEAD. Index against a tree:
    nothing is opened, and ``SUBMODULES_SEE`` keeps a gitlink in the list."""
    raw = git("diff", "--cached", "--raw", "-z", "--no-renames", SUBMODULES_SEE, "HEAD", cwd=cwd)
    fields = raw.split("\0")
    entries = []
    for index in range(0, len(fields) - 1, 2):
        meta, path = fields[index], fields[index + 1]
        if not meta.startswith(":"):
            continue
        old_mode, new_mode, _old_sha, new_sha, status = meta[1:].split()
        entries.append((old_mode, new_mode, new_sha, status, path))
    return entries


def drop_staged_gitlinks(cwd: Path) -> list[str]:
    """Take every gitlink the index has and HEAD does not have (or has differently) out of the index; return the paths.

    Never ``git rm --cached`` (git runs a child ``git status`` in a populated submodule to check it): an added
    entry goes with ``update-index --force-remove``, a changed one is put back with ``reset``. The work tree is not
    touched. The caller ends the run ``blocked`` (``NestedRepositoryError``): a worker is not asked to fix this."""
    dropped = []
    for _old_mode, new_mode, _sha, status, path in _staged_entries(cwd):
        if new_mode != GITLINK_MODE or _unsafe_gitlink_path(path):
            continue  # an unsafe path goes to no git command; ``populated_gitlinks`` already blocks the run for it
        if status == "A":
            git("update-index", "--force-remove", "--", path, cwd=cwd)
        else:
            git("reset", "-q", "--", path, cwd=cwd)
        dropped.append(path)
    return dropped


def unsafe_staged(settings: Settings, cwd: Path) -> list[str]:
    """Reasons currently staged index entries must not be committed."""
    protect = settings.protect() + list(settings.section("worktree").get("link") or [])
    max_bytes = int(float(settings.section("safety").get("max_file_mb", 5)) * 1024 * 1024)
    problems: list[str] = []
    for _old_mode, new_mode, new_sha, status, path in _staged_entries(cwd):
        if status == "D":
            continue
        if new_mode == SYMLINK_MODE:
            problems.append(f"{path}: stages a symlink")
        elif new_mode == GITLINK_MODE:
            problems.append(f"{path}: stages a submodule/gitlink")
        elif new_mode.startswith("100") and new_sha != "0" * 40:
            size = int(git("cat-file", "-s", new_sha, cwd=cwd))
            if size > max_bytes:
                problems.append(f"{path}: larger than {max_bytes // (1024 * 1024)} MB")
        if is_protected(path, protect):
            problems.append(f"{path}: protected path")
    return problems


def commit_if_staged(cwd: Path, message: str, settings: Settings | None = None) -> bool:
    root = settings.root if settings is not None else None
    if root is None and (pin := pin_for(cwd)) is not None:
        root = next((trusted.root for trusted in _TRUSTED.values() if pin.common == trusted.common), None)
    operation = quarantine_operation(root, cwd) if root is not None else nullcontext()
    with operation:
        if settings is not None:
            problems = unsafe_staged(settings, cwd)
            if problems:
                raise GitError("refusing to commit unsafe staged changes:\n  " + "\n  ".join(problems))
        if not git("diff", "--cached", "--name-only", SUBMODULES_SEE, cwd=cwd):
            return False
        git("commit", "--no-verify", "-q", "-m", message, cwd=cwd)
        return True


# --- branch checks -----------------------------------------------------------

@dataclass
class DiffEntry:
    status: str
    path: str
    old_mode: str
    new_mode: str
    old: str  # blob ids
    new: str


def branch_diff(cwd: Path, base: str, head: str = "HEAD") -> list[DiffEntry]:
    for ref in (base, head):
        check_ref(ref, "diff ref")
    raw = git("diff", "--raw", "--no-abbrev", "-z", "--no-renames", SUBMODULES_SEE, f"{base}..{head}",
              cwd=cwd)  # tree against tree
    fields = raw.split("\0")
    entries = []
    for index in range(0, len(fields) - 1, 2):
        meta, path = fields[index], fields[index + 1]
        if not meta.startswith(":"):
            continue
        old_mode, new_mode, old, new, status = meta[1:].split()
        entries.append(DiffEntry(status=status, path=path, old_mode=old_mode, new_mode=new_mode, old=old, new=new))
    return entries


def file_text(cwd: Path, commit: str, path: str, limit: int) -> str | None:
    """A file as ``commit`` has it, ``None`` when it is over ``limit`` bytes. Nothing in the worktree is read."""
    blob = f"{check_ref(commit, 'commit')}:{path}"
    if int(git("cat-file", "-s", blob, cwd=cwd)) > limit:
        return None
    done = git_process("cat-file", "blob", blob, cwd=cwd, errors="replace")
    if done.returncode != 0:
        raise GitError(f"git cat-file {blob}: {done.stderr.strip()}")
    return done.stdout


def diff_text(cwd: Path, base: str, head: str = "HEAD", *, stat: bool = False, three_dot: bool = False) -> str:
    """The text of ``git diff base..head`` (or ``--stat``), for a reviewer's prompt.

    Computed by the harness with the hardened ``git_process``: ``--no-ext-diff`` and ``--no-textconv`` so a
    repository's ``diff.*`` / ``textconv`` drivers (programs the repository names) never run, no colour, and
    ``SUBMODULES_SEE`` so a gitlink cannot hide (``base`` and ``head`` are commits: tree against tree, nothing is
    opened). A Claude reviewer has no shell (``engines.claude_base_tools``), so it cannot run git itself."""
    for ref in (base, head):
        check_ref(ref, "diff ref")
    args = ["diff", "--no-ext-diff", "--no-textconv", "--no-color", SUBMODULES_SEE]
    if stat:
        args.append("--stat")
    spec = f"{base}{'...' if three_dot else '..'}{head}"
    done = git_process(*args, spec, cwd=cwd, errors="replace")
    if done.returncode != 0:
        raise GitError(f"git diff {spec}: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


# Paths that change what a worker or the shell runs when it starts in a directory: a worker's own settings, hooks and
# MCP servers (``.claude``, ``.codex``, ``.mcp.json``) and a direnv file (``.envrc``).
AGENT_CONFIG_PATHS = (".claude", ".codex", ".mcp.json", ".envrc")


def agent_config_fingerprint(cwd: Path, only: Collection[str] | None = None) -> dict[str, str]:
    """``path -> digest`` of every file under the agent-config paths of ``cwd`` (symlinks are not followed: a link is
    recorded by its target). Names match in any case (``.Claude``, ``.ENVRC``, ``.MCP.json``: a case-insensitive file
    system reads them as the real ones). An absent path has no entry, so a path that appears shows up as a
    difference. ``only``: read just these keys of another fingerprint (``.claude`` may hold whole worktrees)."""
    found: dict[str, str] = {}
    wanted = {name.casefold() for name in AGENT_CONFIG_PATHS}
    try:
        names = sorted(os.listdir(cwd))
    except OSError:
        names = []
    for name in names:
        if name.casefold() not in wanted:
            continue
        top = Path(cwd) / name
        stack = [top]
        while stack:
            path = stack.pop()
            relative = path.relative_to(cwd).as_posix()
            if only is not None and relative not in only and f"{relative}/" not in only:
                continue
            try:
                if path.is_symlink():
                    found[relative] = "link:" + os.readlink(path)
                elif path.is_dir():
                    found[relative + "/"] = "dir"
                    stack.extend(sorted(path.iterdir()))
                elif not path.is_file():  # reading a FIFO would wait for a writer
                    found[relative] = "special"
                else:
                    found[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                found[relative] = f"unreadable:{error.errno}"
    return found


def agent_config_changes(cwd: Path, before: dict[str, str]) -> list[str]:
    """Paths under the agent-config paths that appeared, changed or vanished since ``before``."""
    now = agent_config_fingerprint(cwd)
    return sorted(path for path in now.keys() | before.keys() if now.get(path) != before.get(path))


def untrusted_agent_config(root: Path, checkout: Path) -> list[str]:
    """Agent-config paths of a linked worktree that are not the same in the main checkout. A worker may have written
    them (a run can be resumed in any linked worktree), so no agent may start there.

    A symlink is always reported: the same relative target can hold other contents there. A path that only the main
    checkout has is not: files that are not in git, such as ``.envrc``, are never in a new worktree."""
    if _real(checkout) == _real(root):
        return []
    try:
        os.listdir(checkout)
    except OSError as error:  # an agent could still open a file there by its name
        raise GitError(f"cannot list {checkout}: {error.strerror}") from error
    present = agent_config_fingerprint(checkout)
    trusted = agent_config_fingerprint(root, only=present)
    return sorted(path for path, digest in present.items()
                  if trusted.get(path) != digest or digest.startswith(("link:", "special", "unreadable:")))


def unsafe_changes(settings: Settings, cwd: Path, base: str, head: str = "HEAD") -> list[str]:
    """Reasons this branch must not be pushed or merged."""
    protect = settings.protect() + list(settings.section("worktree").get("link") or [])
    problems = []
    for entry in branch_diff(cwd, base, head):
        if entry.status == "D":
            continue
        if entry.new_mode == SYMLINK_MODE:
            problems.append(f"{entry.path}: commits a symlink")
        elif entry.new_mode == GITLINK_MODE and entry.old_mode != GITLINK_MODE:
            problems.append(f"{entry.path}: adds a submodule/gitlink")
        if is_protected(entry.path, protect):
            problems.append(f"{entry.path}: protected path")
    return problems


def history_unverifiable(cwd: Path) -> str:
    """Why the history here cannot be checked commit by commit ('' when it can).

    A shallow repository or a ``grafts`` file changes what ``base..head`` contains: parents are cut or
    replaced, so a commit that a merge brings in may never be listed. Fail closed.
    """
    if git("rev-parse", "--is-shallow-repository", cwd=cwd) == "true":
        return "the repository is shallow: the history of a child cannot be verified"
    common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd))
    if (common / "info" / "grafts").exists():
        return "the repository has an info/grafts file: the history of a child cannot be verified"
    return ""


def history_problems(settings: Settings, cwd: Path, base: str, head: str) -> list[str]:
    """Problems in any single commit of ``base..head``, not only in their end-to-end diff.

    A path committed in round 1 and deleted in round 2 stays in the history that a merge would
    bring in, so every added or modified entry of every commit is checked: symlinks, gitlinks and
    the full protected set (``protected_violations``). Merge commits are compared with each parent.
    """
    raw = git("log", "-z", "--diff-merges=separate", "--raw", "--no-renames", "--no-ext-diff", SUBMODULES_SEE,
              "--format=", f"{base}..{head}", cwd=cwd)
    fields = raw.split("\0")
    problems: list[str] = []
    paths: list[str] = []
    index = 0
    while index < len(fields) - 1:
        meta = fields[index].lstrip("\n")
        index += 1
        if not meta.startswith(":"):
            continue
        if meta.startswith("::"):
            raise GitError(f"unexpected combined diff entry in git log output: {meta!r}")
        old_mode, new_mode, _old, _new, status = meta[1:].split()
        path = fields[index]
        index += 1
        if status.startswith("D"):
            continue
        if new_mode == SYMLINK_MODE:
            problems.append(f"{path}: commits a symlink")
        elif new_mode == GITLINK_MODE and old_mode != GITLINK_MODE:
            problems.append(f"{path}: adds a submodule/gitlink")
        paths.append(path)
    problems += protected_violations(settings, paths)
    return [f"protected path in child history: {problem}" for problem in dict.fromkeys(problems)]


def protected_violations(settings: Settings, paths: list[str]) -> list[str]:
    """Reasons paths (repo-relative, any case) touch the full protected set.

    Beyond ``unsafe_changes``: a ``.git`` component, the shell policy's write-protected and
    credential-store prefixes, secret-shaped file names at any depth, and the configured
    ``protect``/``[worktree] link`` rules.
    """
    from .core import shell_policy

    protect = settings.protect() + list(settings.section("worktree").get("link") or [])
    problems = []
    for path in dict.fromkeys(paths):
        parts = [part for part in path.split("/") if part]
        folded = "/".join(parts).casefold()
        reason = None
        if any(part.casefold() == ".git" for part in parts):
            reason = "inside .git"
        elif any(folded == store.casefold() or folded.startswith(store.casefold() + "/")
                 for store in shell_policy.PROTECTED_WRITE):
            reason = "protected write path"
        elif any(folded == store.casefold() or folded.startswith(store.casefold() + "/")
                 for store in shell_policy.CREDENTIAL_STORES):
            reason = "credential store"
        elif any(shell_policy.secret_name(Path(part)) for part in parts):
            reason = "secret-shaped file name"
        elif is_protected(path, protect):
            reason = "protected path"
        if reason:
            problems.append(f"{path}: {reason}")
    return problems


# --- plumbing for fenced integration -----------------------------------------

def update_ref(cwd: Path, ref: str, new: str, old: str) -> None:
    """Move ``ref`` to ``new`` only while it still is ``old`` (compare-and-swap)."""
    git("update-ref", ref, new, old, cwd=cwd)


def write_tree(cwd: Path) -> str:
    return git("write-tree", cwd=cwd)


def commit_tree(cwd: Path, tree: str, parents: list[str], message: str) -> str:
    args = ["-c", "commit.gpgsign=false", "commit-tree", tree, "-m", message]
    for parent in parents:
        args += ["-p", parent]
    return git(*args, cwd=cwd)


def merge_tree_commit(cwd: Path, first: str, second: str, message: str) -> str:
    """A commit with both parents whose tree is the clean merge of ``second`` into ``first``.

    Uses ``git merge-tree --write-tree`` (git 2.38+). Raises ``GitError`` on a conflict or an
    older git, so callers fail closed.
    """
    completed = git_process("merge-tree", "--write-tree", first, second, cwd=cwd)
    if completed.returncode != 0:
        detail = (completed.stderr.strip() or completed.stdout.strip()).splitlines()
        raise GitError("cannot merge trees: " + (detail[0] if detail else f"exit {completed.returncode}"))
    lines = completed.stdout.splitlines()
    tree = lines[0].strip() if lines else ""
    if len(tree) not in (40, 64) or any(char not in "0123456789abcdef" for char in tree):
        raise GitError(f"cannot merge trees: unexpected output {completed.stdout[:80]!r}")
    return commit_tree(cwd, tree, [first, second], message)


def _exclude_pattern(entry: str) -> str:
    """``/<entry>`` as a literal, anchored ``git clean -e`` pattern (glob characters escaped)."""
    return "/" + "".join("\\" + char if char in "\\*?[" else char for char in entry)


def untracked(cwd: Path) -> list[str]:
    """The untracked files that are not ignored, one by one."""
    return [path for status, path in changed_paths(cwd) if status == "??"]


def clean_untracked(settings: Settings, cwd: Path, *, keep: list[str] | None = None,
                    spare: list[str] | None = None) -> None:
    """Remove untracked files and directories: ``git clean -fd``, or ``-fdx`` when ``keep`` is given.

    Without ``keep`` ignored files stay. With ``keep`` (a list, possibly empty) ignored files go too, except
    the ``keep`` entries. Either way every ``[worktree] link`` entry is excluded so the runtime links are
    kept, and ``clean`` does not follow symlinks, so a link target is never touched. Entries are normalised
    first (``./data`` and ``data/`` are ``data``). ``spare`` names more files that stay, in either case.
    """
    args = ["clean", "-ffdxq" if keep is not None else "-fdq"]
    for entry in normalise_entries([*link_entries(settings), *(keep or []), *(spare or [])]):
        args += ["-e", _exclude_pattern(entry)]
    git(*args, cwd=cwd)


def merge_base(cwd: Path, first: str, second: str) -> str:
    return git("merge-base", first, second, cwd=cwd)


def is_ancestor(cwd: Path, ancestor: str, descendant: str) -> bool:
    return git_process("merge-base", "--is-ancestor", ancestor, descendant, cwd=cwd).returncode == 0


def local_paths_at_risk(settings: Settings, branch: str, base: str) -> list[str]:
    """Paths the branch adds that already exist untracked or ignored in the main
    checkout. Merging would make git overwrite them (an ignored directory is
    deleted without warning)."""
    root = _root(settings)
    tracked = set(git("ls-files", "-z", cwd=root).split("\0"))
    risky = []
    for entry in branch_diff(root, base, branch):
        if entry.status != "A":
            continue
        parts = entry.path.split("/")
        for depth in range(1, len(parts) + 1):
            prefix = "/".join(parts[:depth])
            local = root / prefix
            if (local.exists() or local.is_symlink()) and prefix not in tracked:
                # A tracked directory is fine; an untracked/ignored file or directory is not.
                if local.is_dir() and not local.is_symlink() and any(p.startswith(prefix + "/") for p in tracked):
                    continue
                risky.append(prefix)
                break
    return sorted(set(risky))


def check_branch_worktree(root: Path, branch: str) -> None:
    """A branch can be merged from the main checkout. Check the linked tree that owns it."""
    if not check_quarantine(None):
        return
    ref = f"refs/heads/{branch.removeprefix('refs/heads/')}"
    for entry in _worktree_entries(root):
        if entry.get("branch") == ref and _real(entry["path"]) != _real(root):
            check_quarantine(Path(entry["path"]))


def merge_locally(settings: Settings, branch: str, base_branch: str | None = None) -> str:
    """Guarded ``git merge --no-ff`` of ``branch`` into the base branch of the main checkout."""
    root = _root(settings)
    with quarantine_operation(root):
        target = check_ref(base_branch, "base branch") if base_branch else configured_base(settings)
        check_ref(branch, "branch")
        check_branch_worktree(root, branch)
        current = git("rev-parse", "--abbrev-ref", "HEAD", cwd=root)
        if current != target:
            raise GitError(f"main checkout is on {current!r}, not {target!r}")
        if git("status", "--porcelain", "--untracked-files=no", SUBMODULES_SKIP, cwd=root):
            raise GitError("main checkout has uncommitted changes to tracked files")
        # A merge of the user's own can leave no change to see; the abort below would throw it away.
        if git("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=root, check=False):
            raise GitError("main checkout has a merge in progress")
        merge_base = git("merge-base", "--end-of-options", target, branch, cwd=root)
        problems = unsafe_changes(settings, root, merge_base, branch)
        risky = local_paths_at_risk(settings, branch, merge_base)
        if risky:
            problems += [f"{path}: exists locally (untracked/ignored); the merge would overwrite it" for path in risky]
        if problems:
            raise GitError("refusing to merge:\n  " + "\n  ".join(problems))
        try:
            git("merge", "--no-verify", "--no-ff", "-q", "-m", f"Merge {branch}", "--end-of-options", branch, cwd=root)
        except GitError as exc:  # the checkout is the user's: never left inside a merge
            undone = git_process("merge", "--abort", cwd=root).returncode == 0
            raise GitError(f"merging {branch} failed{' and was undone' if undone else ''}: {exc}") from exc
        return git("rev-parse", "--short", "HEAD", cwd=root)


def _fingerprint_entry(parent: int, path: Path, record: Callable[..., None], expected: int | None = None) -> None:
    name = os.fsencode(path)
    try:
        before = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        if expected is None:
            raise
        record(name, b"missing")
        return
    kind = stat.S_IFMT(before.st_mode)
    if kind == stat.S_IFLNK:
        raise GitFingerprintError(f"symlink in Git fingerprint: {path}")
    if kind not in (stat.S_IFDIR, stat.S_IFREG) or (expected is not None and kind != expected):
        raise GitFingerprintError(f"unexpected file type in Git fingerprint: {path}")

    flags = os.O_DIRECTORY if kind == stat.S_IFDIR else os.O_NONBLOCK
    try:
        entry = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=parent)
    except OSError as exc:
        raise GitFingerprintError(f"cannot open Git fingerprint input {path}: {exc}") from exc
    try:
        opened = os.fstat(entry)
        if stat.S_IFMT(opened.st_mode) != kind or not os.path.samestat(before, opened):
            raise GitFingerprintError(f"Git fingerprint input changed while opening: {path}")
        executable = bytes([opened.st_mode & 0o111])
        if kind == stat.S_IFDIR:
            record(name, b"directory", executable)
            for child in sorted(os.listdir(entry)):
                _fingerprint_entry(entry, path / child, record)
        else:
            with open(entry, "rb", closefd=False) as handle:
                record(name, b"file", executable, handle.read())
        after = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if stat.S_IFMT(after.st_mode) != kind or not os.path.samestat(opened, after):
            raise GitFingerprintError(f"Git fingerprint input changed while reading: {path}")
    finally:
        os.close(entry)


def git_fingerprint(cwd: Path, base: str) -> str:
    """Fingerprint the common Git config, hooks, and exact local base tip."""
    check_ref(base, "[git] base")
    digest = hashlib.sha256()

    def record(*fields: bytes) -> None:
        for value in fields:
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)

    try:
        common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd))
    except GitError as exc:
        raise GitFingerprintError(f"cannot resolve common Git directory: {exc}") from exc

    try:
        parent = os.open(common, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            _fingerprint_entry(parent, Path("config"), record, stat.S_IFREG)
            _fingerprint_entry(parent, Path("hooks"), record, stat.S_IFDIR)
        finally:
            os.close(parent)
    except OSError as exc:
        raise GitFingerprintError(f"cannot read Git fingerprint input: {exc}") from exc

    ref = f"refs/heads/{base}"
    tip = next((sha for name, sha in (line.split() for line in _head_refs(cwd, base, "%(refname) %(objectname)"))
                if name == ref), "")
    record(ref.encode(), tip.encode())
    return digest.hexdigest()


def _root(settings: Settings) -> Path:
    if settings.root is None:
        raise GitError("not inside a git repository")
    try:
        trust_repository(settings.root, settings.state_dir)
    except OSError as exc:  # git itself is missing: the call that follows reports it
        raise GitError(f"cannot run git: {exc}") from exc
    return settings.root


def has_remote(settings: Settings) -> bool:
    remote = settings.section("git").get("remote", "origin")
    return remote in git("remote", cwd=_root(settings), check=False).split()


def ensure_state_ignored(root: Path) -> bool:
    """Add ``.agent-harness/state/`` to .gitignore; True when the file changed."""
    gitignore = root / ".gitignore"
    line = "/.agent-harness/state/"
    text = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
    if line in text.splitlines():
        return False
    gitignore.write_text(text + ("" if text.endswith("\n") or not text else "\n") + line + "\n", encoding="utf-8")
    return True
