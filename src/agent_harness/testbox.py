"""Prepare and run an isolated test command in a registered harness worktree.

Each rule under "Test policy" in docs/DESIGN.md has one function here that applies it, and every caller uses that
function: ``_home``, ``_location``, ``_inside``/``sandbox.within``, ``_private_directory``, ``_registered`` with
``_check_contents``, and ``gitops.bounded_process``.
"""

import ctypes
import fcntl
import os
import pwd
import re
import shlex
import stat
import sys
import time
import unicodedata
import uuid
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice
from pathlib import Path

from . import gitops
from .config import PROJECT_DIR, Settings, project_tests, tests_timeout, user_dir
from .core import quarantine, sandbox

_HOMEBREW = Path("/opt/homebrew")
_BREW_READS = ("bin", "Cellar", "opt", "lib", "libexec", "share", "Frameworks", "etc/openssl@3", "etc/ca-certificates")
_DEVELOPER_LINK = Path("/var/db/xcode_select_link")
_DEVELOPER_DEFAULTS = (Path("/Library/Developer/CommandLineTools"), Path("/Applications/Xcode.app/Contents/Developer"))
_BROAD_ROOTS = tuple(map(Path, (
    "/", "/Users", "/usr", "/usr/local", "/opt", "/private", "/private/var", "/Applications",
)))
_CREDENTIALS = (".ssh", ".aws", ".gnupg", ".config/gh", ".codex", ".claude", ".netrc", ".npmrc", ".pypirc",
                ".docker", ".kube", "Library")
# Where these tools keep credentials when the user moved them.
_CREDENTIAL_ENV = ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "GH_CONFIG_DIR", "GNUPGHOME", "DOCKER_CONFIG",
                   "AWS_SHARED_CREDENTIALS_FILE", "AWS_CONFIG_FILE", "NETRC", "NPM_CONFIG_USERCONFIG",
                   "npm_config_userconfig")
_COMMON_READS = ("HEAD", "config", "packed-refs", "shallow", "info/exclude", "objects", "refs")
_DEPENDENCY_LINKS = ("node_modules", ".venv", "venv")
_WALK_ENTRIES = 200_000
_WALK_SECONDS = 5
_ACL_TYPE_EXTENDED = 0x100  # sys/acl.h
_SCRATCH_SECONDS = 60
_SCRATCH_NAMES = 65_536  # of one directory held in memory at a time
_CLEAN_SCRATCH_SECONDS = 1800  # for `ah clean`, which a person can interrupt
_CLEAN_FACTOR = 10  # removing a worker's node_modules takes longer than looking at a clean tree
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_BASE_PATH = (Path("/usr/bin"), Path("/bin"))
_IDENTITY = "sandbox"
_RECORDS = ".local/state/agent-harness/sandbox/records"

Command = str | Sequence[str]


class PolicyRefused(ValueError):
    """Test policy could not be applied."""


@dataclass(frozen=True)
class Prepared:
    request: sandbox.ExecRequest
    scratch: Path
    verify: Callable[[], None]  # repeats the worktree checks once no other run can change the worktree
    unlock: Callable[[], None]


def _is(path: Path, other: Path) -> bool:
    """True when both resolved paths are the same existing file or directory."""
    try:
        return os.path.samestat(path.lstat(), other.lstat())
    except OSError:
        return False


def _inside(path: Path, root: Path) -> bool:
    """True for a resolved path in ``root`` itself. ``within`` also accepts a root spelled in another case, which is
    another directory on a case-sensitive volume: right for a refusal, wrong for a permission or an exception."""
    return any(_is(parent, root) for parent in (path, *path.parents))


@dataclass(frozen=True)
class _Scope:
    home: Path
    checkout: Path
    unavailable: tuple[Path, ...]

    def narrow(self, path: Path) -> Path:
        root = sandbox.real_path(path)
        if any(sandbox.within(broad, root) for broad in (*_BROAD_ROOTS, self.home)):
            raise PolicyRefused(f"{path} resolves to {root}, which is too broad; select the installation or binary")
        if sandbox.within(root, _HOMEBREW) and not any(
            _inside(root, _HOMEBREW / name) for name in _BREW_READS
        ):
            raise PolicyRefused(f"{path} resolves to {root}, outside the supported Homebrew tool paths")
        return root

    def tool(self, path: Path) -> Path:
        root = self.narrow(path)
        for protected in (self.checkout, *self.unavailable):
            if sandbox.overlaps(root, protected):
                raise PolicyRefused(f"{path} resolves to {root}, which overlaps protected path {protected}")
        if _in_checkout(root):
            raise PolicyRefused(f"{path} resolves into a checkout; use a tool installation outside checkouts")
        if not (root.is_dir() or root.is_file()):
            raise PolicyRefused(f"{path} must resolve to a directory or regular file")
        return root

    def derived(self, path: Path) -> Path | None:
        try:
            return self.tool(path)
        except (OSError, ValueError):
            return None


def _in_checkout(path: Path) -> bool:
    # Homebrew may manage its prefix through Git. The bounded Homebrew layout is handled separately.
    return any(not _is(parent, _HOMEBREW) and os.path.lexists(parent / ".git") for parent in (path, *path.parents))


def _tables(value: object) -> list[dict]:
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [item for item in items if isinstance(item, dict)]


def _credential_roots(home: Path, checkout: Path, data: dict) -> tuple[Path, ...]:
    paths = [home / name for name in _CREDENTIALS]
    moved = [value for name in _CREDENTIAL_ENV if (value := os.environ.get(name))]
    if config_home := os.environ.get("XDG_CONFIG_HOME"):
        moved.append(os.path.join(config_home, "gh"))
    moved.extend(filter(None, os.environ.get("KUBECONFIG", "").split(os.pathsep)))  # the only list among them
    # A shell expands ~ in a variable and some programs do too, others take it literally: protect both.
    places = [place for value in moved for place in (Path.cwd() / value, _location(value))]
    # Each as its reader in ``engines`` and ``core.providers`` finds it.
    for tables, key, base in (("accounts", "codex_home", None), ("gateways", "token_file", checkout),
                              ("providers", "token_file", checkout)):
        places.extend(_location(value, base) for table in _tables(data.get(tables))
                      if isinstance(value := table.get(key), str) and value)
    for path in places:
        if path.is_dir() or path.is_file() or not path.exists():  # not /dev/null, which every program needs
            paths.append(path)
    if home.is_dir():
        paths.extend(sorted(path for path in home.iterdir() if path.name.casefold().startswith((".codex", ".claude"))))
    paths.append(Path.cwd() / user_dir())
    return tuple(dict.fromkeys(sandbox.real_path(path, missing=True) for path in paths))


def _account_home() -> Path:
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def blocking_records(worktree: Path | None = None) -> list[quarantine.Record]:
    """Use the account's records even for a caller with a different HOME."""
    try:
        directory = _account_home() / _RECORDS
    except KeyError as exc:
        raise PolicyRefused("cannot locate the account's execution records") from exc
    try:
        directory.lstat()
    except FileNotFoundError:
        return []
    if worktree is None:
        return quarantine.blocking_records(directory)
    return quarantine.check(directory, worktree)


def _home() -> Path:
    """The home of the account, which HOME must name too: with two homes, credentials would be protected in one of them
    and execution records kept in either."""
    try:
        home = sandbox.real_path(_account_home())
    except KeyError as exc:
        raise PolicyRefused("the harness user has no account entry, and so no home directory") from exc
    if not _is(home, sandbox.real_path(Path.home(), missing=True)):
        raise PolicyRefused(f"HOME names {Path.home()}, but the home directory of this account is {home}; unset HOME")
    return home


def _location(value: str | Path, base: Path | None = None) -> Path:
    """A path from the configuration or the environment, as the tool that uses it finds it. ``link/..`` is kept: it
    leads to the parent of the link's target, so it must not be shortened before links are resolved."""
    return (base or Path.cwd()) / os.path.expanduser(value)


def _configured(name: str, entry: str, base: Path | None = None) -> Path:
    """A path option of the user: absolute, below ``~``, or, with a ``base``, relative to it."""
    path = Path(os.path.expanduser(entry))
    if not path.is_absolute() and (base is None or not entry or entry.startswith("~") or ".." in path.parts):
        raise PolicyRefused(f"{name} {entry!r} must be absolute" + (f" or a path inside {base}" if base else ""))
    return _location(entry, base)


def _private_directory(base: Path, path: Path) -> Path:
    """Create ``path`` for the harness user alone. Nobody else may write to a directory from ``base`` down to it, or
    they could put another one in its place."""
    if sandbox.real_path(path, missing=True, no_symlinks=True) != path:  # else other directories would be checked
        raise PolicyRefused(f"{path} must not lead through a symlink")
    chain = [path, *path.parents]
    for directory in reversed(chain[:chain.index(base) + 1]):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = directory.lstat()
        others = 0o077 if directory == path else 0o022
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & others:
            raise PolicyRefused(f"{directory} must be a directory of the harness user that nobody else can "
                                + ("open" if directory == path else "write to"))
    return path


def private_directory() -> Path:
    """A directory of the harness user that no worker can write: not in a worktree, not a temporary directory (those
    are writable for a Codex worker)."""
    home = _home()
    return _private_directory(home, home / _RECORDS).parent


def sandbox_directory(checkout: Path) -> Path:
    state = checkout / PROJECT_DIR / "state"
    return _private_directory(state, state / "sandbox")


@contextmanager
def admission_lock(checkout: Path) -> Iterator[None]:
    """While it is held, no sandboxed run of this project starts."""
    directory = sandbox_directory(checkout)
    with quarantine.project_lock(directory):
        yield


def _check_relative_denies(options: dict, tree: Path) -> None:
    for entry in options.get("deny_roots", []):
        if not os.path.isabs(os.path.expanduser(entry)) and os.path.lexists(tree / entry):
            raise PolicyRefused(f"deny root {tree / entry} exists in the worktree; remove it before running tests")


def _denies(options: dict, checkout: Path, tree: Path, credentials: tuple[Path, ...],
            internal: tuple[Path, ...]) -> tuple[Path, ...]:
    paths = list(credentials)
    for entry in options.get("deny_roots", []):
        path = _configured("deny root", entry, checkout)
        if sandbox.within(Path(os.path.normpath(path)), tree):
            raise PolicyRefused(f"deny root {path} is inside the worktree; move the protected path")
        paths.append(sandbox.real_path(path, missing=True))
    for path in paths:
        if any(sandbox.overlaps(path, root) for root in (tree, *internal)):
            raise PolicyRefused(f"deny root {path} overlaps the worktree or sandbox state; move the protected path")
    return tuple(dict.fromkeys(paths))


def _git_reads(pin: gitops.WorktreePin) -> tuple[Path, ...]:
    admin = sandbox.real_path(pin.git_dir, no_symlinks=True)
    reads = [admin]
    for name in _COMMON_READS:
        path = pin.common / name
        if not os.path.lexists(path):
            continue
        root = sandbox.real_path(path, no_symlinks=True)
        expected = root.is_dir() if name in ("objects", "refs") else root.is_file()
        if not expected:
            raise PolicyRefused(f"repair the unexpected git entry at {path}")
        reads.append(root)
    return tuple(reads)


def _python_prefix(bin_dir: Path) -> Path | None:
    prefix = bin_dir.parent
    if bin_dir.name == "bin" and any(path.is_dir() for path in (prefix / "lib").glob("python3.*")):
        return prefix
    return None


def _dependency(options: dict, scope: _Scope) -> tuple[Path | None, bool, Path | None, Path | None]:
    """Return the bundle, whether it is a venv, its base Python grant and its node_modules."""
    if "dependency_dir" not in options:
        return None, False, None, None
    supplied = _configured("dependency_dir", options["dependency_dir"])
    if supplied.is_symlink():
        raise PolicyRefused(f"dependency_dir {supplied} is a symlink; configure the actual directory")
    try:
        bundle = sandbox.real_path(supplied)
    except OSError as exc:
        raise PolicyRefused(f"dependency_dir: {exc}") from None
    if not bundle.is_dir() or sandbox.within(scope.home, bundle) or sandbox.within(scope.checkout, bundle):
        raise PolicyRefused(f"dependency_dir {bundle} must be a directory that does not contain the home or checkout")
    try:
        scope.narrow(bundle)
    except PolicyRefused as exc:
        raise PolicyRefused(f"dependency_dir: {exc}") from None
    if gitops.harness_checkout(supplied) is not None or any(
        sandbox.overlaps(bundle, path) or sandbox.overlaps(Path(os.path.normpath(supplied)), path)
        for path in scope.unavailable
    ):
        raise PolicyRefused(f"dependency_dir {bundle} overlaps a protected path or worktree; move the bundle")
    cfg, modules = bundle / "pyvenv.cfg", bundle / "node_modules"
    venv = os.path.lexists(cfg)
    node = os.path.lexists(modules)
    if not venv and not node:
        raise PolicyRefused(f"dependency_dir {bundle} needs a pyvenv.cfg or node_modules directory")
    if node and (not modules.is_dir() or not _inside(sandbox.real_path(modules), bundle)):
        raise PolicyRefused(f"{modules} must be a directory inside dependency_dir")
    base = None
    if venv:
        if cfg.is_symlink() or not cfg.is_file() or cfg.stat().st_size > 16_384:
            raise PolicyRefused(f"{cfg} must be a small regular file; recreate the venv")
        fields = {key.strip(): value.strip() for key, _, value in
                  (line.partition("=") for line in cfg.read_text(encoding="utf-8").splitlines())}
        if not (home := fields.get("home")):
            raise PolicyRefused(f"{cfg} needs a base interpreter home; recreate the venv")
        bin_path = bundle / "bin"
        if not bin_path.is_dir() or not _inside(sandbox.real_path(bin_path), bundle):
            raise PolicyRefused(f"{bin_path} must be a directory inside dependency_dir; recreate the venv")
        bin_dir = sandbox.real_path(home)
        if not any(_is(bin_dir, sandbox.real_path(path)) for path in _BASE_PATH):
            prefix = _python_prefix(bin_dir)
            if prefix is None:
                raise PolicyRefused(f"{cfg} names an unsupported Python installation at {bin_dir}; recreate the venv")
            base = scope.tool(prefix)
    return bundle, venv, base, modules if node else None


def _scan_dependencies(tree: Path, bundle: Path | None, *, process: gitops.GitProcess = gitops.bounded_process,
                       log: Callable[[str], None] | None = None) -> None:
    """Use the same walk for cleanup and refusal. Only the first, pre-admission walk may remove anything."""
    candidates: list[tuple[Path, Path]] = []
    tracked: set[str] | None = None
    factor = 1 if log is None else _CLEAN_FACTOR
    entries_left = _WALK_ENTRIES * factor
    deadline = time.monotonic() + _WALK_SECONDS * factor

    def check_limit(path: Path) -> None:
        if entries_left < 0 or time.monotonic() >= deadline:
            raise PolicyRefused(f"dependency scan limit reached at {path}; reduce files in the worktree")

    def key(name: str) -> str:
        return unicodedata.normalize("NFD", name).casefold()

    def protected(path: Path) -> bool:
        nonlocal tracked
        if tracked is None:
            index = gitops.git("ls-files", "--cached", "-z", cwd=tree, process=process)
            head = gitops.git("ls-tree", "-r", "--name-only", "-z", "HEAD", cwd=tree, process=process)
            tracked = set()
            for name in (index + head).split("\0"):
                relative = Path(key(name))
                tracked.update(parent.as_posix() for parent in (relative, *relative.parents))
        relative = path.relative_to(tree)
        return (any(part.casefold() == ".git" for part in relative.parts)
                or key(relative.as_posix()) in tracked)

    def visit(fd: int, path: Path, dependency: Path | None = None, depth: int = 0, *,
              removing: bool = False) -> bool:
        nonlocal entries_left
        if depth > 128:
            raise PolicyRefused(f"dependency scan limit reached at {path}; reduce directory depth")
        check_limit(path)
        if dependency is None:
            try:
                os.stat("pyvenv.cfg", dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                if path.name.casefold() == "node_modules":
                    dependency = path
            else:
                dependency = path
            removing = dependency is not None and log is not None and depth > 0 and not protected(path)
        with os.scandir(fd) as entries:
            for entry in entries:
                child = path / entry.name
                entries_left -= 1
                check_limit(child)
                if entry.is_dir(follow_symlinks=False):
                    child_fd = os.open(entry.name, _DIR_FLAGS, dir_fd=fd)
                    try:
                        remove_child = visit(child_fd, child, dependency, depth + 1, removing=removing)
                    finally:
                        os.close(child_fd)
                    if remove_child:
                        os.rmdir(entry.name, dir_fd=fd)
                        if not removing and log is not None:
                            log(f"removed dependency directory {child.relative_to(tree)!r}")
                    continue
                if removing:
                    os.unlink(entry.name, dir_fd=fd)
                    continue
                if entry.is_symlink() and (dependency is not None or entry.name.casefold() in _DEPENDENCY_LINKS):
                    # Inside a dependency directory a link may also stay in it: everything there must be tracked.
                    allowed = [root for root in (bundle, dependency) if root is not None]
                    try:
                        target = sandbox.real_path(child)
                    except (OSError, ValueError):
                        target = None
                    if target is None or not any(_inside(target, root) for root in allowed):
                        if (log is not None and entry.name.casefold() in _DEPENDENCY_LINKS
                                and not protected(child)):
                            os.unlink(entry.name, dir_fd=fd)
                            log(f"removed dependency link {child.relative_to(tree)!r}")
                            continue
                        raise PolicyRefused(f"{child} must link into dependency_dir; remove or relink it")
                if dependency is not None:
                    candidates.append((child, dependency))
        return removing

    fd = os.open(tree, _DIR_FLAGS)
    try:
        visit(fd, tree)
        check_limit(tree)
    finally:
        os.close(fd)
    if candidates:
        tracked = set(gitops.git("ls-files", "--cached", "-z", cwd=tree, process=process).split("\0"))
        for child, dependency in candidates:
            if child.relative_to(tree).as_posix() not in tracked:
                raise PolicyRefused(f"{dependency} has mutable dependencies at {child}; remove them or "
                                    "link to dependency_dir")


def _brew_roots(scope: _Scope) -> tuple[Path, ...]:
    return tuple(root for name in _BREW_READS if (root := scope.derived(_HOMEBREW / name)) is not None
                 and _inside(root, _HOMEBREW))


def _tool_roots(scope: _Scope, name: str, entry: Path, binary: Path) -> tuple[Path, ...]:
    if _inside(binary, _HOMEBREW):
        brew = _brew_roots(scope)
        return (*brew, binary) if any(_inside(binary, root) for root in brew) else ()
    if name in ("node", "npm"):
        modules = [path.parent.parent / "lib" / "node_modules" for path in (entry, binary)
                   if path.parent.name == "bin"]
        modules.extend(path for path in binary.parents if path.name == "node_modules" and path.parent.name == "lib")
        return (binary, *(root for path in modules if (root := scope.derived(path)) is not None))
    if re.fullmatch(r"python(?:3(?:\.\d+)?)?", name):
        prefix = _python_prefix(binary.parent)
        if prefix is not None and (root := scope.derived(prefix)) is not None:
            return (root,)
    return (binary,)


def _other_venv(path: Path, bundle: Path | None) -> bool:
    return any(os.path.lexists(parent / "pyvenv.cfg") and (bundle is None or not _inside(parent, bundle))
               for parent in path.parents)


def _search_path() -> tuple[Path, ...]:
    return tuple(Path(path) for path in os.get_exec_path() if os.path.isabs(path))


def _toolchain(options: dict, scope: _Scope, first: str, bundle: Path | None
               ) -> tuple[tuple[Path, ...], tuple[Path, ...], Path | None, Path | None, dict[str, Path]]:
    """Return read grants, PATH directories, the developer and uv Python directories, and links to recreate."""
    reads = []
    for entry in options.get("toolchain_roots", []):
        try:
            reads.append(scope.tool(_configured("path", entry)))
        except (OSError, ValueError) as exc:
            raise PolicyRefused(f"toolchain_roots entry {entry!r}: {exc}") from exc

    developer = next((root for path in (_DEVELOPER_LINK, *_DEVELOPER_DEFAULTS)
                      if (root := scope.derived(path)) is not None and root.is_dir()), None)
    if developer is not None:
        reads.append(developer)
    uv_data = Path(os.environ.get("XDG_DATA_HOME") or scope.home / ".local" / "share")
    uv_install = scope.derived(Path(os.environ.get("UV_PYTHON_INSTALL_DIR") or uv_data / "uv" / "python"))
    if uv_install is not None and uv_install.is_dir():
        reads.append(uv_install)
    else:
        uv_install = None

    directories: dict[Path, Path] = {}  # as spelled on PATH -> resolved
    symlinked: dict[str, tuple[Path, Path]] = {}
    programs = ["python3", "uv", "node", "npm", "git"]
    if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", first):
        programs.append(first)
    search = _search_path()
    for name in dict.fromkeys(programs):
        for directory in search:
            entry = directory / name
            if not entry.is_file() or not os.access(entry, os.X_OK):
                continue
            # Check the PATH spelling too, before symlink resolution erases a venv or checkout.
            resolved_dir = scope.derived(directory)
            if resolved_dir is None or _in_checkout(entry) or _other_venv(entry, bundle):
                continue
            binary = scope.derived(entry)
            if binary is None or _other_venv(binary, bundle):
                continue
            grants = _tool_roots(scope, name, entry, binary)
            if not grants:
                continue
            if resolved_dir in _BASE_PATH or (developer is not None and _inside(resolved_dir, developer)):
                continue
            reads.extend(grants)
            directories[directory] = resolved_dir
            if (resolved_dir / name).is_symlink():
                symlinked[name] = resolved_dir / name, binary
            break
    # The core grants only resolved paths, so a link outside every granted directory cannot be followed.
    links = {name: binary for name, (entry, binary) in symlinked.items()
             if not any(root.is_dir() and _inside(entry.parent, root) for root in reads)}
    ordered = dict.fromkeys(directories[path] for path in search if path in directories)
    return tuple(reads), tuple(ordered), developer, uv_install, links


def _argv(command: Command) -> tuple[tuple[str, ...], str]:
    if isinstance(command, str):
        if not command.strip() or "\0" in command:
            raise PolicyRefused("configure a nonempty test command without NUL characters")
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        try:
            first = lexer.get_token() or ""
        except ValueError:
            first = ""
        return ("/bin/sh", "-c", command), first
    argv = tuple(command)
    if not argv or not argv[0] or any(not isinstance(arg, str) or "\0" in arg for arg in argv):
        raise PolicyRefused("configure a nonempty test argument vector without NUL characters")
    return argv, argv[0]


def _environment(scratch: Path, tools: tuple[Path, ...], developer: Path | None, uv_install: Path | None,
                 bundle: Path | None, venv: bool, modules: Path | None,
                 links: dict[str, Path] | None = None) -> dict[str, str]:
    dirs = {
        "HOME": "home", "TMPDIR": "tmp", "XDG_CONFIG_HOME": "xdg-config", "XDG_CACHE_HOME": "xdg-cache",
        "XDG_DATA_HOME": "xdg-data", "XDG_STATE_HOME": "xdg-state", "XDG_RUNTIME_DIR": "xdg-runtime",
        "UV_CACHE_DIR": "uv-cache", "PIP_CACHE_DIR": "pip-cache", "npm_config_cache": "npm-cache",
        "PYTHONPYCACHEPREFIX": "pycache",
    }
    for directory in dirs.values():
        (scratch / directory).mkdir(mode=0o700)
    home = scratch / dirs["HOME"]
    (home / ".gitconfig").write_text("[user]\n\tname = Sandbox\n\temail = sandbox@example.invalid\n", encoding="utf-8")
    path = []
    if venv:
        path.append(bundle / "bin")
    if modules is not None and (modules / ".bin").is_dir():
        path.append(modules / ".bin")
    if links:
        (scratch / "bin").mkdir(mode=0o700)
        for name, target in links.items():
            (scratch / "bin" / name).symlink_to(target)
        path.append(scratch / "bin")
    path.extend(tools)
    if developer is not None:
        path.append(developer / "usr" / "bin")
    path.extend(_BASE_PATH)
    env = {key: str(scratch / directory) for key, directory in dirs.items()}
    env.update(PATH=os.pathsep.join(map(str, dict.fromkeys(path))), LANG="en_US.UTF-8", TERM="dumb",
               USER=_IDENTITY, LOGNAME=_IDENTITY, UV_OFFLINE="1", UV_NO_CONFIG="1", UV_PYTHON_DOWNLOADS="never",
               UV_PROJECT_ENVIRONMENT=str(bundle if venv else scratch / "venv"),
               PIP_NO_INDEX="1", npm_config_offline="true",
               PYTEST_ADDOPTS="-o " + shlex.quote(f"cache_dir={scratch / 'pytest-cache'}"),
               GIT_OPTIONAL_LOCKS="0", GIT_CONFIG_NOSYSTEM="1")
    if venv:
        env.update(VIRTUAL_ENV=str(bundle), UV_NO_SYNC="1")
    if modules is not None:
        env["NODE_PATH"] = str(modules)
    if uv_install is not None:
        env["UV_PYTHON_INSTALL_DIR"] = str(uv_install)
    return env


@contextmanager
def _scratch_parent(parent: Path):
    # Publish a new directory and its lock together with respect to a clean sweep.
    fd = os.open(parent, _DIR_FLAGS)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def _clear_acl(path: str) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_init.argtypes, libc.acl_init.restype = [ctypes.c_int], ctypes.c_void_p
    libc.acl_set_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    libc.acl_free.argtypes = [ctypes.c_void_p]
    empty = libc.acl_init(0)
    if not empty:
        raise OSError(ctypes.get_errno(), "cannot allocate an access control list")
    try:
        if libc.acl_set_link_np(os.fsencode(path), _ACL_TYPE_EXTENDED, empty):
            raise OSError(ctypes.get_errno(), "cannot clear the access control list")
    finally:
        libc.acl_free(empty)


def _repair(parent: int, name: str) -> None:
    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if sys.platform == "darwin":
        if not stat.S_ISDIR(info.st_mode) and info.st_nlink != 1:
            raise PermissionError("cannot repair a multiply linked file")
        # Flags and access control lists can only be set by path. This one names the open directory by its number, so
        # it is short at any depth and no link leads elsewhere.
        folder = os.fstat(parent)
        path = f"/.vol/{folder.st_dev}/{folder.st_ino}" + ("" if name == "." else f"/{name}")
        os.chflags(path, 0, follow_symlinks=False)
        if not stat.S_ISLNK(info.st_mode):  # the system does not support it for a link
            _clear_acl(path)
        if stat.S_ISDIR(info.st_mode):
            os.chmod(path, 0o700, follow_symlinks=False)
        return
    if stat.S_ISDIR(info.st_mode):
        if os.chmod not in os.supports_follow_symlinks:
            raise PermissionError(f"cannot safely change permissions on {name}")
        os.chmod(name, 0o700, dir_fd=parent, follow_symlinks=False)


def _open_scratch(parent: int, name: str) -> int:
    try:
        return os.open(name, _DIR_FLAGS, dir_fd=parent)
    except PermissionError:
        _repair(parent, name)
        return os.open(name, _DIR_FLAGS, dir_fd=parent)


def _remove_entry(parent: int, name: str, *, directory: bool, inside: bool) -> None:
    remove = os.rmdir if directory else os.unlink
    try:
        remove(name, dir_fd=parent)
    except PermissionError:
        _repair(parent, name)
        try:
            remove(name, dir_fd=parent)
        except PermissionError:
            if not inside:
                raise
            _repair(parent, ".")  # A deny ACL can also apply to deletion of children.
            remove(name, dir_fd=parent)


def _remove_scratch(scratch: Path, *, seconds: float = _SCRATCH_SECONDS) -> str:
    """Walk by directory fd, keeping both path length and the number of open fds bounded. Bounded in time too: a test
    can leave any number of files that need a repair, and a run cannot be cancelled while it cleans."""
    deadline = time.monotonic() + seconds

    def check_deadline() -> None:
        if time.monotonic() >= deadline:
            raise OSError(f"not done after {seconds} seconds; ah clean goes on with it")

    def names_in(directory: int) -> list[str]:
        """Not all of them when there are many: the caller asks again once these are gone."""
        names = []
        with os.scandir(directory) as entries:
            while len(names) < _SCRATCH_NAMES:
                check_deadline()
                batch = [entry.name for entry in islice(entries, 256)]
                if not batch:
                    break
                names.extend(batch)
        return names

    try:
        fd = os.open(scratch.parent, _DIR_FLAGS)
        try:
            stack = [(None, [scratch.name], os.fstat(fd))]
            while stack:
                check_deadline()
                name, entries, _ = stack[-1]
                if entries:
                    child = entries.pop()
                    info = os.stat(child, dir_fd=fd, follow_symlinks=False)
                    if getattr(info, "st_flags", 0) & (stat.UF_IMMUTABLE | stat.UF_APPEND):
                        _repair(fd, child)
                    if stat.S_ISDIR(info.st_mode):
                        next_fd = _open_scratch(fd, child)
                        os.close(fd)
                        fd = next_fd
                        try:
                            os.fchmod(fd, 0o700)
                            names = names_in(fd)
                        except PermissionError:
                            _repair(fd, ".")
                            names = names_in(fd)
                        stack.append((child, names, os.fstat(fd)))
                    else:
                        _remove_entry(fd, child, directory=False, inside=True)
                elif name is not None and (more := names_in(fd)):
                    entries.extend(more)
                else:
                    stack.pop()
                    if name is not None:
                        parent = os.open("..", _DIR_FLAGS, dir_fd=fd)
                        os.close(fd)
                        fd = parent
                        if not os.path.samestat(os.fstat(fd), stack[-1][2]):
                            raise OSError("scratch directory moved during cleanup")
                        _remove_entry(fd, name, directory=True, inside=len(stack) > 1)
        finally:
            os.close(fd)
    except OSError as exc:
        return f"could not remove sandbox scratch {scratch}: {exc}"
    return ""


def _reserved_scopes(records_dir: Path) -> list[tuple[Path, int]]:
    records = quarantine._records(records_dir)
    if any(record.worktree is None for record in records):
        raise PolicyRefused("cannot read all execution records")
    blocking = [record for record in records if record.state in ("running", "quarantined")]
    if any(record.scope is None for record in blocking):
        raise PolicyRefused("unknown execution scope")
    return [entry for record in blocking for entry in record.scope or ()]


def clean_scratch(settings: Settings) -> list[str]:
    """Only sweep private scratch with a known, unreserved scope and no live preparation."""
    state = settings.state_dir
    parent = state / "sandbox"
    try:
        parent.lstat()
    except FileNotFoundError:
        return []
    _private_directory(state, parent)
    try:
        records_dir = _account_home() / _RECORDS
    except KeyError as exc:
        raise PolicyRefused("cannot locate the account's execution records") from exc
    failures = []
    for name in sorted(os.listdir(parent)):
        if not re.fullmatch(r"run-[0-9a-f]{32}", name):
            continue
        scratch = parent / name
        lock = None
        try:
            # The parent is locked only for the look, so that a new run does not wait for a long removal.
            with _scratch_parent(parent) as fd:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
                    continue
                if any(info.st_ino == inode or sandbox.overlaps(scratch, root)
                       for root, inode in _reserved_scopes(records_dir)):
                    continue
                lock = _open_scratch(fd, name)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # The lock was held until its run ended. If that run was quarantined, its record says so by now.
            if any(info.st_ino == inode or sandbox.overlaps(scratch, root)
                   for root, inode in _reserved_scopes(records_dir)):
                continue
            if reason := _remove_scratch(scratch, seconds=_CLEAN_SCRATCH_SECONDS):
                failures.append(reason)
        except (BlockingIOError, FileNotFoundError):
            continue  # A run uses it, or has removed it.
        except OSError as exc:
            failures.append(f"could not remove sandbox scratch {scratch}: {exc}")
        finally:
            if lock is not None:
                os.close(lock)
    return failures


def _registered(checkout: Path, state: Path, tree: Path,
                private: tuple[Path, ...]) -> tuple[gitops.WorktreePin, tuple[Path, ...]]:
    """Which worktree this is: its verified git pin and its peers. No worker may write to ``private``."""
    pin = gitops.verified_worktree_pin(tree, root=checkout)
    # Compare the directories, not their names: on a case-sensitive volume Tree and tree are two.
    if pin is None or not tree.is_dir() or not os.path.samefile(tree, pin.worktree):
        raise PolicyRefused(f"{tree} must be the root of a registered harness worktree for {checkout}")
    peers = gitops.sibling_worktrees(pin)
    if (sandbox.within(checkout, tree) or sandbox.within(state, tree)
            or any(sandbox.overlaps(tree, path) for path in (pin.common, *peers))
            or any(sandbox.overlaps(path, pin.common) for path in peers)
            or sandbox.overlaps(state, pin.common)
            or any(sandbox.overlaps(path, root) for path in private for root in (tree, *peers))):
        raise PolicyRefused(f"{tree} or its state overlaps shared git data or another checkout; use a fresh tree")
    return pin, peers


def _check_contents(options: dict, tree: Path, bundle: Path | None, *, verifying: str | None = None,
                    log: Callable[[str], None] | None = None) -> None:
    """What a worker may have left in the worktree."""
    process = partial(gitops.bounded_process, verifying=verifying)
    if populated := gitops.populated_gitlinks(tree, process=process):
        raise PolicyRefused(f"remove the populated gitlinks before testing: {', '.join(populated[:10])}")
    _check_relative_denies(options, tree)
    _scan_dependencies(tree, bundle, process=process, log=log)


def check_options(settings: Settings, command: Command, *,
                  timeout: float | None = None) -> tuple[dict, tuple[str, ...], str, float]:
    """What can be refused without a worktree, and so before any model call."""
    options = settings.section("tests") | project_tests(settings)
    if options.get("network", "deny") != "deny":
        raise PolicyRefused("tests.network is not supported yet; set it to 'deny' or remove it")
    if "dependency_dir" in options:
        _configured("dependency_dir", options["dependency_dir"])
    for entry in options.get("toolchain_roots", []):
        _configured("path", entry)
    argv, first = _argv(command)
    timeout = tests_timeout(settings) if timeout is None else timeout
    if not 0 < timeout < float("inf"):
        raise PolicyRefused("set a positive tests.timeout for isolated tests")
    return options, argv, first, timeout


def prepare(settings: Settings, worktree: Path, command: Command, *, execution_id: str | None = None,
            timeout: float | None = None, program_of: Command | None = None,
            log: Callable[[str], None] | None = None) -> Prepared:
    """Verify the inputs and allocate private scratch for one run. The first word of ``program_of`` (``command`` by
    default) names a program on PATH that the run may read, besides the usual tools."""
    scratch = None
    lock = None
    try:
        options, argv, first, timeout = check_options(settings, command, timeout=timeout)
        if program_of is not None:
            first = _argv(program_of)[1]
        if settings.root is None:
            raise PolicyRefused("load settings for the main checkout before running tests")
        checkout = sandbox.real_path(settings.root)
        tree = sandbox.real_path(worktree)
        state = checkout / settings.state_dir.relative_to(settings.root)
        state = sandbox.real_path(state, missing=True, no_symlinks=True)
        home = _home()
        parent, records = state / "sandbox", home / _RECORDS
        pin, peers = _registered(checkout, state, tree, (parent, records))
        # One for all projects of the user: a run must see the reservation and the quarantine of any other.
        records = _private_directory(home, records)
        gitops.check_quarantine(tree)
        credentials = _credential_roots(home, checkout, settings.data)
        denies = _denies(options, checkout, tree, credentials, (records.parent, parent))
        scope = _Scope(home, checkout, (state, records.parent, pin.common, tree, *peers, *credentials))
        bundle, venv, base, modules = _dependency(options, scope)
        managed = tree != state / "wt" and _inside(tree, state / "wt")
        cleanup_log = log if managed else None
        if cleanup_log is None:
            _check_contents(options, tree, bundle)
        else:
            with gitops.quarantine_operation(checkout, tree):
                _check_contents(options, tree, bundle, log=cleanup_log)
        reads, tool_path, developer, uv_install, links = _toolchain(options, scope, first, bundle)
        if base is not None and _inside(base, _HOMEBREW):
            reads = (*reads, *_brew_roots(scope))  # its libraries live elsewhere in the prefix
        reads = (*_git_reads(pin), *reads, *(path for path in (bundle, base) if path is not None))

        with _scratch_parent(sandbox_directory(checkout)) as fd:
            new = parent / f"run-{uuid.uuid4().hex}"
            new.mkdir(mode=0o700)
            scratch = new
            lock = os.open(scratch.name, _DIR_FLAGS, dir_fd=fd)
            # This lease is on a new directory. A sweeper can only try it without waiting.
            fcntl.flock(lock, fcntl.LOCK_EX)
        env = _environment(scratch, tool_path, developer, uv_install, bundle, venv, modules, links)
        denies = (*denies, *(pin.git_dir / name for name in ("hooks", "logs", "modules")))
        policy = sandbox.ExecPolicy(
            read_roots=tuple(dict.fromkeys(reads)), write_roots=(tree, scratch), deny_roots=denies,
            hidden_roots=(home if _inside(checkout, home) else checkout,),
            env=env, timeout=timeout, output_cap=4 * 1024 * 1024,
            rlimits=sandbox.RLimits(open_files=4096, file_size=1024**3, free_space=5 * 1024**3),
        )
        request = sandbox.ExecRequest(argv, tree, policy, uuid.uuid4().hex if execution_id is None else execution_id,
                                      records, worktree=tree, project_directory=parent)

        def verify() -> None:
            try:
                now, others = _registered(checkout, state, tree, (parent, records))
                if now != pin:
                    raise PolicyRefused(f"{tree} was registered again while its tests were being prepared; try again")
                # A worktree created since then is fine, but not inside something this run may read.
                if any(sandbox.overlaps(path, root) for path in others for root in policy.read_roots):
                    raise PolicyRefused("a new worktree overlaps what this run may read; try again")
                _check_contents(options, tree, bundle, verifying=request.execution_id)
            except gitops.GitError as exc:
                raise PolicyRefused(f"cannot verify the worktree: {exc}") from exc

        validated = sandbox.validate_request(request)
        # A caller using prepare directly can also drop the preparation without running it.
        unlock = weakref.finalize(verify, os.close, lock)
        lock = None
        return Prepared(validated, scratch, verify, unlock)
    except gitops.SandboxQuarantineError:
        if scratch is not None:
            _remove_scratch(scratch)
        raise
    except (OSError, ValueError, TypeError, OverflowError, RecursionError, gitops.GitError) as exc:
        cleanup = _remove_scratch(scratch) if scratch is not None else ""
        reason = str(exc) if isinstance(exc, PolicyRefused) else f"cannot prepare isolated tests: {exc}"
        raise PolicyRefused(f"{reason}; {cleanup}" if cleanup else reason) from exc
    except BaseException:
        if scratch is not None:
            _remove_scratch(scratch)
        raise
    finally:
        if lock is not None:
            os.close(lock)


def preflight(settings: Settings, worktree: Path, command: Command, *, log: Callable[[str], None]) -> None:
    """Check a tree that will go to the executor without a fresh baseline."""
    prepared = prepare(settings, worktree, command, log=log)
    try:
        if reason := _remove_scratch(prepared.scratch):
            raise PolicyRefused(reason)
    finally:
        prepared.unlock()
    gitops.check_quarantine(worktree)


def run(settings: Settings, worktree: Path, command: Command, *, timeout: float | None = None,
        program_of: Command | None = None, execution_id: str | None = None,
        cancel: sandbox.Cancellation | None = None, log: Callable[[str], None] | None = None) -> sandbox.ExecResult:
    """Run a test command once, leaving quarantined scratch in place."""
    execution_id = uuid.uuid4().hex if execution_id is None else execution_id
    try:
        prepared = prepare(settings, worktree, command, execution_id=execution_id, timeout=timeout,
                           program_of=program_of, log=log)
    except gitops.SandboxQuarantineError as exc:
        return sandbox.ExecResult("blocked", reason=str(exc), quarantined=True, execution_id=execution_id)
    except PolicyRefused as exc:
        return sandbox.ExecResult("blocked", reason=str(exc), execution_id=execution_id)
    request = prepared.request
    result = None
    try:
        result = sandbox.run(request, cancel=cancel, verify=prepared.verify)
    finally:
        try:
            if result is None:
                # The backend can leave a blocking record even if it raises before returning a result.
                records = quarantine.check(request.record_directory, request.worktree or request.cwd,
                                           write_roots=request.policy.write_roots)
                keep_scratch = any(record.path.stem == request.execution_id for record in records)
            else:
                keep_scratch = result.quarantined and result.admitted
            reason = ""
            if not keep_scratch:
                reason = _remove_scratch(prepared.scratch)
        finally:
            prepared.unlock()
    if reason:
        result = replace(result, reason=f"{result.reason}; {reason}" if result.reason else reason)
    return replace(result, execution_id=request.execution_id)
