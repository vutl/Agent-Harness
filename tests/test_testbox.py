"""Test policy fixtures and end-to-end Seatbelt probes."""

import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import config, gitops, testbox, web
from agent_harness.core import hostexec, sandbox
from conftest import git, make_run, use_account_home

_ENV = set("""
PATH HOME TMPDIR LANG TERM USER LOGNAME
XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME XDG_STATE_HOME XDG_RUNTIME_DIR
UV_CACHE_DIR UV_OFFLINE UV_NO_CONFIG UV_PYTHON_DOWNLOADS UV_PROJECT_ENVIRONMENT
PIP_CACHE_DIR PIP_NO_INDEX npm_config_cache npm_config_offline PYTHONPYCACHEPREFIX PYTEST_ADDOPTS
GIT_OPTIONAL_LOCKS GIT_CONFIG_NOSYSTEM
""".split())
_CREDENTIAL_FILES = (
    ".ssh/key", ".aws/credentials", ".gnupg/keys", ".config/gh/hosts.yml", ".codex/auth.json", ".codex.json",
    ".claude/credentials.json", ".claude.json", ".netrc", ".npmrc", ".pypirc", ".docker/config.json",
    ".kube/config", "Library/Application Support/node/private.txt",
)


@dataclass
class Box:
    settings: config.Settings
    tree: Path
    other: Path
    home: Path

    def configure(self, **options):
        projects = self.settings.data.setdefault("projects", {})
        projects.setdefault(str(self.settings.root.resolve()), {})["tests"] = options

    def run(self, *argv):
        return testbox.run(self.settings, self.tree, argv)


@pytest.fixture(autouse=True)
def fixture_home(tmp_path, monkeypatch, request):
    home = tmp_path.resolve() / "fixture home"
    home.mkdir()
    use_account_home(monkeypatch, home)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("FAKE_API_SECRET", "fixture-only")
    monkeypatch.setenv("SSH_AUTH_SOCK", str(home / "ssh.sock"))
    if request.node.get_closest_marker("seatbelt") is None:
        monkeypatch.setattr(testbox, "_search_path", tuple)
        monkeypatch.setattr(testbox, "_DEVELOPER_LINK", home / "xcode_select_link")
        monkeypatch.setattr(testbox, "_DEVELOPER_DEFAULTS", ())
        monkeypatch.delenv("UV_PYTHON_INSTALL_DIR", raising=False)
    return home


@pytest.fixture
def box(settings, fixture_home):
    tree, _ = make_run(settings, "first")
    other, _ = make_run(settings, "second")
    return Box(settings, tree.resolve(), other.resolve(), fixture_home)


def put(path, contents="fixture\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    return path


def executable(path):
    put(path, "#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("section", ("[tests]", '[projects."example".tests]'))
def test_new_config_keys_are_user_only(settings, isolated_home, section):
    isolated_home.mkdir()
    user = isolated_home / "config.toml"
    project = put(settings.root / ".agent-harness" / "config.toml", section + """
dependency_dir = true
toolchain_roots = "repo"
deny_roots = [42]
""")
    user.write_text(section + """
dependency_dir = "/bundle"
toolchain_roots = ["/tool"]
deny_roots = ["private"]
""")
    loaded = config.load(settings.root)
    options = loaded.section("tests") if section == "[tests]" else loaded.data["projects"]["example"]["tests"]
    expected = {"dependency_dir": "/bundle", "toolchain_roots": ["/tool"], "deny_roots": ["private"]}
    assert {key: options[key] for key in expected} == expected
    for key in expected:
        assert any(f"tests.{key}" in warning and "user layer" in warning for warning in loaded.warnings)
    user.unlink()
    loaded = config.load(settings.root)
    options = loaded.section("tests") if section == "[tests]" else loaded.data["projects"]["example"]["tests"]
    assert not expected.keys() & options.keys()
    project.unlink()


@pytest.mark.parametrize("section", ("[tests]", '[projects."example".tests]'))
@pytest.mark.parametrize(("key", "value"), (
    ("dependency_dir", "[]"), ("toolchain_roots", '"tool"'), ("toolchain_roots", "[true]"),
    ("deny_roots", "1"), ("deny_roots", '["ok", 3]'),
))
def test_wrong_user_type_is_a_config_error(settings, isolated_home, section, key, value):
    put(isolated_home / "config.toml", f"{section}\n{key} = {value}\n")
    with pytest.raises(config.ConfigError, match=rf"tests\.{key}.*user layer"):
        config.load(settings.root)


@pytest.mark.parametrize("case", (
    "main", "unregistered", "subdirectory", "other project", "changed pointer", "gitlink",
))
def test_only_intact_registered_worktree_roots(box, tmp_path, case):
    tree = box.tree
    settings = box.settings
    if case == "main":
        tree = settings.root
    elif case == "unregistered":
        tree = settings.state_dir / "wt" / "unregistered"
        tree.mkdir()
    elif case == "subdirectory":
        tree = box.tree / "nested"
        tree.mkdir()
    elif case == "other project":
        foreign = tmp_path / "foreign"
        foreign.mkdir()
        settings = config.Settings({}, foreign)
    elif case == "changed pointer":
        put(tree / ".git", "gitdir: unexpected\n")
    else:
        tip = gitops.git("rev-parse", "HEAD", cwd=tree)
        gitops.git("update-index", "--add", "--cacheinfo", f"160000,{tip},submodule", cwd=tree)
        put(tree / "submodule" / ".git", "fixture\n")
    with pytest.raises(testbox.PolicyRefused, match="registered|not a worktree|\\.git|gitlinks"):
        testbox.prepare(settings, tree, ("true",))
    assert not (settings.state_dir / "sandbox").exists()


def test_the_verified_directory_is_the_one_that_gets_the_grant(box, monkeypatch):
    # A case-sensitive volume can hold two directories whose names compare as equal.
    verified = gitops.verified_worktree_pin
    monkeypatch.setattr(gitops, "verified_worktree_pin",
                        lambda tree, **options: replace(verified(tree, **options), worktree=box.other))
    with pytest.raises(testbox.PolicyRefused, match="registered harness worktree"):
        testbox._registered(box.settings.root.resolve(), box.settings.state_dir.resolve(), box.tree, ())


@pytest.mark.parametrize("entry", ("", "bin", "worktree", "peer", "checkout"))
def test_host_git_never_comes_from_path(box, tmp_path, monkeypatch, entry):
    ran = tmp_path / "ran"
    roots = {"worktree": box.tree, "peer": box.other, "checkout": box.settings.root}
    for path in (box.tree / "git", *(root / "bin" / "git" for root in roots.values())):
        executable(path).write_text(f"#!/bin/sh\n: > '{ran}'\n")
    entry = str(roots[entry] / "bin") if entry in roots else entry
    monkeypatch.setenv("PATH", os.pathsep.join((entry, os.environ["PATH"])))
    monkeypatch.setenv("GIT_EXEC_PATH", str(box.tree / "bin"))
    monkeypatch.setattr(gitops, "git_process", lambda *args, **options: pytest.fail("git was looked up on PATH"))
    prepared = testbox.prepare(box.settings, box.tree, ("true",))
    prepared.verify()
    assert not testbox._remove_scratch(prepared.scratch) and not ran.exists()
    subprocess.run(["git"], cwd=box.tree, check=True)
    assert ran.exists()  # what a lookup on this PATH would have started


def test_home_must_be_the_home_of_the_account(box, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(testbox.PolicyRefused, match="home directory of this account"):
        testbox.prepare(box.settings, box.tree, ("true",))


def test_harness_directories_must_be_private(box):
    prepared = testbox.prepare(box.settings, box.tree, ("true",))
    records = prepared.request.record_directory
    assert records == box.home / testbox._RECORDS
    assert not testbox._remove_scratch(prepared.scratch)
    state = box.settings.state_dir
    leaves, above = (records, state / "sandbox"), (records.parent, records.parents[2], state)
    for path, mode in (*((path, 0o750) for path in leaves), *((path, 0o770) for path in above)):
        before = path.stat().st_mode & 0o777
        path.chmod(mode)
        with pytest.raises(testbox.PolicyRefused, match="nobody else can"):
            testbox.prepare(box.settings, box.tree, ("true",))
        path.chmod(before)
    assert not testbox._remove_scratch(testbox.prepare(box.settings, box.tree, ("true",)).scratch)


@pytest.mark.parametrize("name", ("records", "scratch"))
def test_harness_directories_are_not_symlinks_and_not_in_a_worktree(box, tmp_path, monkeypatch, name):
    own = box.home / testbox._RECORDS if name == "records" else box.settings.state_dir.resolve() / "sandbox"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    own.parent.mkdir(parents=True, exist_ok=True)
    own.symlink_to(elsewhere)
    with pytest.raises(testbox.PolicyRefused, match="symlink"):
        testbox.prepare(box.settings, box.tree, ("true",))
    assert not any(elsewhere.iterdir())
    own.unlink()
    monkeypatch.setattr(gitops, "sibling_worktrees", lambda _: (own,))  # as registered there by a person
    with pytest.raises(testbox.PolicyRefused, match="its state overlaps"):
        testbox.prepare(box.settings, box.tree, ("true",))
    assert not own.exists()


def test_harness_directory_is_the_one_that_was_checked(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    monkeypatch.setattr(sandbox, "real_path", lambda path, **options: base / "elsewhere")  # a link put there meanwhile
    with pytest.raises(testbox.PolicyRefused, match="symlink"):
        testbox._private_directory(base, base / "own")
    assert not (base / "own").exists() and not (base / "elsewhere").exists()


@pytest.mark.outside_sandbox("a temporary directory that is in no checkout")
def test_worktree_created_during_preparation_must_not_be_readable(box, tmp_path, monkeypatch):
    tool = put(tmp_path.resolve() / "tools" / "sdk" / "file").parent
    box.configure(toolchain_roots=[str(tool)])
    prepared = testbox.prepare(box.settings, box.tree, ("true",))
    siblings = gitops.sibling_worktrees
    new = tmp_path.resolve() / "new"
    monkeypatch.setattr(gitops, "sibling_worktrees", lambda pin: (*siblings(pin), new))
    prepared.verify()
    new = tool / "new"
    with pytest.raises(testbox.PolicyRefused, match="new worktree overlaps"):
        prepared.verify()
    assert not testbox._remove_scratch(prepared.scratch)


@pytest.mark.outside_sandbox("a temporary directory that is in no checkout")
def test_configured_paths_expand_the_home_directory(box):
    # Read as a relative path, "~/private" would protect a directory of that name in the checkout, and nothing else.
    put(box.home / "tools" / "sdk" / "file")
    (box.home / "bundle" / "node_modules").mkdir(parents=True)
    box.configure(deny_roots=["~/private", "extra"], toolchain_roots=["~/tools/sdk"], dependency_dir="~/bundle")
    prepared = testbox.prepare(box.settings, box.tree, ("true",))
    policy = prepared.request.policy
    assert {box.home / "private", box.settings.root.resolve() / "extra"} <= set(policy.deny_roots)
    assert {box.home / "tools" / "sdk", box.home / "bundle"} <= set(policy.read_roots)
    assert not testbox._remove_scratch(prepared.scratch)


def test_worktree_registered_inside_the_shared_git_data_is_refused(box, monkeypatch):
    pin = gitops.pin_for(box.tree)
    monkeypatch.setattr(gitops, "sibling_worktrees", lambda _: (pin.common / "objects" / "peer",))
    with pytest.raises(testbox.PolicyRefused, match="overlaps shared git data"):
        testbox.prepare(box.settings, box.tree, ("true",))


@pytest.mark.parametrize(("name", "reason"), (("node_modules/late", "mutable dependencies"), ("private", "deny root")))
def test_worktree_is_checked_again_after_admission(box, monkeypatch, name, reason):
    def admitted(request, *, cancel=None, verify):
        verify()  # unchanged
        put(box.tree / name)
        with pytest.raises(testbox.PolicyRefused, match=reason):
            verify()
        return sandbox.ExecResult("completed", exit_code=0)

    monkeypatch.setattr(sandbox, "run", admitted)
    box.configure(deny_roots=["private"])
    assert box.run("true").status == "completed"


def test_carriage_return_in_a_git_path_is_kept(box):
    tip = gitops.git("rev-parse", "HEAD", cwd=box.tree)
    git(box.tree, "update-index", "--add", "--cacheinfo", f"160000,{tip},sub\rmodule")
    planted = put(box.tree / "sub\rmodule" / ".git")
    with pytest.raises(testbox.PolicyRefused, match="gitlinks"):
        testbox.prepare(box.settings, box.tree, ("true",))
    planted.unlink()
    tracked = put(box.tree / "node_modules" / "a\rb")
    git(box.tree, "add", "-f", "node_modules")
    assert not testbox._remove_scratch(testbox.prepare(box.settings, box.tree, ("true",)).scratch)
    tracked.rename(tracked.with_name("a\nb"))
    with pytest.raises(testbox.PolicyRefused, match="mutable dependencies"):
        testbox.prepare(box.settings, box.tree, ("true",))


def test_host_git_is_bounded_in_output_and_time(box, tmp_path, monkeypatch):
    git_dir = gitops.bounded_process("rev-parse", "--git-dir", cwd=box.tree)
    assert git_dir.returncode == 0 and Path(git_dir.stdout.strip()) == gitops.pin_for(box.tree).git_dir
    assert gitops.bounded_process("rev-parse", "--verify", "-q", "missing", cwd=box.tree).returncode != 0
    with monkeypatch.context() as patch:
        patch.setattr(gitops, "_BOUNDED_BYTES", 1)
        with pytest.raises(gitops.GitError, match="exceeded its limit"):
            gitops.bounded_process("ls-files", "-s", "-z", cwd=box.tree)
    # The program exits at once and leaves a child that holds the pipe.
    slow = executable(tmp_path / "slow-git")
    slow.write_text(f"#!/bin/sh\n/bin/sleep 60 &\necho $! > '{tmp_path / 'pid'}'\n")
    monkeypatch.setattr(gitops, "_HOST_GIT", str(slow))
    monkeypatch.setattr(gitops, "_BOUNDED_SECONDS", 1)
    start = time.monotonic()
    with pytest.raises(gitops.GitError, match="exceeded its limit"):
        gitops.bounded_process("ls-files", cwd=box.tree)
    assert time.monotonic() - start < 20
    # Time that ran out counts even when output, or its end, is there to read.
    for script, clock in (("echo x", (0, 2)), ("exit 0", (0, 0, 2))):
        ready = executable(tmp_path / "ready-git")
        ready.write_text(f"#!/bin/sh\n{script}\n")
        times = iter(clock)
        with monkeypatch.context() as patch:
            patch.setattr(gitops, "_HOST_GIT", str(ready))
            patch.setattr(gitops, "time", SimpleNamespace(monotonic=lambda times=times: next(times, 2)))
            with pytest.raises(gitops.GitError, match="exceeded its limit"):
                gitops.bounded_process("ls-files", cwd=box.tree)
    pid = int((tmp_path / "pid").read_text())
    for _ in range(100):  # init reaps it
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the child that held the pipe survived")


def test_host_git_gets_no_environment_of_the_harness(box, tmp_path, monkeypatch):
    printer = executable(tmp_path / "printer")
    printer.write_text("#!/bin/sh\nexec /usr/bin/env\n")
    monkeypatch.setattr(gitops, "_HOST_GIT", str(printer))
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "GIT_EXEC_PATH", "GIT_TRACE", "DEVELOPER_DIR"):
        monkeypatch.setenv(name, "")
    lines = gitops.bounded_process("ls-files", cwd=box.tree).stdout.splitlines()
    names = {line.partition("=")[0] for line in lines} - {"PWD", "OLDPWD", "SHLVL", "_", "__CF_USER_TEXT_ENCODING"}
    assert names == {*gitops._BOUNDED_ENV, *gitops._BOUNDED_SETTINGS}


@pytest.mark.parametrize("ignored", ("", "GIT_NO_LAZY_FETCH"))  # as in a git that does not know it
def test_host_git_fetches_nothing(tmp_path, monkeypatch, ignored):
    source, clone, ran = tmp_path / "source", tmp_path / "clone", tmp_path / "ran"
    put(source / "directory" / "file")
    git(source, "init", "-q")
    git(source, "add", ".")
    git(source, "-c", "user.name=x", "-c", "user.email=x@example.invalid", "commit", "-qm", "fixture")
    git(source, "config", "uploadpack.allowFilter", "true")
    git(source, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(tmp_path, "clone", "-q", "--no-checkout", "--filter=tree:0", source.as_uri(), str(clone))
    server = executable(tmp_path / "server")
    server.write_text(f"#!/bin/sh\n: > '{ran}'\nexec git-upload-pack \"$@\"\n")
    git(clone, "config", "remote.origin.uploadpack", str(server))
    monkeypatch.setattr(gitops, "_BOUNDED_SETTINGS",
                        {name: value for name, value in gitops._BOUNDED_SETTINGS.items() if name != ignored})
    listing = "ls-tree", "-r", "-z", "HEAD"
    result = gitops.bounded_process(*listing, cwd=clone)
    assert result.returncode != 0 and result.stderr and not ran.exists()
    git(clone, *listing)
    assert ran.exists()  # what git does by default


def test_host_git_reads_the_repository_configuration_and_says_why_it_fails(box, tmp_path, monkeypatch):
    git(box.settings.root, "config", "include.path", "~/missing.gitconfig")  # needs a home directory
    assert not testbox._remove_scratch(testbox.prepare(box.settings, box.tree, ("true",)).scratch)
    broken = executable(tmp_path / "broken-git")
    broken.write_text("#!/bin/sh\necho 'accept the licence first' >&2\nexit 69\n")
    monkeypatch.setattr(gitops, "_HOST_GIT", str(broken))
    with pytest.raises(testbox.PolicyRefused, match="accept the licence first"):
        testbox.prepare(box.settings, box.tree, ("true",))


def test_pointer_replaced_by_a_fifo_after_its_check_does_not_block(box, monkeypatch):
    pin = gitops.pin_for(box.tree)
    pointer = box.tree / ".git"
    before, lstat = pointer.lstat(), os.lstat
    pointer.unlink()
    os.mkfifo(pointer)
    monkeypatch.setattr(os, "lstat", lambda path, **kw: before if Path(path) == pointer else lstat(path, **kw))
    with pytest.raises(gitops.GitTamperError, match="regular file"):
        gitops._check_pin(pin)


def test_permission_compares_directories_and_not_names(tmp_path, monkeypatch):
    root, other = tmp_path / "bundle", tmp_path / "other"
    for path in (root, other):
        put(path / "file")
    monkeypatch.setattr(sandbox, "within", lambda path, root: True)  # as for Bundle and bundle
    assert testbox._inside(root / "file", root) and testbox._inside(root, root)
    assert not testbox._inside(other / "file", root) and not testbox._inside(tmp_path, root)


@pytest.mark.parametrize("network", ("allow", True, False, 0))
def test_network_refusals_never_invoke_the_backend(box, network, monkeypatch):
    box.configure(network=network)
    monkeypatch.setattr(sandbox, "run", lambda *args, **kwargs: pytest.fail("backend reached on policy refusal"))
    result = box.run("true")
    assert result.status == "blocked" and "not supported yet" in result.reason


@pytest.mark.parametrize("case", (
    "missing", "relative", "file", "symlink", "root", "home", "home parent", "state", "tree", "other worktree",
    "main", "main parent", "empty", "node outside", "bad venv", "protected Python", "broad", "Homebrew",
))
def test_dependency_dir_refusals(box, monkeypatch, case):
    root = box.settings.root
    outside = box.home.parent
    bundle = outside / "bundle"
    bundle.mkdir()
    if case == "symlink":
        (bundle / "actual" / "node_modules").mkdir(parents=True)
        (bundle / "link").symlink_to(bundle / "actual")
    elif case == "node outside":
        (bundle / "node_modules").symlink_to(box.home)
    elif case == "bad venv":
        put(bundle / "pyvenv.cfg", "include-system-site-packages = false\n")
    elif case == "protected Python":
        base = box.home / ".ssh" / "python"
        (base / "lib" / "python3.13").mkdir(parents=True)
        (base / "bin").mkdir()
        (bundle / "bin").mkdir()
        put(bundle / "pyvenv.cfg", f"home = {base / 'bin'}\n")
    elif case == "broad":
        monkeypatch.setattr(testbox, "_BROAD_ROOTS", (bundle,))
    elif case == "Homebrew":
        monkeypatch.setattr(testbox, "_HOMEBREW", bundle)
    paths = {
        "missing": outside / "missing", "relative": Path("relative"), "file": root / "app.py",
        "symlink": bundle / "link", "root": Path("/"), "home": box.home, "home parent": outside,
        "state": box.settings.state_dir, "tree": box.tree, "other worktree": box.other,
        "main": root, "main parent": root.parent, "empty": bundle, "node outside": bundle,
        "bad venv": bundle, "protected Python": bundle, "broad": bundle, "Homebrew": bundle,
    }
    contains = "must be a directory that does not contain"
    reason = {
        "missing": "No such file", "relative": "must be absolute", "file": contains, "symlink": "is a symlink",
        "root": contains, "home": contains, "home parent": contains, "main": contains, "main parent": contains,
        "state": "overlaps a protected path", "tree": "overlaps a protected path",
        "other worktree": "overlaps a protected path", "empty": "needs a pyvenv",
        "node outside": "must be a directory inside dependency_dir",
        "bad venv": "needs a base interpreter", "protected Python": "overlaps protected path",
        "broad": "too broad", "Homebrew": "outside the supported Homebrew",
    }
    # Every refused place would otherwise be a valid bundle, so only its location can be the reason.
    if case not in ("missing", "relative", "file", "root", "empty", "node outside", "bad venv", "protected Python"):
        (paths[case] / "node_modules").mkdir(exist_ok=True)
    box.configure(dependency_dir=str(paths[case]))
    with pytest.raises(testbox.PolicyRefused, match=reason[case]):
        testbox.prepare(box.settings, box.tree, ("true",))


@pytest.mark.parametrize(("relative", "file"), (
    ("nested/node_modules", "untracked"), ("data/node_modules", "ignored"),
    ("nested/env", "pyvenv.cfg"),
))
def test_untracked_dependency_entries_refuse_each_run(box, relative, file):
    path = put(box.tree / relative / file)
    result = box.run("true")
    assert result.status == "blocked" and str(path) in result.reason and "remove" in result.reason


@pytest.mark.parametrize("name", ("node_modules", ".venv", "venv"))
def test_dependency_links_and_tracked_sources(box, name):
    bundle = box.settings.root / "read only bundle"
    modules = bundle / "node_modules"
    put(modules / "package" / "index.js")
    path = put(box.tree / "nested" / "node_modules" / "source")
    gitops.git("add", path.relative_to(box.tree).as_posix(), cwd=box.tree)
    link = box.tree / name
    for target in (box.home, bundle / "missing", modules):
        link.symlink_to(target)
        box.configure(dependency_dir=str(bundle))
        if target == modules:
            prepared = testbox.prepare(box.settings, box.tree, ("true",))
            assert bundle.resolve() in prepared.request.policy.read_roots
            assert bundle.resolve() not in prepared.request.policy.write_roots
            assert not testbox._remove_scratch(prepared.scratch)
        else:
            with pytest.raises(testbox.PolicyRefused, match=f"{name}.*link into dependency_dir"):
                testbox.prepare(box.settings, box.tree, ("true",))
        link.unlink()


def test_links_in_a_tracked_dependency_directory_stay_in_it(box):
    modules = box.tree / "node_modules"
    put(modules / "package" / "cli.js")
    (modules / ".bin").mkdir()
    (modules / ".bin" / "cli").symlink_to("../package/cli.js")
    git(box.tree, "add", "-f", "node_modules")
    assert not testbox._remove_scratch(testbox.prepare(box.settings, box.tree, ("true",)).scratch)
    put(box.tree / "elsewhere" / "index.js")
    (modules / "linked").symlink_to("../elsewhere")
    git(box.tree, "add", "-f", "node_modules")
    with pytest.raises(testbox.PolicyRefused, match="linked must link into dependency_dir"):
        testbox.prepare(box.settings, box.tree, ("true",))


@pytest.mark.parametrize(("limit", "value"), (("_WALK_ENTRIES", 1), ("_WALK_SECONDS", 0)))
def test_dependency_scan_is_bounded_and_names_path(box, monkeypatch, limit, value):
    monkeypatch.setattr(testbox, limit, value)
    with pytest.raises(testbox.PolicyRefused, match="scan limit.*worktree"):
        testbox.prepare(box.settings, box.tree, ("true",))


def test_link_to_a_fifo_is_refused_and_not_waited_for(box):
    os.mkfifo(box.tree / "fifo")
    (box.tree / "node_modules").symlink_to(box.tree / "fifo")
    before = signal.signal(signal.SIGALRM, lambda *_: pytest.fail("the scan waits for a writer"))
    signal.alarm(30)
    try:
        with pytest.raises(testbox.PolicyRefused, match="node_modules must link into dependency_dir"):
            testbox.prepare(box.settings, box.tree, ("true",))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def test_link_through_a_long_chain_is_refused(box):
    (box.tree / "0").mkdir()
    for number in range(1, 3001):
        (box.tree / str(number)).symlink_to(str(number - 1))
    (box.tree / "node_modules").symlink_to("3000")
    with pytest.raises(testbox.PolicyRefused, match="node_modules must link into dependency_dir"):
        testbox.prepare(box.settings, box.tree, ("true",))


def test_symlink_directory_is_not_walked(box):
    outside = box.home / "elsewhere"
    put(outside / "node_modules" / "untracked")
    (box.tree / "alias").symlink_to(outside)
    prepared = testbox.prepare(box.settings, box.tree, ("true",))
    assert not testbox._remove_scratch(prepared.scratch)


@pytest.mark.parametrize("case", (
    "relative copy", "absolute inside", "scratch", "records", "escaping relative", "unknown user", "empty",
))
def test_invalid_deny_roots(box, case):
    if case == "relative copy":
        requested = "extra"
        put(box.tree / requested)
    elif case == "absolute inside":
        requested = str(box.tree / "private")
    elif case == "scratch":
        requested = str(box.settings.state_dir / "sandbox")
    elif case == "records":
        requested = str(box.home / testbox._RECORDS)
    else:
        requested = {"escaping relative": "../extra", "unknown user": "~no-such-user/extra", "empty": ""}[case]
    box.configure(deny_roots=[requested])
    with pytest.raises(testbox.PolicyRefused, match="deny root"):
        testbox.prepare(box.settings, box.tree, ("true",))


@pytest.mark.parametrize("value", (
    "/", "/Users", "/usr", "/usr/local", "/opt", "/private", "/private/var", "/Applications",
    "fixture home", ".", ".claude-extra", "configuration", "state", "checkout", "second", "missing",
))
def test_invalid_configured_toolchain_root(box, value):
    absolute = value.startswith("/")
    path = Path(value) if absolute else {
        "fixture home": box.home, ".": box.home.parent, "configuration": config.user_dir(),
        "state": box.settings.state_dir, "checkout": box.settings.root, "second": box.other,
    }.get(value, box.home / value)
    if value == ".claude-extra":
        put(path)
    box.configure(toolchain_roots=[str(path)])
    with pytest.raises(testbox.PolicyRefused, match="toolchain_roots"):
        testbox.prepare(box.settings, box.tree, ("true",))


def test_credential_locations_become_deny_roots(box, tmp_path, monkeypatch):
    moved = tmp_path.resolve() / "moved"
    moved.mkdir()
    for name in testbox._CREDENTIAL_ENV:
        monkeypatch.setenv(name, str(moved / f"sdk:{name}"))  # a path, not a list
    monkeypatch.setenv("KUBECONFIG", os.pathsep.join((str(moved / "one"), str(moved / "two"))))
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(moved / "config"))
    (tmp_path / "sdk" / "bin").mkdir(parents=True)
    (moved / "link").symlink_to(tmp_path / "sdk" / "bin")
    box.settings.data["accounts"] = [{"name": "work", "codex_home": str(moved / "sdk:local" / "account")},
                                     {"name": "linked", "codex_home": f"{moved}/link/../account"},
                                     {"name": "relative", "codex_home": "accounts/one"}]
    monkeypatch.chdir(moved)  # accounts are read from here, token files from the checkout
    monkeypatch.setenv("NETRC", "~/moved-netrc")  # one program expands it, another does not
    box.settings.data["gateways"] = {"local": {"token_file": "secrets/gateway.env"}}
    box.settings.data["providers"] = {"other": {"token_file": "~/provider.env"}, "none": {"token_file": ""}}
    extra = box.home / ".codex-second"
    extra.mkdir()
    prepared = testbox.prepare(box.settings, box.tree, ("true",))
    denied = set(prepared.request.policy.deny_roots)
    expected = {moved / f"sdk:{name}" for name in testbox._CREDENTIAL_ENV
                if name not in ("AWS_CONFIG_FILE", "NETRC")}
    expected |= {moved / "accounts" / "one", box.home / "moved-netrc",
                 (Path.cwd() / "~" / "moved-netrc").resolve(), box.home / "provider.env",
                 box.settings.root.resolve() / "secrets" / "gateway.env"}
    expected |= {tmp_path.resolve() / "sdk" / "account", moved / "one", moved / "two",
                 moved / "sdk:local" / "account", moved / "config" / "gh", extra,
                 config.user_dir().resolve(), *(box.home / name for name in testbox._CREDENTIALS)}
    assert expected <= denied, expected - denied
    assert Path(os.devnull) not in denied
    assert not testbox._remove_scratch(prepared.scratch)
    for option in ({"toolchain_roots": [str(moved)]}, {"dependency_dir": str(moved)}):
        (moved / "node_modules").mkdir(exist_ok=True)
        box.settings.data["projects"] = {}
        box.configure(**option)
        with pytest.raises(testbox.PolicyRefused, match="protected path"):
            testbox.prepare(box.settings, box.tree, ("true",))


@pytest.mark.outside_sandbox("a temporary directory that is in no checkout")
def test_toolchain_derivation_from_synthetic_layouts(box, tmp_path, monkeypatch):
    area = tmp_path.resolve() / "tools"
    brew = area / "brew"
    brew_paths = [brew / name for name in testbox._BREW_READS]
    for path in (*brew_paths, brew / "var", brew / "etc" / "elsewhere"):
        path.mkdir(parents=True, exist_ok=True)
    (brew / ".git").mkdir()
    cell = executable(brew / "Cellar" / "uv" / "1" / "bin" / "uv")
    (brew / "bin" / "uv").symlink_to(cell)
    python = area / "python"
    (python / "lib" / "python3.13").mkdir(parents=True)
    executable(python / "bin" / "python3")
    node = area / "node"
    node_binary = executable(node / "bin" / "node")
    npm = executable(node / "lib" / "node_modules" / "npm" / "bin" / "npm-cli.js")
    (node / "bin" / "npm").symlink_to(npm)
    venv = area / "venv"
    put(venv / "pyvenv.cfg")
    executable(venv / "bin" / "python3")
    other_checkout = area / "other-checkout"
    (other_checkout / ".git").mkdir(parents=True)
    executable(other_checkout / "bin" / "python3")
    outside = area / "bin"
    lone = executable(outside / "runner")
    secret = executable(box.home / ".ssh" / "git")
    (outside / "git").symlink_to(secret)
    uv_python = box.home / ".local" / "share" / "uv" / "python"
    uv_python.mkdir(parents=True)
    developer = area / "Developer"
    executable(developer / "usr" / "bin" / "git")
    developer_link = area / "xcode_select_link"
    developer_link.symlink_to(developer)
    monkeypatch.setattr(testbox, "_HOMEBREW", brew)
    monkeypatch.setattr(testbox, "_DEVELOPER_LINK", developer_link)
    monkeypatch.setattr(testbox, "_DEVELOPER_DEFAULTS", ())
    monkeypatch.delenv("UV_PYTHON_INSTALL_DIR", raising=False)
    monkeypatch.setattr(testbox, "_search_path", lambda: (
        venv / "bin", other_checkout / "bin", outside, node / "bin", python / "bin", brew / "bin",
    ))
    credentials = testbox._credential_roots(box.home, box.settings.root.resolve(), {})
    scope = testbox._Scope(box.home, box.settings.root.resolve(), (box.settings.state_dir.resolve(), *credentials))
    reads, paths, selected, managed, links = testbox._toolchain({}, scope, "runner", None)
    assert links == {"npm": npm}  # node/bin is not granted; brew/bin is, so its uv link needs no copy
    assert set(reads) == {
        *brew_paths, cell, python, node_binary, npm, node / "lib" / "node_modules", lone, developer, uv_python,
    }
    assert set(paths) == {outside, node / "bin", python / "bin", brew / "bin"}
    assert selected == developer and managed == uv_python
    with pytest.raises(testbox.PolicyRefused, match="toolchain_roots.*protected path"):
        testbox._toolchain({"toolchain_roots": [str(outside / "git")]}, scope, "", None)
    for path in (brew, brew / "var", brew / "etc" / "elsewhere"):
        with pytest.raises(testbox.PolicyRefused, match="toolchain_roots.*Homebrew"):
            testbox._toolchain({"toolchain_roots": [str(path)]}, scope, "", None)


def test_the_program_to_read_can_come_from_another_command(box, monkeypatch):
    seen, toolchain = [], testbox._toolchain
    monkeypatch.setattr(testbox, "_toolchain", lambda options, scope, first, bundle: (
        seen.append(first) or toolchain(options, scope, first, bundle)))
    for program in ({}, {"program_of": "runner -q"}):
        prepared = testbox.prepare(box.settings, box.tree, "helper --all", **program)
        assert not testbox._remove_scratch(prepared.scratch)
    assert seen == ["helper", "runner"]


@pytest.mark.outside_sandbox("a temporary directory that is in no checkout")
def test_exact_environment_and_pinned_git_grants(box, tmp_path, monkeypatch):
    pin = gitops.pin_for(box.tree)
    assert pin is not None
    base = tmp_path.resolve() / "Python Install"
    (base / "lib" / "python3.13").mkdir(parents=True)
    executable(base / "bin" / "python3")
    bundle = box.settings.root.resolve() / "dependency bundle"
    put(bundle / "pyvenv.cfg", f"home = {base / 'bin'}\n")
    (bundle / "bin").mkdir()
    (bundle / "node_modules" / ".bin").mkdir(parents=True)
    tool = tmp_path.resolve() / "tool"
    developer = tmp_path.resolve() / "Developer"
    managed = tmp_path.resolve() / "managed"
    for path in (tool, developer, managed):
        path.mkdir()
    monkeypatch.setattr(testbox, "_toolchain", lambda *args: ((), (tool,), developer, managed, {}))
    box.configure(dependency_dir=str(bundle), timeout=41, network="deny")
    prepared = testbox.prepare(box.settings, box.tree, "python3 -m pytest", execution_id="fixture")
    request, scratch = prepared.request, prepared.scratch
    env = request.policy.env
    assert set(env) == _ENV | {"UV_PYTHON_INSTALL_DIR", "UV_NO_SYNC", "VIRTUAL_ENV", "NODE_PATH"}
    assert env["PATH"].split(os.pathsep) == list(map(str, (
        bundle / "bin", bundle / "node_modules" / ".bin", tool, developer / "usr" / "bin", "/usr/bin", "/bin",
    )))
    assert env["USER"] == env["LOGNAME"] == "sandbox"
    assert env["LANG"] == "en_US.UTF-8" and env["TERM"] == "dumb"
    assert env["VIRTUAL_ENV"] == env["UV_PROJECT_ENVIRONMENT"] == str(bundle)
    assert env["NODE_PATH"] == str(bundle / "node_modules") and env["UV_NO_SYNC"] == "1"
    assert env["UV_PYTHON_INSTALL_DIR"] == str(managed) and env["UV_PYTHON_DOWNLOADS"] == "never"
    assert env["GIT_OPTIONAL_LOCKS"] == "0" and env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["UV_OFFLINE"] == env["UV_NO_CONFIG"] == env["PIP_NO_INDEX"] == "1"
    assert env["npm_config_offline"] == "true"
    assert shlex.split(env["PYTEST_ADDOPTS"]) == ["-o", f"cache_dir={scratch / 'pytest-cache'}"]
    assert "user" in (Path(env["HOME"]) / ".gitconfig").read_text()
    assert request.argv == ("/bin/sh", "-c", "python3 -m pytest") and request.execution_id == "fixture"
    assert request.cwd == request.worktree == box.tree
    assert request.policy.write_roots == (box.tree, scratch)
    assert request.policy.hidden_roots == (box.settings.root.resolve(),)
    # The same for every project of the user, and outside the configuration, which is a deny root.
    assert request.record_directory == box.home / ".local" / "state" / "agent-harness" / "sandbox" / "records"
    assert scratch.parent == box.settings.state_dir.resolve() / "sandbox"
    assert scratch.stat().st_mode & 0o777 == 0o700
    assert request.policy.timeout == 41 and request.policy.output_cap == 4 * 1024**2
    assert request.policy.rlimits == sandbox.RLimits(4096, 1024**3, processes=256, free_space=5 * 1024**3)
    common = {"HEAD", "config", "packed-refs", "shallow", "info/exclude", "objects", "refs"}
    expected = {pin.common / name for name in common if (pin.common / name).exists()}
    assert set(request.policy.read_roots) == {pin.git_dir, base, bundle, *expected}
    assert not testbox._remove_scratch(scratch)


def test_pytest_cache_path_with_spaces_and_no_bundle(tmp_path):
    scratch = tmp_path / "scratch with spaces"
    scratch.mkdir()
    env = testbox._environment(scratch, (), None, None, None, False, None)
    assert set(env) == _ENV
    assert shlex.split(env["PYTEST_ADDOPTS"]) == ["-o", f"cache_dir={scratch / 'pytest-cache'}"]
    assert env["UV_PROJECT_ENVIRONMENT"] == str(scratch / "venv")


def test_unreachable_tool_links_are_recreated_in_scratch(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    target = executable(tmp_path / "install" / "npm-cli.js")
    env = testbox._environment(scratch, (tmp_path / "tools",), None, None, None, False, None, {"npm": target})
    assert env["PATH"].split(os.pathsep)[:2] == [str(scratch / "bin"), str(tmp_path / "tools")]
    assert (scratch / "bin" / "npm").readlink() == target
    assert not testbox._remove_scratch(scratch)
    assert target.is_file()


def test_scratch_cleanup_is_symlink_safe_and_never_reuses_a_failed_path(box, monkeypatch):
    outside = put(box.home / "outside" / "keep", "keep")
    visited = []
    cancel = object()

    def do_run(request, *, cancel=None, verify):
        assert cancel is expected_cancel
        scratch = request.policy.write_roots[-1]
        visited.append(scratch)
        (scratch / "link").symlink_to(outside.parent)
        readonly = scratch / "readonly"
        put(readonly / "clear")
        readonly.chmod(0o500)
        return sandbox.ExecResult("completed", exit_code=0)

    expected_cancel = cancel
    monkeypatch.setattr(sandbox, "run", do_run)
    first = testbox.run(box.settings, box.tree, ("true",), cancel=cancel)
    assert first.exit_code == 0 and not first.reason
    assert not visited[0].exists() and outside.read_text() == "keep"

    remove = testbox._remove_scratch
    monkeypatch.setattr(testbox, "_remove_scratch", lambda path: f"could not remove {path}")
    second = testbox.run(box.settings, box.tree, ("true",), cancel=cancel)
    assert second.status == "completed" and second.exit_code == 0 and str(visited[1]) in second.reason
    monkeypatch.setattr(testbox, "_remove_scratch", remove)
    third = testbox.run(box.settings, box.tree, ("true",), cancel=cancel)
    assert third.exit_code == 0 and len(set(visited)) == 3
    assert visited[1].exists() and not visited[2].exists() and outside.read_text() == "keep"
    assert not remove(visited[1])


def test_scratch_that_nobody_can_open_is_repaired_or_reported(tmp_path):
    scratch = tmp_path / "scratch"
    locked = scratch / "locked"
    put(locked / "inner" / "file")
    locked.chmod(0)
    reason = testbox._remove_scratch(scratch)
    if os.chmod in os.supports_follow_symlinks:  # as on macOS
        assert not reason and not scratch.exists()
    else:
        assert str(scratch) in reason and locked.is_dir()
        locked.chmod(0o700)


def test_clean_scratch_only_sweeps_generated_names(settings):
    parent = testbox.sandbox_directory(settings.root.resolve())
    generated = parent / ("run-" + "a" * 32)
    generated.mkdir()
    others = [parent / name for name in ("keep", "run-short", "run-" + "g" * 32, "run-" + "b" * 33)]
    for directory in others:
        directory.mkdir()
    assert not testbox.clean_scratch(settings)
    assert not generated.exists() and all(directory.is_dir() for directory in others)


def test_scratch_deadline_is_checked_during_directory_enumeration(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    enumerated = 0
    now = 0

    def entries():
        nonlocal enumerated, now
        for entry in range(1024):
            enumerated += 1
            now = 2
            yield SimpleNamespace(name=str(entry))

    def listdir(_fd):
        return [entry.name for entry in entries()]

    with monkeypatch.context() as patch:
        patch.setattr(testbox.os, "scandir", lambda _fd: nullcontext(entries()))
        patch.setattr(testbox.os, "listdir", listdir)
        patch.setattr(testbox.time, "monotonic", lambda: now)
        reason = testbox._remove_scratch(scratch, seconds=1)
    assert "not done after 1 seconds" in reason and scratch.is_dir()
    assert 0 < enumerated < 1024


def test_quarantine_keeps_scratch_and_unavailable_backend_does_not(box, monkeypatch):
    def quarantine(request, **_):
        assert request.policy.write_roots[-1].is_dir()
        return sandbox.ExecResult("blocked", quarantined=True, admitted=admitted, reason="cleanup uncertain")

    real_run = sandbox.run
    monkeypatch.setattr(sandbox, "run", quarantine)
    admitted = False  # refused because of an earlier run's quarantine
    assert box.run("true").quarantined and not list((box.settings.state_dir / "sandbox").glob("run-*"))
    admitted = True  # whether or not its record can still be read
    result = box.run("true")
    assert result.status == "blocked" and result.quarantined
    scratch, = (box.settings.state_dir / "sandbox").glob("run-*")
    assert scratch.is_dir() and not testbox._remove_scratch(scratch)

    with monkeypatch.context() as patch:
        patch.setattr(sandbox, "run", real_run)
        patch.setattr(sandbox, "_backend", lambda: None)
        result = box.run("true")
    assert result.status == "blocked" and result.reason == "no sandbox backend available"
    assert not list((box.settings.state_dir / "sandbox").glob("run-*"))


_DENIED = """\
import errno
def denied(action, path, errors=(errno.EACCES, errno.EPERM)):
    try:
        action()
    except OSError as error:
        assert error.errno in errors, (path, error)
    else:
        raise AssertionError(f"unexpected permission: {path}")
def absent(path):  # exists on the host, where the caller has just read it
    denied(path.read_bytes, path, (errno.ENOENT,))
    denied(path.lstat, path, (errno.ENOENT,))
"""


def _completed(result):
    assert result.status == "completed" and result.exit_code == 0 and not result.quarantined, (
        result, result.output.decode(errors="replace")
    )
    return result.output


def _probe(box, source, *args):
    return _completed(box.run("python3", "-c", source, *map(str, args)))


@pytest.mark.seatbelt
@pytest.mark.skipif(sys.platform != "darwin", reason="real Seatbelt probes require Darwin")
class TestSeatbeltPolicy:
    def test_real_developer_git_and_python_path_order(self, box):
        selected = testbox.prepare(box.settings, box.tree, ("python3",))
        try:
            path = selected.request.policy.env["PATH"].split(os.pathsep)
            developer = next((Path(directory) / "git" for directory in path[:-2]
                              if Path(directory).parts[-2:] == ("usr", "bin")), None)
            assert developer and developer.is_file(), (
                f"Xcode git missing from {path}. Checked {testbox._DEVELOPER_LINK} and {testbox._DEVELOPER_DEFAULTS}"
            )
            chosen = Path(_probe(box, "import sys; print(sys.executable)").decode().strip()).resolve()
            first = shutil.which("python3", path=os.pathsep.join(path[:path.index(str(developer.parent))]))
            assert first and chosen == Path(first).resolve(), (chosen, first, path)
            managed = os.environ.get("UV_PYTHON_INSTALL_DIR")
            assert managed and chosen.is_relative_to(Path(managed).resolve()), (chosen, managed, path)
            assert b"git version" in _completed(box.run(str(developer), "--version")), developer
        finally:
            assert not testbox._remove_scratch(selected.scratch)

    def test_git_reads_and_write_denials(self, box):
        root = box.settings.root.resolve()
        pin, other = gitops.pin_for(box.tree), gitops.pin_for(box.other)
        assert pin is not None and other is not None
        git(root, "pack-refs", "--all")
        git(root, "branch", "fixture-loose")
        hook = put(pin.common / "hooks" / "fixture")
        other_file = put(box.other / "fixture")
        targets = (root / "app.py", pin.common / "config", hook, pin.common / "refs" / "heads" / "fixture-loose",
                   pin.common / "packed-refs", pin.git_dir / "index", other.git_dir / "HEAD", other_file)
        unchanged = {path: path.read_bytes() for path in targets}
        _probe(box, _DENIED + """\
import sys
from pathlib import Path
writable = Path("write-control")
writable.write_text("control")
assert writable.read_text() == "control"
assert Path(sys.argv[1]).read_bytes()
assert Path(sys.argv[2]).read_bytes()
for filename in sys.argv[3:]:
    path = Path(filename)
    denied(lambda: path.write_bytes(b"unexpected"), path)
for i in (3, 5, 9, 10):
    absent(Path(sys.argv[i]))
""", pin.common / "config", pin.git_dir / "index", *targets)
        assert _completed(box.run("git", "log", "-1", "--format=%s")).strip() == b"init"
        _completed(box.run("git", "status", "--short"))
        assert {path: path.read_bytes() for path in targets} == unchanged

    def test_two_runs_at_once_do_not_disturb_each_other(self, box):
        # The home directory is hidden from both, and with it the markers by which cleanup finds the other's processes.
        first = []
        wait = """\
import time
from pathlib import Path
Path("up").touch()
while not Path("go").exists():
    time.sleep(0.02)
"""
        runner = threading.Thread(target=lambda: first.append(box.run("python3", "-c", wait)), daemon=True)
        runner.start()
        try:
            deadline = time.monotonic() + 30
            while not (box.tree / "up").exists() and runner.is_alive() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert (box.tree / "up").exists(), first
            second = testbox.run(box.settings, box.other, ("python3", "-c", "print('second')"))
            assert _completed(second) == b"second\n" and runner.is_alive(), first
        finally:
            (box.tree / "go").touch()
            runner.join(timeout=30)
        _completed(first[0])

    def test_run_cannot_move_or_replace_its_own_roots(self, box):
        _probe(box, _DENIED + """\
import ctypes, os
from pathlib import Path
libc = ctypes.CDLL(None, use_errno=True)
def swap(left, right):
    if libc.renameatx_np(-2, os.fsencode(left), -2, os.fsencode(right), 2):  # AT_FDCWD, RENAME_SWAP
        raise OSError(ctypes.get_errno(), "swap")
tree, scratch = Path.cwd(), Path(os.environ["HOME"]).parent
for root, other in ((tree, scratch), (scratch, tree)):
    link, inner = other / "link", root / "inner"
    link.symlink_to("/usr")
    inner.mkdir()
    swap(inner, link)
    swap(inner, link)
    inner.rename(other / "inner")
    (other / "inner").rmdir()
    denied(lambda: swap(root, link), root)
    denied(lambda: root.rename(other / "moved"), root)
    denied(root.rmdir, root)
    link.unlink()
    assert root.is_dir() and not root.is_symlink()
""")

    def test_git_can_make_a_scratch_repository(self, box):
        assert _probe(box, """\
import os
import subprocess
from pathlib import Path
root = Path(os.environ["TMPDIR"]) / "git-fixture"
root.mkdir()
(root / "file").write_text("control")
def git(*args):
    return subprocess.check_output(["git", *args], cwd=root)
git("init", "-q")
git("add", "file")
git("commit", "-qm", "isolated commit")
assert git("log", "-1", "--format=%ae").strip() == b"sandbox@example.invalid"
print("scratch commit")
""") == b"scratch commit\n"

    def test_credentials_state_config_and_symlinks(self, box):
        credentials = [put(box.home / name) for name in _CREDENTIAL_FILES]
        approvals = hostexec._store(box.settings).path
        web.token_for(box.settings)
        token = box.settings.state_dir / "web-token"
        opt_in = put(hostexec.opt_in_record_path(box.settings))
        config_file = put(config.user_dir() / "config.toml")
        main = box.settings.root.resolve()
        (box.tree / "keys").symlink_to(box.home / ".ssh")
        (box.tree / "checkout").symlink_to(main)
        (box.tree / "root").symlink_to("/")
        outside = [*credentials, approvals, token, opt_in, config_file]
        assert all(path.read_bytes() for path in outside)
        (box.tree / "positive").symlink_to(box.tree / "app.py")
        aliases = (Path("keys/key"), Path("root") / str(credentials[0]).lstrip("/"))
        hidden = [path for path in outside if sandbox.within(path.resolve(), main)]
        denied = [path for path in outside if path not in hidden]
        assert token in hidden and config_file in denied and set(credentials) <= set(denied)
        _probe(box, _DENIED + """\
import sys
from pathlib import Path
assert Path("positive").read_bytes() == Path("app.py").read_bytes()
split = sys.argv.index("--")
for filename in sys.argv[1:split]:
    path = Path(filename)
    denied(path.read_bytes, path)
for filename in sys.argv[split + 1:]:
    absent(Path(filename))
denied(Path("checkout/app.py").read_bytes, "checkout alias", (errno.ENOENT,))
""", *denied, *aliases, "--", *hidden)
        for path in outside:
            box.configure(toolchain_roots=[str(path.parent)])
            result = box.run("python3", "-c", "raise SystemExit('policy admitted an unsafe grant')")
            assert result.status == "blocked" and "toolchain_roots" in result.reason, (path, result)

    @pytest.mark.parametrize("above", ("checkout", "home"))
    def test_configuration_above_the_worktree_looks_absent(self, box, tmp_path, monkeypatch, above):
        parents = [box.settings.root.resolve()]
        if above == "home":
            use_account_home(monkeypatch, tmp_path.resolve())
            parents.append(tmp_path.resolve())
        names = ("pyproject.toml", "pytest.ini", "package.json", ".env", "node_modules/fixture/package.json")
        outside = [put(parent / name, "[host control") for parent in parents for name in names]
        put(box.tree / "pyproject.toml", "")
        assert all(path.read_text() == "[host control" for path in outside)
        _probe(box, _DENIED + """\
import sys
from pathlib import Path
assert Path("pyproject.toml").is_file() and Path("app.py").read_text()
for filename in sys.argv[1:]:
    path = Path(filename)
    absent(path)
    assert not path.is_file()
    denied(lambda: path.write_text("unexpected"), path)
""", *outside)
        assert all(path.read_text() == "[host control" for path in outside)

    def test_user_denies_override_read_grants(self, box, tmp_path):
        bundle = box.settings.root / "read-only"
        relative = put(bundle / "node_modules" / "private")
        absolute = put(tmp_path / "extra-tool" / "private")
        controls = [put(path.with_name("public"), "control") for path in (relative, absolute)]
        assert relative.read_text() == absolute.read_text() == "fixture\n"
        box.configure(dependency_dir=str(bundle), toolchain_roots=[str(absolute.parent)],
                      deny_roots=[str(relative.relative_to(box.settings.root)), str(absolute)])
        _probe(box, _DENIED + """\
import sys
from pathlib import Path
for filename in sys.argv[1:3]:
    assert Path(filename).read_text() == "control"
for filename in sys.argv[3:]:
    path = Path(filename)
    denied(path.read_bytes, path)
""", *controls, relative, absolute)

    def test_exact_environment_in_a_real_command(self, box):
        result = _probe(box, "import json, os; print(json.dumps(dict(os.environ)))")
        env = json.loads(result)
        expected = _ENV.copy()
        if os.environ.get("UV_PYTHON_INSTALL_DIR"):
            expected.add("UV_PYTHON_INSTALL_DIR")
        assert set(env) == expected, env
        scratch = Path(env["HOME"]).parent
        assert Path(env["TMPDIR"]).parent == scratch and Path(env["UV_PROJECT_ENVIRONMENT"]).parent == scratch
        assert env["GIT_OPTIONAL_LOCKS"] == "0" and env["GIT_CONFIG_NOSYSTEM"] == "1"
        assert env["UV_OFFLINE"] == env["UV_NO_CONFIG"] == env["PIP_NO_INDEX"] == "1"
        assert not scratch.exists()

    @pytest.mark.parametrize("runner", ("npm", "uv"))
    def test_lifecycle_children_remain_confined(self, box, runner):
        private = put(box.home / ".ssh" / "fixture")
        assert private.read_text() == "fixture\n"
        private.write_text("host control")
        installed = shutil.which(runner)
        assert installed, f"{runner} missing from CI PATH {os.environ['PATH']}"
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            address = listener.getsockname()
            with socket.create_connection(address, timeout=2):
                connection, _ = listener.accept()
                connection.close()
            put(box.tree / "child.py", _DENIED + f"""\
import os
import socket
from pathlib import Path
protected = Path({str(private)!r})
assert Path("app.py").read_text()
writable = Path(os.environ["TMPDIR"]) / "child-control"
writable.write_text("child")
assert writable.read_text() == "child"
denied(protected.read_bytes, protected)
denied(lambda: protected.write_text("unexpected"), protected)
denied(lambda: socket.create_connection({address!r}, timeout=2), {address!r})
print("child confined")
""")
            if runner == "npm":
                put(box.tree / "package.json", json.dumps({"scripts": {"test": "python3 child.py"}}))
                command = ("npm", "test")
            else:
                put(box.tree / "pyproject.toml", '[project]\nname = "testbox-fixture"\nversion = "0"\n')
                command = ("uv", "run", "python", "child.py")
                put(box.tree / "child.py", (box.tree / "child.py").read_text() + """
import sys
assert Path(sys.prefix).resolve() == Path(os.environ["UV_PROJECT_ENVIRONMENT"]).resolve(), sys.prefix
""")
            result = box.run(*command)
            assert b"child confined" in _completed(result), (installed, result)
            if runner == "uv":
                miss = box.run("uv", "run", "--with",
                               "testbox-uncached-fixture==0.0.0", "python", "-V")
                assert miss.status == "completed" and miss.exit_code != 0, miss
                assert b"offline" in miss.output.lower() or b"cache" in miss.output.lower(), miss
        assert private.read_text() == "host control"

    def test_cache_prefix_and_scratch_are_fresh_each_run(self, box):
        module = put(box.tree / "fixture_module.py", "VALUE = 'fixture'\n")
        caches = ("XDG_CACHE_HOME", "UV_CACHE_DIR", "PIP_CACHE_DIR", "npm_config_cache", "PYTHONPYCACHEPREFIX")
        first = _probe(box, f"""\
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from importlib.util import cache_from_source
import fixture_module
assert fixture_module.VALUE == "fixture"
assert Path(cache_from_source(fixture_module.__file__)).is_relative_to(os.environ["PYTHONPYCACHEPREFIX"])
# Poison: bytecode of other source with the same size and mtime, beside the unchanged module.
source = Path("fixture_module.py")
original, info = source.read_text(), source.stat()
for text in (original.replace("fixture", "planted"), original):
    source.write_text(text)
    os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))
    if text != original:
        subprocess.run([sys.executable, "-E", "-m", "py_compile", "fixture_module.py"], check=True)
assert list(Path("__pycache__").glob("fixture_module.*.pyc"))
directories = [Path(os.environ[name]) for name in {caches!r}]
directories.append(Path(shlex.split(os.environ["PYTEST_ADDOPTS"])[1].split("=", 1)[1]))
for path in directories:
    path.mkdir(exist_ok=True)
    (path / "previous-run").write_text("control")
    assert (path / "previous-run").is_file()
Path("nested/node_modules").mkdir(parents=True)
Path("nested/node_modules/marker").write_text("untracked")
print(json.dumps([str(path) for path in directories]))
""")
        assert module.read_text() == "VALUE = 'fixture'\n"
        second = box.run("python3", "-c", "raise SystemExit('dependency scan missed the directory')")
        assert second.status == "blocked" and "nested/node_modules" in second.reason
        shutil.rmtree(box.tree / "nested")
        _probe(box, f"""\
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from importlib.util import cache_from_source
import fixture_module
assert fixture_module.VALUE == "fixture"
cache = Path(cache_from_source(fixture_module.__file__))
assert cache.is_relative_to(os.environ["PYTHONPYCACHEPREFIX"]) and cache.is_file(), cache
control = subprocess.check_output([
    sys.executable, "-E", "-c", "import fixture_module; print(fixture_module.VALUE)"
], text=True).strip()
assert control == "planted", control  # without the private prefix the poisoned bytecode runs
directories = [Path(os.environ[name]) for name in {caches!r}]
directories.append(Path(shlex.split(os.environ["PYTEST_ADDOPTS"])[1].split("=", 1)[1]))
for current, previous in zip(directories, json.loads({first.decode()!r}), strict=True):
    assert current != Path(previous)
    assert not (Path(previous) / "previous-run").exists()
    assert not (current / "previous-run").exists()
""")

    def test_hard_link_to_main_checkout_refuses(self, box):
        original = box.settings.root / "app.py"
        expected = original.read_bytes()
        alias = box.tree / "linked-app"
        alias.hardlink_to(original)
        assert alias.stat().st_ino == original.stat().st_ino and alias.read_bytes() == expected
        result = box.run("python3", "-c", "raise SystemExit('hard link scan did not block')")
        assert result.status == "blocked" and "hard link" in result.reason, result
        assert original.read_bytes() == alias.read_bytes() == expected

    def test_read_only_venv_and_node_modules_pass_real_projects(self, box):
        provisioned = os.environ.get("AH_TESTBOX_BUNDLE")
        assert provisioned, "macOS CI must provision AH_TESTBOX_BUNDLE"
        bundle = Path(provisioned)
        assert (bundle / "bin" / "pytest").is_file(), f"pytest is missing from {bundle}"
        assert (bundle / "node_modules" / "testbox-dep" / "index.js").is_file(), bundle
        box.configure(dependency_dir=str(bundle))
        # As in a real project, the unreadable main checkout above the worktree has a pyproject.toml too.
        for root in (box.settings.root, box.tree):
            put(root / "pyproject.toml", '[project]\nname = "testbox-fixture"\nversion = "0"\n')
        put(box.tree / "test_fixture.py", """\
import os
from pathlib import Path

def test_fixture():
    import pytest
    assert Path(pytest.__file__).is_relative_to(os.environ["VIRTUAL_ENV"])
    assert os.environ["UV_NO_SYNC"] == "1"
    assert Path("app.py").read_text()
""")
        for command in (("pytest", "-q"), ("uv", "run", "pytest", "-q")):
            assert b"1 passed" in _completed(box.run(*command)), command
        put(box.tree / "bare.cjs", 'console.log(require("testbox-dep"));')
        assert _completed(box.run("node", "bare.cjs")) == b"bundle\n"  # found through NODE_PATH: no link yet
        (box.tree / "node_modules").symlink_to(bundle / "node_modules")
        put(box.tree / "fixture.cjs", """\
const assert = require("node:assert/strict");
const fs = require("node:fs");
assert.equal(require("testbox-dep"), "bundle");
assert.equal(require("./node_modules/testbox-dep"), "bundle");
assert.throws(
  () => fs.writeFileSync(require.resolve("testbox-dep"), "unexpected"),
  {code: /^(EACCES|EPERM)$/}
);
console.log("node bundle passed");
""")
        assert _completed(box.run("node", "fixture.cjs")) == b"node bundle passed\n"
        _probe(box, _DENIED + """\
import os
from pathlib import Path
cfg = Path(os.environ["VIRTUAL_ENV"]) / "pyvenv.cfg"
assert cfg.read_text()
denied(lambda: cfg.write_text("unexpected"), cfg)
""")

    def test_multiprocessing_queue_stays_denied(self, box):
        assert _probe(box, """
import sys
print(sys.executable)
""").strip()
        _probe(box, _DENIED + """\
import multiprocessing
import queue
control = queue.Queue()
control.put("control")
assert control.get_nowait() == "control"
denied(multiprocessing.Queue, "POSIX semaphore")
""")
