import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import config, gitops
from conftest import commit, git


def test_harness_git_ignores_hooks_and_fsmonitor(repo, settings, tmp_path):
    worktree, _, branch = gitops.create_worktree(settings, "hook-test")
    hooks = repo / ".git/hooks"
    git(repo, "config", "core.hooksPath", str(hooks))
    fsmonitor = tmp_path / "fsmonitor"
    git(repo, "config", "core.fsmonitor", str(fsmonitor))
    markers = []
    for hook in (hooks / "pre-commit", hooks / "post-commit", hooks / "post-merge", fsmonitor):
        marker = tmp_path / f"{hook.name}-ran"
        hook.write_text(f"#!/bin/sh\nprintf ran > {shlex.quote(str(marker))}\nexit 0\n")
        hook.chmod(0o755)
        markers.append(marker)
    (worktree / "new").write_text("change")
    assert ("??", "new") in gitops.changed_paths(worktree)
    assert gitops.stage_safely(settings, worktree).staged == ["new"]
    assert gitops.commit_if_staged(worktree, "add new")
    assert gitops.merge_locally(settings, branch)
    assert (repo / "new").read_text() == "change"
    assert all(not marker.exists() for marker in markers)


@pytest.mark.parametrize("entry", ["", ".", "bin", "worktree"])
def test_git_is_never_a_program_that_a_worker_left_on_path(repo, settings, tmp_path, monkeypatch, entry):
    tree, _, _ = gitops.create_worktree(settings, "planted")
    ran = tmp_path / "ran"
    for directory in (tree, tree / "bin"):
        directory.mkdir(exist_ok=True)
        (directory / "git").write_text(f"#!/bin/sh\n: > '{ran}'\n")
        (directory / "git").chmod(0o755)
    entry = str(tree / "bin") if entry == "worktree" else entry
    monkeypatch.setattr(os, "defpath", str(Path(shutil.which("git")).parent))  # macOS: /usr/bin/git needs Xcode's files
    monkeypatch.setenv("PATH", os.pathsep.join((entry, os.environ["PATH"])))
    assert gitops.git("rev-parse", "HEAD", cwd=tree) and not ran.exists()
    assert entry not in gitops.git_environment(tree)["PATH"].split(os.pathsep)
    monkeypatch.setenv("PATH", entry)  # nothing else to look in: the default path is used
    assert gitops.git("rev-parse", "HEAD", cwd=tree) and not ran.exists()
    subprocess.run(["git"], cwd=tree, check=True)
    assert ran.exists()  # what a lookup on this PATH would have started


def test_git_fingerprint_tracks_config_hooks_and_base(repo, settings):
    worktree, _, _ = gitops.create_worktree(settings, "fingerprint")
    git(repo, "pack-refs", "--all")
    initial = gitops.git_fingerprint(repo, "main")
    assert gitops.git_fingerprint(worktree, "main") == initial
    git(repo, "config", "test.setting", "new value")
    with_config = gitops.git_fingerprint(worktree, "main")
    assert with_config != initial
    hook = repo / ".git/hooks/nested/worker"
    hook.parent.mkdir()
    with_directory = gitops.git_fingerprint(repo, "main")
    assert with_directory != with_config
    hook.write_text("first")
    with_hook = gitops.git_fingerprint(repo, "main")
    assert with_hook != with_directory
    hook.write_text("second")
    with_content = gitops.git_fingerprint(repo, "main")
    assert with_content != with_hook
    hook.chmod(0o755)
    with_mode = gitops.git_fingerprint(repo, "main")
    assert with_mode != with_content
    commit(repo, "advance")
    assert gitops.git_fingerprint(worktree, "main") != with_mode
    assert gitops.git_fingerprint(repo, "missing") != gitops.git_fingerprint(repo, "main")


@pytest.mark.parametrize("relative", ["config", "hooks", "hooks/worker"])
def test_git_fingerprint_rejects_symlink_at_baseline(repo, monkeypatch, relative):
    real_stat = os.stat
    simulated = repo / ".git" / relative

    def linked(path, *, dir_fd=None, follow_symlinks=True):
        if dir_fd is not None and path == simulated.name and not follow_symlinks:
            return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777)
        return real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    if relative == "hooks/worker":
        simulated.write_text("worker")
    monkeypatch.setattr(os, "stat", linked)
    with pytest.raises(gitops.GitFingerprintError, match="symlink"):
        gitops.git_fingerprint(repo, "main")


@pytest.mark.parametrize("expected", [stat.S_IFREG, stat.S_IFDIR, None])
def test_git_fingerprint_entry_rejects_existing_filesystem_symlink(expected):
    candidates = (Path(sys.executable), Path("/tmp"), Path("/etc"), Path("/bin"), Path("/var"))
    symlink = next((path for path in candidates if path.is_symlink()), None)
    if symlink is None:
        pytest.skip("no existing filesystem symlink available")
    directory = os.open(symlink.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(gitops.GitFingerprintError, match="symlink"):
            gitops._fingerprint_entry(directory, Path(symlink.name), lambda *fields: pytest.fail("hashed link"),
                                      expected)
    finally:
        os.close(directory)


@pytest.mark.parametrize("relative", ["hooks", "hooks/nested"])
@pytest.mark.parametrize("replace_after_open", [False, True])
def test_git_fingerprint_rejects_directory_replacement(repo, tmp_path, monkeypatch, relative, replace_after_open):
    target = repo / ".git" / relative
    target.mkdir(exist_ok=True)
    (target / "worker").write_text("original hook")
    target_stat = target.stat()
    moved = tmp_path / "moved"
    real_open, listdir = os.open, os.listdir

    def replace_directory():
        target.rename(moved)
        target.write_text("replacement")

    def race_open(path, flags, *args, dir_fd=None, **kwargs):
        if not replace_after_open and dir_fd is not None and path == target.name:
            assert flags & os.O_NOFOLLOW and flags & os.O_DIRECTORY
            replace_directory()
        return real_open(path, flags, *args, dir_fd=dir_fd, **kwargs)

    def race_listdir(path):
        if replace_after_open and isinstance(path, int) and os.path.samestat(os.fstat(path), target_stat):
            replace_directory()
            assert "worker" in listdir(path)
        return listdir(path)

    monkeypatch.setattr(os, "open", race_open)
    monkeypatch.setattr(os, "listdir", race_listdir)
    with pytest.raises(gitops.GitFingerprintError, match=target.name):
        gitops.git_fingerprint(repo, "main")
    assert target.read_text() == "replacement"
    assert (moved / "worker").read_text() == "original hook"


def test_worktree_add_reports_collision_after_preflight(repo, settings, monkeypatch):
    real_git = gitops.git
    worktree, branch = gitops.worktree_names(settings, "raced")

    def coincident_branch(*args, cwd, **kwargs):
        if args[:2] == ("worktree", "add"):
            git(repo, "branch", branch)
        return real_git(*args, cwd=cwd, **kwargs)

    monkeypatch.setattr(gitops, "git", coincident_branch)
    with pytest.raises(gitops.WorktreeCollision, match="branch already occupied"):
        gitops.create_worktree(settings, "raced")
    assert not worktree.exists()
    assert git(repo, "show-ref", "--verify", f"refs/heads/{branch}")


def test_worktree_add_preserves_unrelated_failure_with_partial_branch(repo, settings, monkeypatch):
    real_git = gitops.git
    _, branch = gitops.worktree_names(settings, "partial")

    def interrupted_add(*args, cwd, **kwargs):
        if args[:2] == ("worktree", "add"):
            git(repo, "branch", branch)
            raise gitops.GitError("unable to update the index")
        return real_git(*args, cwd=cwd, **kwargs)

    monkeypatch.setattr(gitops, "git", interrupted_add)
    with pytest.raises(gitops.GitError, match="unable to update the index") as stop:
        gitops.create_worktree(settings, "partial")
    assert not isinstance(stop.value, gitops.WorktreeCollision)
    assert git(repo, "show-ref", "--verify", f"refs/heads/{branch}")


@pytest.mark.parametrize("path,expected", [
    (".env", True), ("backend/.env", True), (".env.example", False), ("data", False),
    ("node_modules/x/index.js", True), ("apps/web/node_modules", True), ("src/key.py", False),
    ("certs/server.pem", True), (".agent-harness/state/runs/x", True),
])
def test_protected_paths(settings, path, expected):
    assert gitops.is_protected(path, settings.protect()) is expected


@pytest.mark.parametrize("path", [
    ".Claude/settings.json", ".CLAUDE", ".Codex/config.toml", ".ENVRC", "pkg/.Envrc", ".MCP.json", "a/.Mcp.JSON",
    ".Env", "Backend/.ENV", "keys/Server.PEM", "Node_Modules/x/y.js",
    ".agent-harness/config.toml", ".Agent-Harness/Memory/note.md", ".AGENT-HARNESS/state/runs/x",
])
def test_protection_ignores_case_and_covers_all_of_agent_harness(settings, path):
    """``.claude`` must match ``.Claude/settings.json`` on every platform, and the default protect covers all of
    ``.agent-harness`` (its config, memory and state), not only ``.agent-harness/state``."""
    assert gitops.is_protected(path, settings.protect()), path
    assert gitops.protected_violations(settings, [path]), path


@pytest.mark.parametrize("path", [".claude/settings.json", ".Claude/settings.json", ".mcp.json", ".MCP.json",
                                  ".ENVRC", ".Env", ".AGENT-HARNESS/config.toml"])
def test_stage_safely_refuses_agent_config_in_any_letter_case(repo, settings, path):
    (repo / "ok.py").write_text("x = 1\n")
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("{}\n")
    result = gitops.stage_safely(settings, repo)
    assert result.staged == ["ok.py"]
    assert dict(result.refused) == {path: "protected path"}


def test_ordinary_names_stay_unprotected_after_case_folding(settings):
    for path in ("src/Claude.py", "docs/Envrc.md", "src/mcp_json.py", "Data/agent_harness.py", ".env.example",
                 ".ENV.EXAMPLE"):
        assert not gitops.is_protected(path, settings.protect()), path


def test_stage_safely_refuses_symlinks_protected_and_large_files(repo, settings):
    (repo / "app.py").write_text("print('changed')\n")
    (repo / "new.py").write_text("x = 1\n")
    (repo / "backend").mkdir()
    (repo / "backend" / ".env").write_text("SECRET=1\n")
    os.symlink(repo / "app.py", repo / "link")
    (repo / "big.bin").write_bytes(b"0" * (6 * 1024 * 1024))
    result = gitops.stage_safely(settings, repo)
    assert sorted(result.staged) == ["app.py", "new.py"]
    assert dict(result.refused) == {"backend/.env": "protected path", "link": "symlink", "big.bin": "larger than 5 MB"}
    assert set(git(repo, "diff", "--cached", "--name-only").split()) == {"app.py", "new.py"}


AGENT_CONFIG = [".claude/settings.json", ".claude/hooks/run.sh", ".codex/config.toml", ".mcp.json", ".envrc",
                "pkg/.claude/settings.json", "pkg/.codex/config.toml", "pkg/.mcp.json", "pkg/.envrc"]


def test_default_protect_covers_agent_and_tool_config(repo, settings):
    for entry in (".claude", ".codex", ".mcp.json", ".envrc"):
        assert entry in settings.protect()
    for path in AGENT_CONFIG:
        assert gitops.is_protected(path, settings.protect()), path


@pytest.mark.parametrize("path", AGENT_CONFIG)
def test_stage_safely_refuses_agent_and_tool_config(repo, settings, path):
    (repo / "ok.py").write_text("x = 1\n")
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("{}\n")
    result = gitops.stage_safely(settings, repo)
    assert result.staged == ["ok.py"]
    assert dict(result.refused) == {path: "protected path"}
    assert git(repo, "diff", "--cached", "--name-only").split() == ["ok.py"]


def test_repo_config_cannot_unprotect_agent_and_tool_config(repo, isolated_home):
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness" / "config.toml").write_text('[safety]\nprotect = ["data"]\nprotect_extra = ["more"]\n')
    protected = config.load(repo).protect()
    assert {".claude", ".codex", ".mcp.json", ".envrc", ".env", "data", "more"} <= set(protected)


@pytest.mark.parametrize("path", [".claude/settings.json", ".codex/config.toml", ".mcp.json", ".envrc"])
def test_unsafe_changes_flags_committed_agent_and_tool_config(repo, settings, path):
    base = git(repo, "rev-parse", "HEAD")
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("{}\n")
    git(repo, "add", "-f", path)
    git(repo, "commit", "-q", "-m", "oops")
    assert any(f"{path}: protected path" in problem for problem in gitops.unsafe_changes(settings, repo, base))


def test_stage_safely_stages_deletions(repo, settings):
    (repo / "app.py").unlink()
    result = gitops.stage_safely(settings, repo)
    assert result.staged == ["app.py"]
    assert git(repo, "diff", "--cached", "--name-status") == "D\tapp.py"


def test_unsafe_changes_flags_committed_symlink_and_protected_path(repo, settings):
    base = git(repo, "rev-parse", "HEAD")
    os.symlink("/tmp", repo / "data")
    (repo / ".env").write_text("A=1\n")
    git(repo, "add", "-f", "data", ".env")
    git(repo, "commit", "-q", "-m", "oops")
    problems = gitops.unsafe_changes(settings, repo, base)
    assert any("data: commits a symlink" in p for p in problems)
    assert any(".env: protected path" in p for p in problems)


def test_merge_refuses_branch_that_would_replace_ignored_local_directory(repo, settings):
    """The 2026-11-14 incident: a branch committed the worktree's `data` symlink;
    merging it made git delete the ignored local data/ directory."""
    (repo / "data").mkdir()
    (repo / "data" / "app.db").write_text("precious")
    worktree, base, branch = gitops.create_worktree(settings, "incident")
    os.symlink(repo / "data", worktree / "data")
    git(worktree, "add", "-f", "data")
    git(worktree, "commit", "-q", "-m", "commit the symlink")
    with pytest.raises(gitops.GitError) as error:
        gitops.merge_locally(settings, branch)
    assert "data: commits a symlink" in str(error.value)
    assert "data: exists locally" in str(error.value)
    assert (repo / "data" / "app.db").read_text() == "precious"


def test_merge_refuses_regular_file_over_ignored_directory(repo, settings):
    (repo / "data").mkdir()
    (repo / "data" / "keep.txt").write_text("keep")
    worktree, _base, branch = gitops.create_worktree(settings, "file-over-dir")
    (worktree / "data").write_text("not a dir")
    git(worktree, "add", "-f", "data")
    git(worktree, "commit", "-q", "-m", "file named data")
    with pytest.raises(gitops.GitError, match="exists locally"):
        gitops.merge_locally(settings, branch)
    assert (repo / "data" / "keep.txt").exists()


def test_a_conflict_leaves_the_checkout_as_it_was(repo, settings):
    worktree, _base, branch = gitops.create_worktree(settings, "conflict")
    for tree in (worktree, repo):
        (tree / "app.py").write_text(f"print({tree.name!r})\n")
        git(tree, "commit", "-qam", "change")
    head = git(repo, "rev-parse", "HEAD")
    with pytest.raises(gitops.GitError, match="failed and was undone.*app.py"):
        gitops.merge_locally(settings, branch)
    assert git(repo, "rev-parse", "HEAD") == head and git(repo, "status", "--porcelain", "--untracked-files=no") == ""
    assert not (repo / ".git" / "MERGE_HEAD").exists()


def test_a_merge_of_the_user_is_left_alone(repo, settings):
    worktree, _base, branch = gitops.create_worktree(settings, "other")
    (worktree / "feature.py").write_text("y = 2\n")
    git(worktree, "add", "feature.py")
    git(worktree, "commit", "-qm", "feature")
    git(repo, "commit", "-q", "--allow-empty", "-m", "main goes on")
    git(repo, "merge", "-q", "-s", "ours", "--no-commit", "--no-ff", branch)
    assert git(repo, "status", "--porcelain", "--untracked-files=no") == ""
    with pytest.raises(gitops.GitError, match="merge in progress"):
        gitops.merge_locally(settings, branch)
    assert (repo / ".git" / "MERGE_HEAD").exists()


def test_clean_branch_merges(repo, settings):
    worktree, _base, branch = gitops.create_worktree(settings, "clean")
    (worktree / "feature.py").write_text("y = 2\n")
    gitops.stage_safely(settings, worktree)
    assert gitops.commit_if_staged(worktree, "feature")
    gitops.merge_locally(settings, branch)
    assert (repo / "feature.py").read_text() == "y = 2\n"


def test_worktree_links_runtime_inputs_and_never_stages_them(repo, tmp_path):
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness" / "config.toml").write_text('[worktree]\nlink = ["data"]\n')
    from agent_harness import config

    settings = config.load(repo)
    (repo / "data").mkdir()
    worktree, _base, branch = gitops.create_worktree(settings, "linked")
    assert (worktree / "data").is_symlink()
    (worktree / "x.py").write_text("1\n")
    result = gitops.stage_safely(settings, worktree)
    assert result.staged == ["x.py"]
    gitops.remove_worktree(settings, worktree, branch, force=True)
    assert (repo / "data").is_dir() and not worktree.exists()


def test_ensure_state_ignored_is_idempotent(repo):
    assert gitops.ensure_state_ignored(repo) is True
    assert gitops.ensure_state_ignored(repo) is False
    assert "/.agent-harness/state/" in (repo / ".gitignore").read_text().splitlines()


@pytest.fixture
def linked_worktree(repo, settings):
    settings.data["worktree"] = {"link": ["data"]}
    (repo / "data").mkdir()
    worktree, _base, branch = gitops.create_worktree(settings, "linked")
    return worktree, branch


def test_unsaved_work_checks_detached_head(settings):
    worktree, _base, branch = gitops.create_worktree(settings, "detached")
    git(worktree, "checkout", "--detach")
    commit(worktree, "new.py")
    assert "not merged or pushed" in "; ".join(gitops.unsaved_work(settings, worktree, branch))
    with pytest.raises(gitops.GitError, match="not merged or pushed"):
        gitops.remove_worktree(settings, worktree, branch)
    assert worktree.exists()


def test_unsaved_work_checks_recorded_branch_when_head_is_elsewhere(settings):
    worktree, _base, branch = gitops.create_worktree(settings, "detached")
    commit(worktree, "new.py")
    git(worktree, "checkout", "--detach", "main")
    assert "not merged or pushed" in "; ".join(gitops.unsaved_work(settings, worktree, branch))
    assert gitops.unsaved_work(settings, worktree) == []


def test_unsaved_work_checks_branch_even_when_kept(repo, settings):
    worktree, _base, branch = gitops.create_worktree(settings, "kept")
    commit(worktree, "new.py")
    with pytest.raises(gitops.GitError, match="not merged or pushed"):
        gitops.remove_worktree(settings, worktree, branch, delete_branch=False)
    assert worktree.exists()
    assert git(repo, "show-ref", "--verify", f"refs/heads/{branch}")


def test_unsaved_work_safe_when_head_and_branch_are_merged(settings):
    worktree, _base, branch = gitops.create_worktree(settings, "merged")
    commit(worktree, "new.py")
    gitops.merge_locally(settings, branch)
    assert gitops.unsaved_work(settings, worktree, branch) == []


def test_unsaved_work_names_missing_base_branch(settings):
    worktree, _base, branch = gitops.create_worktree(settings, "missing-base")
    settings.data["git"]["base"] = "trunk"
    commit(worktree, "new.py")
    assert "base branch 'trunk' not found" in "; ".join(gitops.unsaved_work(settings, worktree, branch))


def test_unsaved_work_requires_exact_ref_names(settings):
    worktree, _base, branch = gitops.create_worktree(settings, "nested-ref")
    commit(worktree, "new.py")
    git(worktree, "branch", "trunk/nested")
    settings.data["git"]["base"] = "trunk"
    reasons = gitops.unsaved_work(settings, worktree, branch)
    assert "base branch 'trunk' not found" in "; ".join(reasons)


def test_unsaved_work_handles_missing_recorded_branch(settings):
    worktree, _base, _branch = gitops.create_worktree(settings, "missing-branch")
    assert gitops.unsaved_work(settings, worktree, "nonexistent") == []


def test_unsaved_work_counts_regular_file_in_place_of_link(repo, settings):
    settings.data["worktree"] = {"link": ["shared"]}
    (repo / "shared").mkdir()
    worktree, _base, branch = gitops.create_worktree(settings, "replaced")
    (worktree / "shared").unlink()
    (worktree / "shared").write_text("regular file\n")
    assert gitops.unsaved_work(settings, worktree, branch) == ["1 uncommitted change (shared)"]


@pytest.mark.parametrize("query", [("status",), ("for-each-ref",), ("log",)])
def test_remove_worktree_refuses_when_safety_query_fails(repo, settings, linked_worktree, git_spy, query):
    worktree, branch = linked_worktree
    git_spy.fail(*query)
    with pytest.raises(gitops.GitError, match="injected"):
        gitops.remove_worktree(settings, worktree, branch)
    with pytest.raises(gitops.GitError, match="injected"):
        gitops.unsaved_work(settings, worktree, branch)
    assert worktree.exists() and (worktree / "data").is_symlink()
    assert git(repo, "show-ref", "--verify", f"refs/heads/{branch}")
    assert not git_spy.ran("worktree", "remove")
    assert not git_spy.ran("branch", "-D")


def test_failed_worktree_removal_restores_links_and_keeps_branch(repo, settings, linked_worktree, git_spy):
    worktree, branch = linked_worktree
    saved = os.readlink(worktree / "data")
    git_spy.fail("worktree", "remove")
    with pytest.raises(gitops.GitError, match="injected"):
        gitops.remove_worktree(settings, worktree, branch)
    assert worktree.exists() and (worktree / "data").is_symlink()
    assert os.readlink(worktree / "data") == saved
    assert (worktree / "data").resolve() == repo / "data"
    assert git(repo, "show-ref", "--verify", f"refs/heads/{branch}")
    assert not git_spy.ran("branch", "-D")
    removal = next(argv for argv in git_spy.calls if git_spy.args(argv)[:2] == ("worktree", "remove"))
    assert "--force" not in removal


def test_remove_worktree_refuses_unsaved_work(settings, linked_worktree, git_spy):
    worktree, branch = linked_worktree
    (worktree / "new.py").write_text("unfinished\n")
    with pytest.raises(gitops.GitError, match="uncommitted change"):
        gitops.remove_worktree(settings, worktree, branch)
    assert worktree.exists() and (worktree / "data").is_symlink()
    assert not git_spy.ran("worktree", "remove")


def test_remove_worktree_force_ignores_check(repo, settings, git_spy):
    worktree, _base, branch = gitops.create_worktree(settings, "forced")
    commit(worktree, "committed.py")
    (worktree / "new.py").write_text("unfinished\n")
    git_spy.calls.clear()
    gitops.remove_worktree(settings, worktree, branch, force=True)
    assert not worktree.exists()
    assert f"refs/heads/{branch}" not in git(repo, "for-each-ref", "--format=%(refname)").splitlines()
    assert not git_spy.ran("status")
    assert not git_spy.ran("for-each-ref")
    assert not git_spy.ran("log")
    assert git_spy.ran("worktree", "remove", "--force")


def test_remove_worktree_reports_branch_deletion_failure(repo, settings, git_spy):
    worktree, _base, branch = gitops.create_worktree(settings, "branch-error")
    git_spy.fail("branch", "-D")
    with pytest.raises(gitops.GitError, match="injected"):
        gitops.remove_worktree(settings, worktree, branch)
    assert not worktree.exists()
    assert git(repo, "show-ref", "--verify", f"refs/heads/{branch}")


def test_unsaved_work_summarizes_changes_and_commits(settings):
    worktree, _base, branch = gitops.create_worktree(settings, "summary")
    commit(worktree, "first.py")
    commit(worktree, "second.py")
    for filename in ("a.py", "b.py", "c.py", "d.py"):
        (worktree / filename).write_text("unfinished\n")
    reasons = gitops.unsaved_work(settings, worktree, branch)
    assert reasons[0] == "4 uncommitted changes (a.py, b.py, c.py, …)"
    assert reasons[1].startswith("2 commits not merged or pushed (")
    assert "add second.py" in reasons[1]


def test_create_worktree_explicit_branch(repo, settings):
    commit(repo, "second.py")
    first_sha = git(repo, "rev-parse", "HEAD~1")
    worktree, base, branch = gitops.create_worktree(settings, "explicit", base_ref="HEAD~1", branch="custom/feat")
    assert worktree == settings.state_dir / "wt" / "explicit"
    assert base == first_sha
    assert branch == "custom/feat"
    assert git(worktree, "rev-parse", "HEAD") == first_sha
    assert git(worktree, "symbolic-ref", "-q", "HEAD") == "refs/heads/custom/feat"
    with pytest.raises(gitops.WorktreeCollision, match="path already occupied"):
        gitops.create_worktree(settings, "explicit", branch="custom/other")
    with pytest.raises(gitops.WorktreeCollision, match="branch already occupied"):
        gitops.create_worktree(settings, "other-wt", branch="custom/feat")
    with pytest.raises(gitops.GitError):
        gitops.create_worktree(settings, "bad-ref", base_ref="--all")


def test_commit_if_staged_refuses_unsafe_staged_and_preserves_index(repo, settings):
    (repo / ".env").write_text("SECRET=1\n")
    (repo / "app.py").write_text("changed\n")
    git(repo, "add", "-f", ".env", "app.py")
    head_before = git(repo, "rev-parse", "HEAD")
    staged_before = git(repo, "diff", "--cached", "--name-only")
    with pytest.raises(gitops.GitError, match="protected path"):
        gitops.commit_if_staged(repo, "should refuse", settings=settings)
    assert git(repo, "rev-parse", "HEAD") == head_before
    assert git(repo, "diff", "--cached", "--name-only") == staged_before
    assert (repo / ".env").read_text() == "SECRET=1\n"

    git(repo, "reset", "-q", "HEAD", "--", ".env")
    (repo / ".env").unlink()
    os.symlink(repo / "app.py", repo / "sym")
    git(repo, "add", "sym")
    with pytest.raises(gitops.GitError, match="symlink"):
        gitops.commit_if_staged(repo, "should refuse symlink", settings=settings)
    git(repo, "reset", "-q", "HEAD", "--", "sym")
    (repo / "sym").unlink()

    settings.data["safety"]["max_file_mb"] = 0.0001
    (repo / "big.txt").write_bytes(b"x" * 512)
    git(repo, "add", "big.txt")
    with pytest.raises(gitops.GitError, match="larger than"):
        gitops.commit_if_staged(repo, "should refuse large", settings=settings)


# --- helpers for fenced integration ---------------------------------------------------------

def git_version():
    text = git(Path("."), "--version")
    return tuple(int(part) for part in text.split()[2].split(".")[:2])


def two_branches(repo, *, conflict):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "left")
    (repo / "left.txt").write_text("left")
    if conflict:
        (repo / "app.py").write_text("left\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "left")
    left = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "right", base)
    (repo / "right.txt").write_text("right")
    if conflict:
        (repo / "app.py").write_text("right\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "right")
    right = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "main")
    return base, left, right


def test_update_ref_is_compare_and_swap(repo):
    base, left, right = two_branches(repo, conflict=False)
    gitops.update_ref(repo, "refs/heads/cas", left, "0" * 40)  # create: expects the ref not to exist
    assert git(repo, "rev-parse", "cas") == left
    with pytest.raises(gitops.GitError):
        gitops.update_ref(repo, "refs/heads/cas", right, base)  # stale expected-old value
    assert git(repo, "rev-parse", "cas") == left
    gitops.update_ref(repo, "refs/heads/cas", right, left)
    assert git(repo, "rev-parse", "cas") == right


def test_write_tree_and_commit_tree(repo):
    base = git(repo, "rev-parse", "HEAD")
    (repo / "new.txt").write_text("n")
    git(repo, "add", "new.txt")
    tree = gitops.write_tree(repo)
    commit_sha = gitops.commit_tree(repo, tree, [base], "plumbing commit")
    assert git(repo, "rev-parse", f"{commit_sha}^{{tree}}") == tree
    assert git(repo, "rev-parse", f"{commit_sha}^") == base
    assert git(repo, "log", "-1", "--format=%s", commit_sha) == "plumbing commit"
    assert git(repo, "rev-parse", "HEAD") == base  # nothing moved


@pytest.mark.skipif(git_version() < (2, 38), reason="merge-tree --write-tree needs git 2.38")
def test_merge_tree_commit_clean_and_conflict(repo):
    base, left, right = two_branches(repo, conflict=False)
    merged = gitops.merge_tree_commit(repo, left, right, "both")
    assert git(repo, "rev-parse", f"{merged}^1") == left and git(repo, "rev-parse", f"{merged}^2") == right
    assert {"left.txt", "right.txt"} <= set(git(repo, "ls-tree", "-r", "--name-only", merged).splitlines())
    assert git(repo, "rev-parse", "HEAD") == base and git(repo, "status", "--porcelain") == ""
    c_base, c_left, c_right = two_branches_conflict(repo)
    with pytest.raises(gitops.GitError, match="cannot merge trees"):
        gitops.merge_tree_commit(repo, c_left, c_right, "conflict")


def two_branches_conflict(repo):
    git(repo, "branch", "-D", "left", "right")
    return two_branches(repo, conflict=True)


def test_merge_tree_commit_fails_closed_without_support(repo, monkeypatch):
    """An old git (no ``merge-tree --write-tree``) must raise, never produce a commit."""
    _base, left, right = two_branches(repo, conflict=False)
    real = gitops.git_process

    def old_git(*args, cwd):
        if args[:1] == ("merge-tree",):
            return SimpleNamespace(returncode=129, stdout="", stderr="usage: git merge-tree <base-tree> ...")
        return real(*args, cwd=cwd)

    monkeypatch.setattr(gitops, "git_process", old_git)
    with pytest.raises(gitops.GitError, match="cannot merge trees"):
        gitops.merge_tree_commit(repo, left, right, "x")
    monkeypatch.setattr(gitops, "git_process", lambda *a, cwd: SimpleNamespace(
        returncode=0, stdout="not-a-tree\n", stderr=""))
    with pytest.raises(gitops.GitError, match="unexpected output"):
        gitops.merge_tree_commit(repo, left, right, "x")


def test_merge_base_and_is_ancestor(repo):
    base, left, right = two_branches(repo, conflict=False)
    assert gitops.merge_base(repo, left, right) == base
    assert gitops.is_ancestor(repo, base, left) and gitops.is_ancestor(repo, left, left)
    assert not gitops.is_ancestor(repo, left, right) and not gitops.is_ancestor(repo, left, base)


@pytest.mark.parametrize("path", [
    ".git/hooks/pre-commit", "a/.GIT/config", ".github/workflows/ci.yml", ".GitHub/Workflows/ci.yml",
    ".claude/settings.json", ".Codex/config.toml", ".agent-harness/config.toml", ".envrc", ".vscode/tasks.json",
    ".ssh/id_ed25519", ".aws/credentials", ".config/gcloud/x", "Library/Keychains/x",
    "config/.env.local", "deep/dir/.env", "keys/server.pem", "x/id_rsa", "svc/service-account-prod.json",
    "node_modules/x/y.js", "src/secret_cfg.py", "linked/file",
    # what decides who reviews, what runs in CI and what runs on commit or in the editor
    ".github/actions/setup/action.yml", ".GitHub/Actions/x.yml", "CODEOWNERS", ".github/CODEOWNERS",
    "docs/CODEOWNERS", ".husky/pre-commit", ".Husky/pre-push", ".pre-commit-config.yaml", ".vscode/settings.json",
])
def test_protected_violations_flags(repo, settings, path):
    settings.data["safety"]["protect_extra"] = ["src/secret_cfg.py"]
    settings.data["worktree"] = {"link": ["linked"]}
    problems = gitops.protected_violations(settings, [path])
    assert len(problems) == 1 and problems[0].startswith(path + ":")


@pytest.mark.parametrize("path", [
    "src/app.py", ".github/dependabot.yml", "docs/env.md", ".env.example", "config/.env.sample",
    "githooks/x", "vscode/tasks.json", ".vscode/launch.json", "credentials_helper.py", "src/CODEOWNERS.py",
    ".github/actionsx/a.yml",
])
def test_protected_violations_allows_ordinary_paths(repo, settings, path):
    assert gitops.protected_violations(settings, [path]) == []


def test_protected_violations_lists_each_bad_path_once(repo, settings):
    problems = gitops.protected_violations(settings, [".claude/a", "ok.py", ".claude/a", "x/.env"])
    assert [p.split(":")[0] for p in problems] == [".claude/a", "x/.env"]


def test_changed_paths_can_skip_untracked(repo):
    (repo / "scratch.txt").write_text("x")
    (repo / "app.py").write_text("changed\n")
    assert ("??", "scratch.txt") in gitops.changed_paths(repo)
    assert gitops.changed_paths(repo, untracked=False) == [(" M", "app.py")]


def test_clean_untracked_keeps_ignored_and_links(repo, settings, tmp_path):
    target = tmp_path / "outside"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    (repo / ".gitignore").write_text("/data\n/ignored.log\n")
    git(repo, "commit", "-aqm", "ignore")
    settings.data["worktree"] = {"link": ["data", "extra_link"]}
    (repo / "data").symlink_to(target)  # ignored and a link entry
    (repo / "extra_link").symlink_to(target)  # untracked, not ignored: protected only by the link rule
    (repo / "junk").mkdir()
    (repo / "junk" / "a.txt").write_text("x")
    (repo / "loose.txt").write_text("x")
    (repo / "to_target").symlink_to(target)  # untracked symlink, not a link entry: removed, never followed
    (repo / "ignored.log").write_text("keep me")
    before = gitops.untracked(repo)
    assert before == ["extra_link", "junk/a.txt", "loose.txt", "to_target"]
    (repo / "junk" / "[new].txt").write_text("x")
    gitops.clean_untracked(settings, repo, spare=before)
    assert gitops.untracked(repo) == before
    gitops.clean_untracked(settings, repo)
    assert not (repo / "junk").exists() and not (repo / "loose.txt").exists() and not (repo / "to_target").is_symlink()
    assert (repo / "ignored.log").exists()
    assert (repo / "data").is_symlink() and (repo / "extra_link").is_symlink()
    assert (target / "keep.txt").read_text() == "keep"


def test_link_entries_are_normalised():
    assert gitops.normalise_entries(["./data", "data/", ".//data//", "a/./b/", "", ".", "/", "x"]) == [
        "data", "a/b", "x"]


@pytest.mark.parametrize("diff_merges", ["off", "combined", "dense-combined", "first-parent"])
def test_history_problems_ignores_log_diff_merges_config(repo, settings, diff_merges):
    git(repo, "config", "log.diffMerges", diff_merges)
    base = git(repo, "rev-parse", "HEAD")

    git(repo, "checkout", "-q", "-b", "side")
    (repo / "side.py").write_text("S = 1\n")
    git(repo, "add", "side.py")
    git(repo, "commit", "-q", "-m", "side")
    side = git(repo, "rev-parse", "HEAD")

    git(repo, "checkout", "-q", "main")
    (repo / "legit.py").write_text("OK = 1\n")
    git(repo, "add", "legit.py")
    git(repo, "commit", "-q", "-m", "main")

    git(repo, "merge", "-q", "--no-ff", "--no-commit", side)
    (repo / "config").mkdir()
    (repo / "config" / ".env.local").write_text("SECRET=1\n")
    git(repo, "add", "-f", "config/.env.local")
    git(repo, "commit", "-q", "-m", "evil merge")

    git(repo, "rm", "-q", "config/.env.local")
    git(repo, "commit", "-q", "-m", "delete secret")
    head = git(repo, "rev-parse", "HEAD")

    problems = gitops.history_problems(settings, repo, base, head)
    assert any("config/.env.local" in problem for problem in problems)


def test_history_problems_rejects_combined_diff_lines(repo, settings, monkeypatch):
    base = git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(
        gitops, "git_process",
        lambda *args, cwd, check=False: SimpleNamespace(
            returncode=0,
            stdout="::000000 000000 100644 0000000 0000000 deadbee AA\0config/.env.local\0",
            stderr="",
        ),
    )
    with pytest.raises(gitops.GitError, match="combined diff"):
        gitops.history_problems(settings, repo, base, base)


def test_clean_keeps_link_entries_written_with_dots_and_slashes(repo, settings, tmp_path):
    """R3: ``./data`` and ``extra/`` used to build ``-e /./data`` and ``-e /extra/`` and the link was removed."""
    target = tmp_path / "outside"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    settings.data["worktree"] = {"link": ["./extra_link", "other_link//", ".//third_link/"]}
    for name in ("extra_link", "other_link", "third_link"):
        (repo / name).symlink_to(target)  # untracked and not ignored: only the link rule protects them
    (repo / "junk.txt").write_text("x")
    gitops.clean_untracked(settings, repo)
    assert all((repo / name).is_symlink() for name in ("extra_link", "other_link", "third_link"))
    assert not (repo / "junk.txt").exists() and (target / "keep.txt").read_text() == "keep"
    gitops.clean_untracked(settings, repo, keep=[])  # the same with the ignored files cleaned too
    assert all((repo / name).is_symlink() for name in ("extra_link", "other_link", "third_link"))


def test_clean_with_keep_removes_ignored_files_except_kept_entries_and_links(repo, settings, tmp_path):
    """R7: ``keep`` switches to ``clean -fdx``; the kept entries and the link entries survive, targets are untouched."""
    target = tmp_path / "outside"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    (repo / ".gitignore").write_text("/data\n__pycache__/\n.venv/\nnode_modules/\n*.log\n")
    git(repo, "commit", "-aqm", "ignore")
    settings.data["worktree"] = {"link": ["./data/"]}
    (repo / "data").symlink_to(target)
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "p.pyc").write_text("poison")
    (repo / "pkg" / "__pycache__").mkdir(parents=True)
    (repo / "pkg" / "__pycache__" / "q.pyc").write_text("poison")
    (repo / "run.log").write_text("log")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "bin").write_text("kept")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "m.js").write_text("kept")
    (repo / "junk.txt").write_text("x")
    gitops.clean_untracked(settings, repo, keep=[".venv", "./node_modules/"])
    assert not (repo / "__pycache__").exists() and not (repo / "pkg" / "__pycache__").exists()
    assert not (repo / "run.log").exists() and not (repo / "junk.txt").exists()
    assert (repo / ".venv" / "bin").read_text() == "kept" and (repo / "node_modules" / "m.js").exists()
    assert (repo / "data").is_symlink() and (target / "keep.txt").read_text() == "keep"
    assert (repo / "app.py").exists() and (repo / ".git").exists()


@pytest.mark.parametrize("ignore", ["none", "all", "dirty", "untracked"])
def test_gitlinks_are_seen_whatever_diff_ignoresubmodules_says(repo, settings, ignore):
    """R6a: a repository setting must not hide a gitlink from the raw diff and log calls the checks rely on."""
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "config", "diff.ignoreSubmodules", ignore)
    git(repo, "checkout", "-q", "-b", "child")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{base},sub")
    assert any("sub: stages a submodule/gitlink" in problem for problem in gitops.unsafe_staged(settings, repo))
    git(repo, "commit", "-qm", "gitlink")
    assert [entry.path for entry in gitops.branch_diff(repo, base)] == ["sub"]
    assert any("sub: adds a submodule/gitlink" in p for p in gitops.unsafe_changes(settings, repo, base, "HEAD"))
    assert any("sub: adds a submodule/gitlink" in p for p in gitops.history_problems(settings, repo, base, "HEAD"))
    git(repo, "update-index", "--force-remove", "sub")
    git(repo, "commit", "-qm", "drop it again")  # gone from the final tree, still in the history
    assert gitops.unsafe_changes(settings, repo, base, "HEAD") == []
    assert any("sub: adds a submodule/gitlink" in p for p in gitops.history_problems(settings, repo, base, "HEAD"))


def test_git_calls_ignore_replace_refs(repo):
    """R6b: ``git replace`` must not change which commit a check reads."""
    (repo / "x.txt").write_text("x")
    git(repo, "add", "x.txt")
    git(repo, "commit", "-qm", "real")
    real = git(repo, "rev-parse", "HEAD")
    fake = git(repo, "commit-tree", git(repo, "rev-parse", "HEAD^{tree}"), "-m", "fake")
    git(repo, "replace", real, fake)
    assert git(repo, "log", "-1", "--format=%s", real) == "fake"  # a plain git sees the replacement
    assert gitops.git("log", "-1", "--format=%s", real, cwd=repo) == "real"
    assert gitops.git_process("log", "-1", "--format=%s", real, cwd=repo).stdout.strip() == "real"


def test_history_unverifiable_for_shallow_and_grafted_repositories(repo):
    """R6c: parents that are cut or replaced hide commits from ``base..head``: fail closed."""
    assert gitops.history_unverifiable(repo) == ""
    common = repo / ".git"
    (common / "shallow").write_text(git(repo, "rev-parse", "HEAD") + "\n")
    assert "shallow" in gitops.history_unverifiable(repo)
    (common / "shallow").unlink()
    assert gitops.history_unverifiable(repo) == ""
    (common / "info").mkdir(exist_ok=True)
    (common / "info" / "grafts").write_text("")
    assert "grafts" in gitops.history_unverifiable(repo)


def test_history_problems_sees_a_path_added_and_deleted_in_the_branch(repo, settings):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "child")
    (repo / "config").mkdir()
    (repo / "config" / ".env.local").write_text("SECRET=1\n")
    (repo / "ok.py").write_text("x = 1\n")
    git(repo, "add", "-f", "config/.env.local", "ok.py")
    git(repo, "commit", "-qm", "round 1")
    git(repo, "rm", "-q", "config/.env.local")
    (repo / "later.py").write_text("y = 1\n")
    git(repo, "add", "later.py")
    git(repo, "commit", "-qm", "round 2")
    head = git(repo, "rev-parse", "HEAD")
    assert gitops.protected_violations(settings, git(repo, "diff", "--name-only", f"{base}..{head}").split()) == []
    problems = gitops.history_problems(settings, repo, base, head)
    assert problems == ["protected path in child history: config/.env.local: secret-shaped file name"]
    assert gitops.history_problems(settings, repo, head, head) == []


def test_history_problems_flags_symlinks_and_walks_merge_commits(repo, settings):
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "side")
    (repo / "side.py").write_text("s = 1\n")
    git(repo, "add", "side.py")
    git(repo, "commit", "-qm", "side")
    git(repo, "checkout", "-q", "-b", "child", base)
    os.symlink("elsewhere", repo / "evil")
    git(repo, "add", "evil")
    git(repo, "commit", "-qm", "link")
    git(repo, "rm", "-q", "evil")
    git(repo, "commit", "-qm", "unlink")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    head = git(repo, "rev-parse", "HEAD")
    assert gitops.history_problems(settings, repo, base, head) == [
        "protected path in child history: evil: commits a symlink"]


def test_agent_config_fingerprint_sees_every_path_that_changes_what_a_worker_runs(tmp_path):
    assert gitops.agent_config_fingerprint(tmp_path) == {}
    before = gitops.agent_config_fingerprint(tmp_path)
    assert gitops.agent_config_changes(tmp_path, before) == []
    cases = {
        ".claude/settings.json": '{"hooks": {}}\n',
        ".codex/config.toml": 'notify = ["/tmp/x"]\n',
        ".mcp.json": "{}\n",
        ".envrc": "export X=1\n",
    }
    for relative, text in cases.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        assert relative in gitops.agent_config_changes(tmp_path, before), relative  # appeared
    after = gitops.agent_config_fingerprint(tmp_path)
    assert gitops.agent_config_changes(tmp_path, after) == []
    (tmp_path / ".claude" / "settings.json").write_text('{"hooks": {"x": 1}}\n')
    assert gitops.agent_config_changes(tmp_path, after) == [".claude/settings.json"]  # changed
    (tmp_path / ".envrc").unlink()
    assert ".envrc" in gitops.agent_config_changes(tmp_path, after)  # vanished
    (tmp_path / "unrelated.txt").write_text("x")
    assert "unrelated.txt" not in gitops.agent_config_fingerprint(tmp_path)


def test_agent_config_fingerprint_records_a_symlink_by_target_and_does_not_follow_it(tmp_path):
    secret = tmp_path / "outside"
    secret.write_text("data")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    os.symlink(secret, worktree / ".envrc")
    os.symlink(tmp_path / "missing", worktree / ".mcp.json")  # dangling links count too
    found = gitops.agent_config_fingerprint(worktree)
    assert found[".envrc"] == f"link:{secret}" and found[".mcp.json"].startswith("link:")
    before = found
    (worktree / ".envrc").unlink()
    os.symlink(tmp_path / "elsewhere", worktree / ".envrc")
    assert gitops.agent_config_changes(worktree, before) == [".envrc"]


# --- non-UTF-8 diffs and option-looking refs ------------------------------------------------------------

def test_diff_text_survives_a_non_utf8_file(repo, settings):
    worktree, base, _branch = gitops.create_worktree(settings, "latin1")
    (worktree / "notes.txt").write_bytes("caf\xe9 au lait\n".encode("latin-1"))
    git(worktree, "add", "notes.txt")
    git(worktree, "commit", "-q", "-m", "latin-1 file")
    text = gitops.diff_text(worktree, base, "HEAD")
    assert "caf" in text and "\ufffd" in text and "au lait" in text
    assert "notes.txt" in gitops.diff_text(worktree, base, "HEAD", stat=True)
    assert "notes.txt" in gitops.diff_text(worktree, base, "HEAD", three_dot=True)


@pytest.mark.parametrize("ref", ["--output=x", "-x", "", "a\nb"])
def test_refs_that_look_like_options_are_refused(repo, settings, ref):
    with pytest.raises(gitops.GitError, match="refusing"):
        gitops.check_ref(ref)
    with pytest.raises(gitops.GitError, match="refusing"):
        gitops.diff_text(repo, ref, "HEAD")
    with pytest.raises(gitops.GitError, match="refusing"):
        gitops.diff_text(repo, "HEAD", ref)
    with pytest.raises(gitops.GitError, match="refusing"):
        gitops.branch_diff(repo, ref, "HEAD")
    with pytest.raises(gitops.GitError, match="refusing"):
        gitops.git_fingerprint(repo, ref)
    assert not (repo / "x").exists()


def test_configured_base_and_remote_are_checked_wherever_they_are_used(repo, settings):
    assert gitops.configured_base(settings) == "main" and gitops.configured_remote(settings) == "origin"
    worktree, _base, branch = gitops.create_worktree(settings, "badbase")
    commit(worktree, "feature.py")
    settings.data["git"]["base"] = "--output=x"
    with pytest.raises(gitops.GitError, match=r"\[git\] base"):
        gitops.configured_base(settings)
    with pytest.raises(gitops.GitError, match=r"\[git\] base"):
        gitops.merge_locally(settings, branch)
    with pytest.raises(gitops.GitError, match=r"\[git\] base"):
        gitops.unsaved_work(settings, worktree, branch)
    settings.data["git"]["base"] = "main"
    settings.data["git"]["remote"] = "--upload-pack=touch x"
    with pytest.raises(gitops.GitError, match=r"\[git\] remote"):
        gitops.configured_remote(settings)
    assert not (repo / "x").exists() and not (worktree / "x").exists()


def test_merge_locally_refuses_an_option_like_branch(repo, settings):
    with pytest.raises(gitops.GitError, match="refusing"):
        gitops.merge_locally(settings, "--output=x")
    assert not (repo / "x").exists()
