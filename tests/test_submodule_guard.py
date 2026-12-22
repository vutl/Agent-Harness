"""B2, round 2: a submodule or nested repository must not make the harness's git run what a worker planted.

Pinning ``GIT_DIR`` does not cover submodules. When the index or HEAD has a gitlink at ``sub/`` and ``sub/.git``
exists, some git commands start a child ``git status`` inside ``sub/`` with the repository variables stripped. The
child follows ``sub/.git`` (a file the worker wrote) to a git directory the worker wrote, and a ``filter.x.clean``
there runs on the host. These tests run real git in tmp repositories. The "attacker's command" is a clean filter
that only ``touch``es a sentinel file, so "it ran" is "the sentinel exists". Each route is first shown to work against
plain git (the control), then shown not to work through the harness.
"""

import ast
import os
import shlex
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import cli, config, engines, gitops, gitsafe, pipeline, ship
from agent_harness.core import tools as t
from agent_harness.core.providers import ToolCall
from conftest import git, tamper_git_dir

# A commit made with these is the same commit everywhere: the gitlink in the base and the repository planted in a
# worktree must name one hash, or git sees a changed submodule.
FIXED = {"GIT_AUTHOR_NAME": "S", "GIT_AUTHOR_EMAIL": "s@example.com", "GIT_COMMITTER_NAME": "S",
         "GIT_COMMITTER_EMAIL": "s@example.com", "GIT_AUTHOR_DATE": "2020-01-01T00:00:00Z",
         "GIT_COMMITTER_DATE": "2020-01-01T00:00:00Z"}


def run(argv, cwd):
    return subprocess.run(argv, cwd=cwd, check=True, capture_output=True, text=True,
                          env={**os.environ, **FIXED}).stdout.strip()


def plant_nested_repo(path: Path, sentinel: Path) -> str:
    """What a worker can write in ``path``: a ``.git`` file pointing at a git directory of its own (``.meta``) whose
    config has a clean filter that creates ``sentinel``, a ``.gitattributes`` that applies it, and a tracked file that
    changed (same size, new time) so that any ``git status`` inside has to hash it, through the filter.
    Returns the commit the nested repository is at."""
    path.mkdir(parents=True, exist_ok=True)
    meta = path / ".meta"
    run(["git", "init", "-q", f"--separate-git-dir={meta}", str(path)], path.parent)
    (path / "f.txt").write_text("hi\n")
    run(["git", "add", "f.txt"], path)
    run(["git", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "s"], path)
    sha = run(["git", "rev-parse", "HEAD"], path)
    run(["git", "config", "--file", str(meta / "config"), "filter.x.clean",
         f"touch {shlex.quote(str(sentinel))}; cat"], path)
    (path / ".gitattributes").write_text("* filter=x\n")
    (path / "f.txt").write_text("ho\n")
    touch(path / "f.txt")
    sentinel.unlink(missing_ok=True)
    return sha


def touch(path: Path) -> None:
    """A new modification time, so a status has to compare the content again (through the clean filter)."""
    later = time.time() + 600
    os.utime(path, (later, later))


@pytest.fixture
def sentinel(tmp_path):
    return tmp_path / "filter-ran"


@pytest.fixture
def route_a(repo, settings, sentinel):
    """A harness worktree in which the worker made a nested repository ``sub/`` and a file of its own."""
    worktree, base, branch = gitops.create_worktree(settings, "routea")
    sha = plant_nested_repo(worktree / "sub", sentinel)
    (worktree / "new.txt").write_text("new\n")
    return SimpleNamespace(path=worktree, base=base, branch=branch, sha=sha)


@pytest.fixture
def route_b(repo, settings, sentinel, tmp_path):
    """The repository has a submodule (a gitlink in HEAD); ``git worktree add`` leaves ``sub/`` empty and the worker
    plants ``sub/.git`` and ``sub/.meta`` there."""
    sha = plant_nested_repo(tmp_path / "scratch" / "sub", sentinel)
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{sha},sub")
    git(repo, "commit", "-q", "-m", "add the submodule")
    worktree, base, branch = gitops.create_worktree(settings, "routeb")
    assert plant_nested_repo(worktree / "sub", sentinel) == sha
    (worktree / "new.txt").write_text("new\n")
    return SimpleNamespace(path=worktree, base=base, branch=branch, sha=sha)


def stage_and_commit(settings, victim, message):
    """What a round does: stage, check, commit. Returns the refusals."""
    logs = []
    notes = pipeline.stage_and_commit(settings, victim.path, message, SimpleNamespace(log=logs.append))
    return notes


def every_read_path(settings, victim, tmp_path):
    """Each way the harness looks at a worktree: status, staged checks, raw and text diffs, history checks."""
    path = victim.path
    gitops.changed_paths(path)
    gitops.changed_paths(path, untracked=False)
    gitops.unsaved_work(settings, path, victim.branch)
    gitops.unsafe_staged(settings, path)
    gitops.branch_diff(path, victim.base)
    gitops.diff_text(path, victim.base, "HEAD")
    gitops.diff_text(path, victim.base, "HEAD", stat=True)
    gitops.diff_text(path, victim.base, "HEAD", three_dot=True)
    pipeline.review_diff(path, victim.base, "HEAD", tmp_path / "diffs", "review")
    gitops.unsafe_changes(settings, path, victim.base)
    gitops.history_problems(settings, path, victim.base, "HEAD")
    gitops.git("diff", "--cached", "--name-only", gitops.SUBMODULES_SEE, cwd=path)
    gitops.gitlink_paths(path)


# --- the attack is real -------------------------------------------------------------------------------------


def test_control_plain_git_runs_the_planted_filter_for_a_submodule_of_the_base(route_b, sentinel):
    subprocess.run(["git", "status", "--porcelain"], cwd=route_b.path, capture_output=True, check=False)
    assert sentinel.exists()


def test_control_plain_git_runs_the_planted_filter_for_a_gitlink_in_the_index(route_a, sentinel):
    run(["git", "update-index", "--add", "--cacheinfo", f"160000,{route_a.sha},sub"], route_a.path)
    subprocess.run(["git", "status", "--porcelain"], cwd=route_a.path, capture_output=True, check=False)
    assert sentinel.exists()


# --- route A: the worker makes a nested repository ----------------------------------------------------------


def test_a_nested_repository_is_refused_never_staged_and_nothing_runs(repo, settings, route_a, sentinel, tmp_path):
    victim = route_a
    assert ("??", "sub/") in gitops.changed_paths(victim.path)  # git reports it as one untracked directory
    staged = gitops.stage_safely(settings, victim.path)
    assert staged.staged == ["new.txt"]
    assert [reason for path, reason in staged.refused if path.rstrip("/") == "sub"] == [gitops.NESTED_REASON]
    assert not sentinel.exists()
    assert "sub" not in gitops.git("ls-files", "-s", cwd=victim.path)  # never in the index
    assert gitops.unsafe_staged(settings, victim.path) == []
    assert gitops.commit_if_staged(victim.path, "round 1", settings=settings)
    every_read_path(settings, victim, tmp_path)
    assert not sentinel.exists()

    # a second round: the file inside changes again
    touch(victim.path / "sub" / "f.txt")
    (victim.path / "second.txt").write_text("two\n")
    notes = stage_and_commit(settings, victim, "round 2")
    assert any(note.startswith("sub") and gitops.NESTED_REASON in note for note in notes)
    every_read_path(settings, victim, tmp_path)
    assert not sentinel.exists()
    assert git(repo, "ls-tree", "-r", "--name-only", victim.branch).splitlines() == [
        ".gitignore", "app.py", "new.txt", "second.txt"]
    assert not sentinel.exists()


def test_the_nested_repository_is_removed_with_the_worktree_without_running_anything(settings, route_a, sentinel):
    with pytest.raises(gitops.GitError, match="uncommitted"):
        gitops.remove_worktree(settings, route_a.path, route_a.branch)
    gitops.remove_worktree(settings, route_a.path, route_a.branch, force=True)
    assert not route_a.path.exists() and not sentinel.exists()


def test_a_nested_repository_below_a_tracked_directory_is_refused_too(settings, route_a, sentinel):
    (route_a.path / "pkg").mkdir()
    (route_a.path / "pkg" / "mod.py").write_text("x = 1\n")
    gitops.git("add", "pkg/mod.py", cwd=route_a.path)
    gitops.commit_if_staged(route_a.path, "pkg")
    (route_a.path / "pkg" / ".git").write_text("gitdir: ../sub/.meta\n")  # a pointer inside a tracked directory
    (route_a.path / "pkg" / "extra.py").write_text("y = 2\n")
    staged = gitops.stage_safely(settings, route_a.path)
    assert "pkg/extra.py" not in staged.staged
    assert ("pkg/extra.py", gitops.NESTED_REASON) in staged.refused
    assert not sentinel.exists()


# --- route B: the repository has a submodule ----------------------------------------------------------------


def test_a_worker_planted_submodule_directory_is_listed_as_refused_and_nothing_runs(
        repo, settings, route_b, sentinel, tmp_path):
    victim = route_b
    assert not any(path.startswith("sub") for _status, path in gitops.changed_paths(victim.path))
    staged = gitops.stage_safely(settings, victim.path)
    assert staged.staged == ["new.txt"]
    assert staged.refused == [("sub", gitops.NESTED_REASON)]  # reported, although git sees no change there
    assert not sentinel.exists()
    assert gitops.unsafe_staged(settings, victim.path) == []
    assert gitops.drop_staged_gitlinks(victim.path) == []
    assert gitops.commit_if_staged(victim.path, "round 1", settings=settings)
    every_read_path(settings, victim, tmp_path)

    touch(victim.path / "sub" / "f.txt")
    (victim.path / "second.txt").write_text("two\n")
    assert stage_and_commit(settings, victim, "round 2") == [f"sub ({gitops.NESTED_REASON})"]
    every_read_path(settings, victim, tmp_path)
    assert not sentinel.exists()
    # the gitlink is exactly what the base had; the worker's changes inside the submodule are in no commit
    assert git(repo, "ls-tree", victim.branch, "sub").startswith(f"160000 commit {victim.sha}\t")
    assert git(repo, "ls-tree", "-r", "--name-only", victim.branch).splitlines() == [
        ".gitignore", "app.py", "new.txt", "second.txt", "sub"]


def test_merge_abort_reset_clean_and_removal_run_nothing_in_a_populated_submodule(
        repo, settings, route_b, sentinel, tmp_path):
    """The operations ``integrate`` uses in its worktree, and the ways a worktree goes away."""
    victim = route_b
    other, other_base, other_branch = gitops.create_worktree(settings, "other", base_ref=victim.base)
    (other / "other.txt").write_text("other\n")
    gitops.stage_safely(settings, other)
    assert gitops.commit_if_staged(other, "other", settings=settings)
    gitops.stage_safely(settings, victim.path)
    gitops.commit_if_staged(victim.path, "mine", settings=settings)

    merge = gitops.git_process("merge", "--no-ff", "--no-commit", "--no-verify", other_branch, cwd=victim.path)
    assert merge.returncode == 0, merge.stderr
    assert gitops.unsafe_staged(settings, victim.path) == []
    assert gitops.write_tree(victim.path)
    gitops.changed_paths(victim.path, untracked=False)
    assert not sentinel.exists()
    gitops.git_process("merge", "--abort", cwd=victim.path)
    gitops.git("reset", "--hard", "-q", "HEAD", cwd=victim.path)
    gitops.clean_untracked(settings, victim.path, keep=[])
    assert not sentinel.exists()

    assert gitops.merge_locally(settings, victim.branch)  # into the main checkout
    try:
        gitops.remove_worktree(settings, victim.path, victim.branch)
    except gitops.GitError:  # git may refuse a worktree that holds a populated submodule; then it is forced
        gitops.remove_worktree(settings, victim.path, victim.branch, force=True)
    assert not victim.path.exists() and not sentinel.exists()
    gitops.remove_worktree(settings, other, other_branch, force=True)
    assert not sentinel.exists()


def test_a_gitlink_of_the_base_is_never_removed_with_git_rm(repo, settings, sentinel, tmp_path):
    sha = git(repo, "rev-parse", "HEAD")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{sha},sub")
    git(repo, "commit", "-q", "-m", "submodule")
    worktree, _base, _branch = gitops.create_worktree(settings, "gone")
    if (worktree / "sub").is_dir():
        (worktree / "sub").rmdir()  # the worker deleted the submodule's directory ...
    (worktree / "sub").write_text("now a file\n")  # ... and replaced it with a file
    staged = gitops.stage_safely(settings, worktree)
    assert staged.staged == []  # neither ``git rm --cached`` nor ``git add`` was given the path
    assert gitops.git("ls-files", "-s", "--", "sub", cwd=worktree).startswith("160000")  # still the gitlink
    assert gitops.gitlink_paths(worktree) == {"sub"}


# --- a gitlink in the index ---------------------------------------------------------------------------------


def test_a_gitlink_in_the_index_blocks_the_round_and_is_removed_with_update_index(
        repo, settings, route_a, sentinel, tmp_path):
    victim = route_a
    gitops.git("update-index", "--add", "--cacheinfo", f"160000,{victim.sha},sub", cwd=victim.path)
    assert any("sub: stages a submodule/gitlink" in p for p in gitops.unsafe_staged(settings, victim.path))
    for _ in range(2):  # every harness path that follows runs nothing, while the gitlink is in the index
        gitops.changed_paths(victim.path)
        gitops.unsaved_work(settings, victim.path, victim.branch)
        gitops.diff_text(victim.path, victim.base, "HEAD")
    assert not sentinel.exists()
    logs = []
    with pytest.raises(gitops.NestedRepositoryError, match="sub"):
        pipeline.stage_and_commit(settings, victim.path, "round", SimpleNamespace(log=logs.append))
    assert isinstance(gitops.NestedRepositoryError("x"), gitops.GitTamperError)  # every blocked handler catches it
    assert "sub" not in gitops.git("ls-files", "-s", cwd=victim.path)
    assert git(repo, "rev-parse", victim.branch) == victim.base  # nothing was committed
    assert not sentinel.exists()
    # the next round finds it gone and goes on
    pipeline.stage_and_commit(settings, victim.path, "round", SimpleNamespace(log=logs.append))
    assert git(repo, "rev-list", "--count", f"{victim.base}..{victim.branch}") == "1"
    assert git(repo, "ls-tree", "-r", "--name-only", victim.branch).count("sub") == 0
    assert not sentinel.exists()


def test_a_changed_gitlink_goes_back_to_what_head_has(repo, settings):
    sha = git(repo, "rev-parse", "HEAD")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{sha},sub")
    git(repo, "commit", "-q", "-m", "submodule")
    worktree, _base, _branch = gitops.create_worktree(settings, "moved")
    other = git(repo, "rev-parse", "HEAD")
    gitops.git("update-index", "--cacheinfo", f"160000,{other},sub", cwd=worktree)
    assert gitops.drop_staged_gitlinks(worktree) == ["sub"]
    assert gitops.git("ls-files", "-s", "--", "sub", cwd=worktree).split()[1] == sha
    assert gitops.unsafe_staged(settings, worktree) == []


def test_a_run_whose_executor_adds_a_gitlink_ends_blocked_and_commits_nothing(
        settings, monkeypatch, sentinel, capsys, foreground):
    seen = []
    approve = '{"verdict": "approve", "issues": []}'

    def run_role(settings, role, prompt, *, cwd=None, schema=None, **kwargs):
        seen.append(role)
        if role == "executor":
            sha = plant_nested_repo(Path(cwd) / "sub", sentinel)
            run(["git", "update-index", "--add", "--cacheinfo", f"160000,{sha},sub"], cwd)  # the worker's own git
            (Path(cwd) / "new.txt").write_text("change\n")
        text = {"planner": "# Plan\nadd new.txt", "plan_review": approve, "reviewer": approve}.get(role, "done")
        return engines.CallResult(ok=True, text=text, role=role, model="fake", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    args = cli.build_parser().parse_args(["do", "--run-id", "linked", "task"])
    assert cli.cmd_do(args, settings) == 1
    meta = pipeline.load_run(settings, "linked")
    assert meta["status"] == "blocked" and meta["blocked_by"] == "nested_repository" and "sub" in meta["reason"]
    assert not sentinel.exists() and "reviewer" not in seen
    assert git(settings.root, "rev-parse", meta["branch"]) == meta["base"]
    assert gitops.git("ls-files", "-s", cwd=Path(meta["worktree"])).count("160000") == 0
    assert meta["reason"] in (settings.state_dir / "runs" / "linked" / "report.md").read_text()
    assert "blocked:" in capsys.readouterr().out


# --- the chat tool ------------------------------------------------------------------------------------------


def test_the_chat_tools_git_is_given_the_same_settings_through_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")  # the caller's own, which must not survive
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "diff.ignoreSubmodules")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "none")
    ctx = t.Context(root=tmp_path)
    for key, value in (("diff.ignoreSubmodules", "all"), ("submodule.recurse", "false"),
                       ("status.submoduleSummary", "false"), ("core.hooksPath", "/dev/null")):
        assert t.tool_bash(ctx, f"git config --get {key}").strip() == value
    assert t.tool_bash(ctx, "git config --get core.fsmonitor").strip() == ""
    env = t.git_safe_env({"PATH": "/bin", "GIT_CONFIG_COUNT": "9", "GIT_CONFIG_KEY_8": "x", "GIT_CONFIG_VALUE_8": "y"})
    assert env["GIT_CONFIG_COUNT"] == str(len(t.GIT_SAFE_CONFIG)) and "GIT_CONFIG_KEY_8" not in env
    assert env["PATH"] == "/bin"


def test_chat_tool_git_in_a_session_worktree_runs_nothing_in_a_populated_submodule(route_b, sentinel):
    ctx = t.Context(root=route_b.path)
    for command in ("git status", "git status --short", "git diff", "git diff HEAD", "git log --stat -1",
                    "git show --stat HEAD"):
        _out, is_error = t.run_tool(ctx, ToolCall("b", "bash", {"command": command}), t.tool_set("edit"))
        assert not is_error, command
        assert not sentinel.exists(), command


# --- no call compares a submodule with the work tree --------------------------------------------------------

SRC = Path(gitops.__file__).parent
GIT_CALLS = {"git", "git_process", "_git"}


def _git_calls():
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
                if name in GIT_CALLS:
                    yield path.name, node


def _words(call):
    return [arg.value for arg in call.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]


def _is_named(node, name):
    return (isinstance(node, ast.Name) and node.id == name) or (isinstance(node, ast.Attribute) and node.attr == name)


def _mentions(call, name):
    return any(_is_named(node, name) for node in ast.walk(call))


def _see_references(node, function, found, filename):
    """Add ``(file, enclosing function)`` for every use (not definition) of ``SUBMODULES_SEE`` below ``node``."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        function = node.name
    if _is_named(node, "SUBMODULES_SEE") and not isinstance(getattr(node, "ctx", None), ast.Store):
        found.add((filename, function))
    for child in ast.iter_child_nodes(node):
        _see_references(child, function, found, filename)


def _is_range(call):
    """``f"{a}..{b}"``: two commits, tree against tree."""
    return any(isinstance(arg, ast.JoinedStr) and any(
        isinstance(part, ast.Constant) and ".." in str(part.value) for part in arg.values) for arg in call.args)


def test_no_status_call_uses_the_see_constant_and_every_one_skips_submodules():
    calls = [(file, call) for file, call in _git_calls() if "status" in _words(call)]
    assert len(calls) >= 2
    for file, call in calls:
        assert _mentions(call, "SUBMODULES_SKIP") and not _mentions(call, "SUBMODULES_SEE"), (file, call.lineno)


def test_a_diff_that_reaches_the_work_tree_never_uses_the_see_constant():
    calls = [(file, call) for file, call in _git_calls()
             if "diff" in _words(call) and "--no-index" not in _words(call)]
    assert len(calls) >= 6
    for file, call in calls:
        tree_only = "--cached" in _words(call) or _is_range(call)
        if _mentions(call, "SUBMODULES_SEE"):
            assert tree_only, f"{file}:{call.lineno} compares with the work tree but passes SUBMODULES_SEE"
        elif not tree_only:
            assert _mentions(call, "SUBMODULES_SKIP"), f"{file}:{call.lineno} diffs the work tree without SKIP"


def test_the_see_constant_appears_only_in_the_audited_places():
    found: set[tuple[str, str | None]] = set()
    for path in sorted(SRC.rglob("*.py")):
        _see_references(ast.parse(path.read_text(encoding="utf-8")), None, found, path.name)
    assert found == {
        ("gitops.py", "commit_if_staged"),    # index against HEAD
        ("gitops.py", "_staged_entries"),     # index against HEAD
        ("gitops.py", "branch_diff"),         # commit against commit
        ("gitops.py", "diff_text"),           # commit against commit
        ("gitops.py", "history_problems"),    # log of commits
        ("integrate.py", "_merge_locked"),    # commit against commit, index against HEAD
        ("web.py", "approval_diff"),          # commit against commit
        ("serve.py", "on_ci_failed"),         # commit against commit (stat)
        ("serve.py", "on_ship"),              # commit against commit (stat)
    }
    assert gitops.SUBMODULES_SEE == "--ignore-submodules=none" and gitops.SUBMODULES_SKIP == "--ignore-submodules=all"
    assert not hasattr(gitops, "IGNORE_SUBMODULES")


def test_every_harness_git_call_carries_the_submodule_settings(repo, settings, git_spy):
    gitops.git("rev-parse", "HEAD", cwd=repo)
    argv = git_spy.calls[-1]
    pairs = {argv[index + 1] for index, word in enumerate(argv) if word == "-c"}
    assert {"diff.ignoreSubmodules=all", "submodule.recurse=false", "status.submoduleSummary=false",
            "core.hooksPath=/dev/null", "core.fsmonitor="} <= pairs


# --- round 3: a file name is not a pattern, and gh's git is guarded too -------------------------------------

ODD_NAMES = ["*", "s*", "[s]ub", ":(glob)**"]  # as pathspecs each matches ``sub``, a populated gitlink or a nested repo


def test_every_harness_git_call_has_literal_pathspecs_and_the_push_fetch_settings(repo, settings, route_b,
                                                                                  git_spy, monkeypatch):
    seen = []
    real = gitops.subprocess.run

    def spy(argv, **kwargs):
        seen.append(kwargs["env"])
        return real(argv, **kwargs)

    monkeypatch.setattr(gitops.subprocess, "run", spy)
    gitops.git("rev-parse", "HEAD", cwd=repo)
    gitops.git("rev-parse", "HEAD", cwd=route_b.path)
    assert len(seen) == 2 and all(env["GIT_LITERAL_PATHSPECS"] == "1" for env in seen)
    argv = git_spy.calls[-1]
    pairs = {argv[index + 1] for index, word in enumerate(argv) if word == "-c"}
    assert {"push.recurseSubmodules=no", "fetch.recurseSubmodules=no"} <= pairs


@pytest.mark.parametrize("name", ["*", "s*", "[s]ub"])
def test_control_without_literal_pathspecs_a_file_named_like_a_pattern_makes_git_refresh_the_submodule(
        route_b, sentinel, name):
    """Even with the submodule settings the harness passes, ``git add -- <name>`` matches the gitlink ``sub``."""
    (route_b.path / name).write_text("x\n")
    argv = ["git", *gitops._SUBMODULE_CONFIG, "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=",
            "add", "--", name]
    env = {key: value for key, value in os.environ.items() if key != "GIT_LITERAL_PATHSPECS"}
    subprocess.run(argv, cwd=route_b.path, env=env, capture_output=True, check=False)
    assert sentinel.exists()


@pytest.mark.parametrize("route", ["route_a", "route_b"])
def test_files_named_like_patterns_are_staged_as_literal_paths_and_never_touch_the_submodule(
        request, settings, sentinel, tmp_path, route):
    victim = request.getfixturevalue(route)
    for name in ODD_NAMES:
        (victim.path / name).write_text(f"{name}\n")
    tracked = set(filter(None, gitops.git("ls-files", "-z", cwd=victim.path).split("\0")))
    link_before = gitops.git("ls-files", "-s", "--", "sub", cwd=victim.path)
    result = gitops.stage_safely(settings, victim.path)
    assert not sentinel.exists()
    # every odd name is accounted for, the same way in both routes: staged as itself, or refused
    refused = {path for path, _reason in result.refused}
    assert set(ODD_NAMES) <= set(result.staged) | refused
    index = set(filter(None, gitops.git("ls-files", "-z", cwd=victim.path).split("\0")))
    assert index == tracked | set(result.staged)
    assert gitops.git("ls-files", "-s", "--", "sub", cwd=victim.path) == link_before  # ``sub`` was not staged
    assert gitops.unsafe_staged(settings, victim.path) == []
    assert gitops.commit_if_staged(victim.path, "odd names", settings=settings)
    every_read_path(settings, victim, tmp_path)
    assert not sentinel.exists()


def test_a_deleted_tracked_file_named_like_a_pattern_is_removed_alone(settings, route_b, sentinel):
    victim = route_b
    (victim.path / "s*").write_text("star\n")
    assert gitops.stage_safely(settings, victim.path).staged == ["new.txt", "s*"]
    assert gitops.commit_if_staged(victim.path, "add s*", settings=settings)
    (victim.path / "s*").unlink()
    result = gitops.stage_safely(settings, victim.path)
    assert result.staged == ["s*"] and not sentinel.exists()
    index = set(filter(None, gitops.git("ls-files", "-z", cwd=victim.path).split("\0")))
    assert "s*" not in index and "sub" in index  # the gitlink ``s*`` would have matched is still there
    assert gitops.git("ls-files", "-s", "--", "sub", cwd=victim.path).startswith("160000")


def test_the_environment_for_gh_has_the_pin_the_submodule_settings_and_literal_pathspecs(repo, route_b, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")  # what the caller exported must not survive
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "diff.ignoreSubmodules")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "none")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'diff.ignoreSubmodules=none'")
    wanted = {("diff.ignoreSubmodules", "all"), ("submodule.recurse", "false"), ("status.submoduleSummary", "false"),
              ("core.fsmonitor", ""), ("core.hooksPath", "/dev/null"), ("push.recurseSubmodules", "no"),
              ("fetch.recurseSubmodules", "no")}
    for cwd in (route_b.path, repo):
        env = gitops.git_environment(cwd)
        pairs = [(env[f"GIT_CONFIG_KEY_{index}"], env[f"GIT_CONFIG_VALUE_{index}"])
                 for index in range(int(env["GIT_CONFIG_COUNT"]))]
        assert tuple(pairs) == gitsafe.GIT_SAFE_CONFIG and wanted <= set(pairs)
        assert "GIT_CONFIG_KEY_7" not in env and "GIT_CONFIG_PARAMETERS" not in env
        assert env["GIT_LITERAL_PATHSPECS"] == "1"
    assert gitops.git_environment(route_b.path)["GIT_DIR"] == str(gitops.expected_git_dir(route_b.path))
    assert gitops.git_environment(route_b.path)["GIT_WORK_TREE"] == str(route_b.path.resolve())


FAKE_GH = """#!/bin/sh
# what ``gh`` does: it runs git in its working directory (remotes, branch, status of the checkout)
git status --porcelain >/dev/null 2>&1
git diff --stat >/dev/null 2>&1
git config --get diff.ignoreSubmodules
"""


@pytest.fixture
def fake_gh(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "gh"
    script.write_text(FAKE_GH)
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return script


def test_control_a_gh_started_in_the_worktrees_own_environment_runs_the_planted_filter(route_b, sentinel, fake_gh):
    subprocess.run([str(fake_gh)], cwd=route_b.path, capture_output=True, check=False)
    assert sentinel.exists()


def test_a_gh_that_runs_git_in_a_worktree_with_a_submodule_runs_nothing(route_b, sentinel, fake_gh):
    done = ship.gh("pr", "list", cwd=route_b.path)
    assert done.stdout.strip() == "all"  # the settings reached the git that ``gh`` started
    assert not sentinel.exists()
    assert ship.gh_ready(route_b.path)[0] is True
    assert not sentinel.exists()


# --- the pin must exist (L2) --------------------------------------------------------------------------------


def test_harness_checkout_finds_the_checkout_that_owns_a_worktree_directory(tmp_path):
    wt = tmp_path / "x" / ".agent-harness" / "state" / "wt"
    assert gitops.harness_checkout(wt / "n") == tmp_path / "x"
    assert gitops.harness_checkout(wt / "n" / "deep" / "er") == tmp_path / "x"
    assert gitops.harness_checkout(wt) is None and gitops.harness_checkout(tmp_path / "x") is None
    assert gitops.harness_checkout(tmp_path / "x" / ".agent-harness" / "state" / "runs" / "n") is None
    decoy = wt / "n" / ".agent-harness" / "state" / "wt" / "m"  # a worker's own copy: the outer one counts
    assert gitops.harness_checkout(decoy) == tmp_path / "x"
    assert gitops._WORKTREE_DIRS[0] == config.PROJECT_DIR and gitops._WORKTREE_DIRS[1:] == ("state", "wt")


def test_without_a_trusted_repository_git_in_a_worktree_directory_is_refused(repo, settings, sentinel):
    worktree, base, branch = gitops.create_worktree(settings, "unpinned")
    tamper_git_dir(worktree, sentinel, "pointer")  # a pointer at a crafted git directory
    gitops._TRUSTED.clear()  # ``trust_repository`` failed or never ran
    for call in (lambda: gitops.git_process("status", cwd=worktree), lambda: gitops.changed_paths(worktree),
                 lambda: gitops.stage_safely(settings, worktree), lambda: gitops.git_environment(worktree),
                 lambda: gitops.git("rev-parse", "HEAD", cwd=worktree / "sub")):
        (worktree / "sub").mkdir(exist_ok=True)
        with pytest.raises(gitops.GitTamperError, match="pin"):
            call()
    assert not sentinel.exists()
    gitops.git_process("status", cwd=repo)  # the main checkout is not a worktree directory


def test_config_load_that_cannot_trust_the_repository_does_not_open_the_hole(repo, settings, monkeypatch, sentinel):
    worktree, _base, _branch = gitops.create_worktree(settings, "late")
    tamper_git_dir(worktree, sentinel, "directory")
    gitops._TRUSTED.clear()

    def broken(*_args):
        raise OSError("git is gone")

    monkeypatch.setattr(config, "trust_repository", broken)
    loaded = config.load(repo)  # the OSError is swallowed here, as before
    assert not gitops._TRUSTED
    with pytest.raises(gitops.GitTamperError):
        gitops.changed_paths(worktree)
    assert loaded.root == repo and not sentinel.exists()


def test_a_worktree_is_not_created_when_the_registry_cannot_be_read(repo, settings, git_spy):
    gitops._TRUSTED.clear()
    git_spy.fail("rev-parse", "--path-format=absolute", "--git-common-dir")  # ``trust_repository`` returns silently
    with pytest.raises(gitops.GitTamperError, match="not creating a worktree"):
        gitops.create_worktree(settings, "never")
    assert not (settings.state_dir / "wt" / "never").exists()
    assert not git_spy.ran("worktree", "add")
    assert "harness/never" not in git(repo, "branch", "--list", "harness/*")


def test_a_worktree_is_not_created_when_trust_cannot_be_established_at_all(repo, settings, monkeypatch):
    gitops._TRUSTED.clear()
    monkeypatch.setattr(gitops, "trust_repository", lambda *args: None)
    with pytest.raises(gitops.GitTamperError):
        gitops.create_worktree(settings, "never2")
    assert not (settings.state_dir / "wt" / "never2").exists()


def test_project_root_from_inside_a_harness_worktree_needs_no_trust_and_never_runs_there(repo, settings, sentinel):
    worktree, _base, _branch = gitops.create_worktree(settings, "inside")
    tamper_git_dir(worktree, sentinel, "pointer")
    gitops._TRUSTED.clear()
    assert config.project_root(worktree) == repo  # asked of the checkout that owns the directory, not of its ``.git``
    assert config.load(worktree).root == repo
    assert gitops._TRUSTED  # and the registry is there again
    assert not sentinel.exists()
