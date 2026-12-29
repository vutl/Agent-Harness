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
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import cli, config, engines, gitops, gitsafe, pipeline, ship
from agent_harness.core import tools as t
from agent_harness.core.providers import ToolCall
from conftest import TAMPER_MODES, git, tamper_git_dir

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


def test_a_worker_planted_submodule_directory_blocks_the_round_and_nothing_runs(
        repo, settings, route_b, sentinel, tmp_path):
    victim = route_b
    assert not any(path.startswith("sub") for _status, path in gitops.changed_paths(victim.path))
    assert gitops.populated_gitlinks(victim.path) == ["sub"]
    # Round 4: a populated gitlink is no longer only refused. The planted ``.git`` is removed and the run is blocked
    # before anything is staged.
    with pytest.raises(gitops.NestedRepositoryError, match="sub"):
        gitops.stage_safely(settings, victim.path)
    assert not os.path.lexists(victim.path / "sub" / ".git") and gitops.populated_gitlinks(victim.path) == []
    assert gitops.git("diff", "--cached", "--name-only", cwd=victim.path) == ""  # nothing was staged
    assert not sentinel.exists()
    # the next round goes on from there: the gitlink is what the base had, and nothing is refused any more
    staged = gitops.stage_safely(settings, victim.path)
    assert staged.staged == ["new.txt"] and staged.refused == []
    assert not sentinel.exists()
    assert gitops.unsafe_staged(settings, victim.path) == []
    assert gitops.drop_staged_gitlinks(victim.path) == []
    assert gitops.commit_if_staged(victim.path, "round 1", settings=settings)
    every_read_path(settings, victim, tmp_path)

    touch(victim.path / "sub" / "f.txt")
    (victim.path / "second.txt").write_text("two\n")
    assert stage_and_commit(settings, victim, "round 2") == []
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
    # not ``stage_safely``: it would end the run on the populated gitlink (round 4). These are the operations a git
    # that is not the harness's staging runs there, so the one file is added by hand, exactly as ``stage_safely`` did.
    gitops.git("add", "--", "new.txt", cwd=victim.path)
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
    assert not os.path.lexists(victim.path / "sub" / ".git")  # round 4: the planted ``.git`` is removed as well
    # With that ``.git`` gone, ``sub/`` is an ordinary directory of untracked files, and a later round would stage them
    # (the dropped gitlink is in neither the index nor HEAD any more). The test clears it so that the next round is
    # about ``new.txt`` alone, as it was before round 4, when ``sub/`` stayed a refused nested repository.
    shutil.rmtree(victim.path / "sub")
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


@pytest.mark.outside_sandbox("a temporary directory that is in no checkout")
def test_the_chat_tools_git_is_given_the_same_settings_through_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")  # the caller's own, which must not survive
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "diff.ignoreSubmodules")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "none")
    ctx = t.Context(root=tmp_path)
    for key, value in (("diff.ignoreSubmodules", "all"), ("submodule.recurse", "false"),
                       ("status.submoduleSummary", "false"), ("core.hooksPath", "/dev/null"),
                       ("safe.bareRepository", "explicit")):
        assert t.tool_bash(ctx, f"git config --get {key}").strip() == value
    assert t.tool_bash(ctx, "git config --get core.fsmonitor").strip() == ""
    env = t.git_safe_env({"PATH": "/bin", "GIT_CONFIG_COUNT": "9", "GIT_CONFIG_KEY_8": "x", "GIT_CONFIG_VALUE_8": "y"})
    assert env["GIT_CONFIG_COUNT"] == str(len(t.GIT_SAFE_CONFIG)) and "GIT_CONFIG_KEY_8" not in env
    assert env["PATH"] == "/bin"


CHAT_GIT = ("git status", "git status --short", "git diff", "git diff HEAD", "git log --stat -1",
            "git show --stat HEAD")


def test_chat_tool_git_in_a_session_worktree_runs_nothing_in_a_populated_submodule(route_b, sentinel):
    """Round 4: with a populated gitlink the shell is not started at all (an error result), whatever ``.gitmodules``
    says; once the planted ``.git`` is gone the same commands run, pinned, and still run nothing."""
    write_gitmodules(route_b.path)
    ctx = t.Context(root=route_b.path)
    for command in CHAT_GIT + ("ls",):  # ``ls`` is allowed by the policy too: nothing runs, not even that
        out, is_error = t.run_tool(ctx, ToolCall("b", "bash", {"command": command}), t.tool_set("edit"))
        assert is_error and "populated" in out and "app.py" not in out, command
        assert not sentinel.exists(), command
    with pytest.raises(t.ToolError, match="populated"):
        t.tool_bash(ctx, "touch ran.txt")
    assert not (route_b.path / "ran.txt").exists() and not sentinel.exists()
    (route_b.path / "sub" / ".git").unlink()
    for command in CHAT_GIT:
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
    if route == "route_b":  # round 4: a populated gitlink blocks the round (and loses its ``.git``) before any staging
        with pytest.raises(gitops.NestedRepositoryError):
            gitops.stage_safely(settings, victim.path)
        assert not os.path.lexists(victim.path / "sub" / ".git") and not sentinel.exists()
        assert set(filter(None, gitops.git("ls-files", "-z", cwd=victim.path).split("\0"))) == tracked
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
    with pytest.raises(gitops.NestedRepositoryError):  # round 4: the populated gitlink blocks the first round
        gitops.stage_safely(settings, victim.path)
    assert not os.path.lexists(victim.path / "sub" / ".git") and not sentinel.exists()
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
    (route_b.path / "sub" / ".git").unlink()  # round 4: with a populated gitlink there is no environment at all
    wanted = {("diff.ignoreSubmodules", "all"), ("submodule.recurse", "false"), ("status.submoduleSummary", "false"),
              ("core.fsmonitor", ""), ("core.hooksPath", "/dev/null"), ("push.recurseSubmodules", "no"),
              ("fetch.recurseSubmodules", "no"), ("safe.bareRepository", "explicit")}
    for cwd in (route_b.path, repo):
        env = gitops.git_environment(cwd)
        pairs = [(env[f"GIT_CONFIG_KEY_{index}"], env[f"GIT_CONFIG_VALUE_{index}"])
                 for index in range(int(env["GIT_CONFIG_COUNT"]))]
        assert tuple(pairs) == gitsafe.GIT_SAFE_CONFIG and wanted <= set(pairs)
        # (was ``GIT_CONFIG_KEY_7``: the list has one more entry now, ``safe.bareRepository``)
        assert f"GIT_CONFIG_KEY_{len(gitsafe.GIT_SAFE_CONFIG)}" not in env and "GIT_CONFIG_PARAMETERS" not in env
        assert env["GIT_LITERAL_PATHSPECS"] == "1"
    assert gitops.git_environment(route_b.path)["GIT_DIR"] == str(gitops.expected_git_dir(route_b.path))
    assert gitops.git_environment(route_b.path)["GIT_WORK_TREE"] == str(route_b.path.resolve())


FAKE_GH = """#!/bin/sh
# what ``gh`` does: it runs git in its working directory (remotes, branch, status of the checkout)
echo started >> "$(dirname "$0")/gh-started"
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
    """Round 4: ``gh`` is not started at all in a worktree with a populated gitlink (its git would follow the planted
    ``.git`` when ``.gitmodules`` says ``ignore = none``); once that ``.git`` is gone it runs, with the settings."""
    write_gitmodules(route_b.path)
    started = fake_gh.parent / "gh-started"
    with pytest.raises(gitops.NestedRepositoryError, match="sub"):
        ship.gh("pr", "list", cwd=route_b.path)
    with pytest.raises(gitops.NestedRepositoryError):
        ship.gh_ready(route_b.path)
    assert not started.exists() and not sentinel.exists()
    (route_b.path / "sub" / ".git").unlink()
    done = ship.gh("pr", "list", cwd=route_b.path)
    assert done.stdout.strip() == "all"  # the settings reached the git that ``gh`` started
    assert started.exists() and not sentinel.exists()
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


# --- round 4: ``.gitmodules`` ``ignore``, a populated gitlink blocks, the chat tool's git is pinned ---------


def write_gitmodules(path: Path) -> None:
    """What decides, per submodule, whether git looks inside it: ``ignore = none`` beats ``diff.ignoreSubmodules``."""
    (path / ".gitmodules").write_text('[submodule "sub"]\n\tpath = sub\n\turl = ./sub\n\tignore = none\n')


@pytest.mark.parametrize("how", ["environment", "dash-c"])
def test_control_gitmodules_ignore_none_beats_the_ignore_submodules_default(route_b, sentinel, how):
    """The attack of round 4: the settings of ``GIT_SAFE_CONFIG`` (through ``GIT_CONFIG_COUNT`` or ``-c``) do not stop
    ``git status`` from looking inside a submodule that ``.gitmodules`` marks ``ignore = none``."""
    write_gitmodules(route_b.path)
    argv, env = ["git"], dict(os.environ)
    if how == "environment":
        env = gitsafe.git_config_env(env)
    else:
        argv += ["-c", "diff.ignoreSubmodules=all"]
    subprocess.run([*argv, "status", "--porcelain"], cwd=route_b.path, env=env, capture_output=True, check=False)
    assert sentinel.exists()


def test_control_the_command_line_option_beats_gitmodules(route_b, sentinel):
    """What the harness's own calls pass: the two forms stay safe next to ``ignore = none``."""
    write_gitmodules(route_b.path)
    for argv in (["status", "--porcelain", gitops.SUBMODULES_SKIP],
                 ["diff", "--cached", "--raw", gitops.SUBMODULES_SEE, "HEAD"]):
        subprocess.run(["git", *argv], cwd=route_b.path, capture_output=True, check=False)
    assert not sentinel.exists()


@pytest.mark.parametrize("mode", ["file", "directory", "symlink"])
def test_stage_and_commit_blocks_on_a_populated_gitlink_and_removes_the_planted_git(
        repo, settings, route_b, sentinel, tmp_path, mode):
    victim = route_b
    write_gitmodules(victim.path)
    dotgit = victim.path / "sub" / ".git"
    keep = tmp_path / "keep"  # what a symlinked ``.git`` points at: it must still be there afterwards
    keep.mkdir()
    (keep / "x.txt").write_text("x\n")
    if mode == "directory":
        dotgit.unlink()
        dotgit.mkdir()
        (dotgit / "config").write_text("[core]\n")
    elif mode == "symlink":
        dotgit.unlink()
        dotgit.symlink_to(keep)
    assert os.path.lexists(dotgit) and gitops.populated_gitlinks(victim.path) == ["sub"]
    logs = []
    with pytest.raises(gitops.NestedRepositoryError, match="sub") as caught:
        pipeline.stage_and_commit(settings, victim.path, "round", SimpleNamespace(log=logs.append))
    assert caught.value.blocked_by == "nested_repository"
    assert not os.path.lexists(dotgit) and gitops.populated_gitlinks(victim.path) == []
    assert (keep / "x.txt").read_text() == "x\n"  # a link is removed as a link, never followed
    assert gitops.git("diff", "--cached", "--name-only", cwd=victim.path) == ""  # nothing was staged
    assert git(repo, "rev-parse", victim.branch) == victim.base  # nothing was committed
    assert not sentinel.exists()


def test_a_symlink_in_place_of_the_gitlink_directory_is_removed_as_a_link(route_b, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / ".git").write_text("gitdir: nowhere\n")
    shutil.rmtree(route_b.path / "sub")
    (route_b.path / "sub").symlink_to(other)
    assert gitops.populated_gitlinks(route_b.path) == ["sub"]
    assert gitops.remove_planted_git(route_b.path, "sub") is True
    assert not os.path.lexists(route_b.path / "sub") and (other / ".git").exists()  # the target is untouched
    assert gitops.populated_gitlinks(route_b.path) == []


def _outside_repo(tmp_path: Path) -> Path:
    """A directory outside every worktree that looks like somebody's repository: it must survive every removal."""
    outside = tmp_path / "outside"
    (outside / ".git" / "objects").mkdir(parents=True)
    (outside / ".git" / "config").write_text("[core]\n")
    return outside


def _untouched(outside: Path) -> bool:
    return (outside / ".git" / "config").read_text() == "[core]\n" and (outside / ".git" / "objects").is_dir()


def _leftovers(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir() if entry.name.startswith(".git.ah-removed-"))


def test_remove_planted_git_removes_a_directory_and_leaves_no_quarantine(tmp_path):
    root = tmp_path / "wt"
    (root / "sub" / ".git" / "refs" / "heads").mkdir(parents=True)
    (root / "sub" / ".git" / "config").write_text("[core]\n")
    (root / "sub" / "keep.txt").write_text("k\n")
    assert gitops.remove_planted_git(root, "sub") is True
    assert not os.path.lexists(root / "sub" / ".git")
    assert _leftovers(root / "sub") == []
    assert (root / "sub" / "keep.txt").read_text() == "k\n"  # only the .git goes


def test_remove_planted_git_removes_a_file(tmp_path):
    root = tmp_path / "wt"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / ".git").write_text("gitdir: /nowhere\n")
    assert gitops.remove_planted_git(root, "sub") is True
    assert not os.path.lexists(root / "sub" / ".git")


def test_remove_planted_git_unlinks_a_symlinked_dotgit_and_keeps_its_target(tmp_path):
    root = tmp_path / "wt"
    (root / "sub").mkdir(parents=True)
    outside = _outside_repo(tmp_path)
    (root / "sub" / ".git").symlink_to(outside / ".git")
    assert gitops.remove_planted_git(root, "sub") is True
    assert not os.path.lexists(root / "sub" / ".git")
    assert _untouched(outside)


def test_remove_planted_git_unlinks_a_symlinked_gitlink_directory_and_keeps_its_target(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    outside = _outside_repo(tmp_path)
    (root / "sub").symlink_to(outside)
    assert gitops.remove_planted_git(root, "sub") is True
    assert not os.path.lexists(root / "sub")
    assert _untouched(outside)


def test_remove_planted_git_unlinks_a_symlinked_parent_of_a_nested_gitlink(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    outside = tmp_path / "outside-parent"
    (outside / "sub" / ".git" / "objects").mkdir(parents=True)
    (outside / "sub" / ".git" / "config").write_text("[core]\n")
    (root / "a").symlink_to(outside)
    assert gitops.remove_planted_git(root, "a/sub") is True
    assert not os.path.lexists(root / "a")
    assert (outside / "sub" / ".git" / "config").read_text() == "[core]\n"
    assert (outside / "sub" / ".git" / "objects").is_dir()


def test_remove_planted_git_finds_nothing_to_remove(tmp_path):
    root = tmp_path / "wt"
    (root / "sub").mkdir(parents=True)
    assert gitops.remove_planted_git(root, "sub") is True  # no .git
    assert gitops.remove_planted_git(root, "missing/deeper") is True  # no such directory


def test_remove_planted_git_swapped_gitlink_directory_never_reaches_the_outside_git(tmp_path, monkeypatch):
    """A process in the worktree swaps the gitlink directory for a symlink right before the removal."""
    root = tmp_path / "wt"
    (root / "sub" / ".git").mkdir(parents=True)
    (root / "sub" / ".git" / "config").write_text("[core]\n")
    outside = _outside_repo(tmp_path)
    real_rename = os.rename
    swapped = []

    def swap_then_rename(src, dst, *args, **kwargs):
        if not swapped:
            swapped.append(True)
            real_rename(root / "sub", root / "moved")
            (root / "sub").symlink_to(outside)
        return real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", swap_then_rename)
    result = gitops.remove_planted_git(root, "sub")
    monkeypatch.undo()
    assert swapped
    assert _untouched(outside)  # whatever the result, the outside .git is exactly as it was
    assert result is True and not os.path.lexists(root / "moved" / ".git")  # the directory that was opened was cleaned


def test_remove_planted_git_swapped_parent_directory_never_reaches_the_outside_git(tmp_path, monkeypatch):
    root = tmp_path / "wt"
    (root / "a" / "sub" / ".git").mkdir(parents=True)
    outside = tmp_path / "outside-parent"
    (outside / "sub" / ".git" / "objects").mkdir(parents=True)
    (outside / "sub" / ".git" / "config").write_text("[core]\n")
    real_rename = os.rename
    swapped = []

    def swap_then_rename(src, dst, *args, **kwargs):
        if not swapped:
            swapped.append(True)
            real_rename(root / "a", root / "moved")
            (root / "a").symlink_to(outside)
        return real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", swap_then_rename)
    gitops.remove_planted_git(root, "a/sub")
    monkeypatch.undo()
    assert swapped
    assert (outside / "sub" / ".git" / "config").read_text() == "[core]\n"
    assert (outside / "sub" / ".git" / "objects").is_dir()


def test_remove_planted_git_refuses_a_directory_where_rmtree_cannot_avoid_symlink_attacks(tmp_path, monkeypatch):
    root = tmp_path / "wt"
    (root / "sub" / ".git").mkdir(parents=True)
    monkeypatch.setattr(shutil.rmtree, "avoids_symlink_attacks", False, raising=False)
    assert gitops.remove_planted_git(root, "sub") is False
    assert (root / "sub" / ".git").is_dir() and _leftovers(root / "sub") == []  # nothing was moved or removed


def test_gitlink_paths_of_a_repository_without_a_commit_lists_the_index(tmp_path):
    repository = tmp_path / "unborn"
    repository.mkdir()
    run(["git", "init", "-q"], repository)
    sha = "1" * 40
    run(["git", "update-index", "--add", "--cacheinfo", f"160000,{sha},sub"], repository)
    assert gitops.gitlink_paths(repository) == {"sub"}


def _snapshot(root: Path) -> list[tuple[str, bool]]:
    """Every path below ``root`` (links not followed) and whether it is a directory (what "touches nothing" means)."""
    return sorted((str(entry.relative_to(root)), entry.is_dir() and not entry.is_symlink())
                  for entry in root.rglob("*"))


def _dotdot_gitlink_repo(tmp_path: Path) -> tuple[Path, Path]:
    """A repository ``outer/wt`` whose HEAD tree has a gitlink named ``..`` (``git mktree`` accepts it), and a
    sentinel git directory ``outer/.git`` outside the work tree: the place ``cwd / ".." / ".git"`` is."""
    outer = tmp_path / "outer"
    work = outer / "wt"
    work.mkdir(parents=True)
    run(["git", "init", "-q", "-b", "main"], work)
    outside = outer / ".git"
    (outside / "objects").mkdir(parents=True)
    (outside / "config").write_text("[core]\n")
    tree = subprocess.run(["git", "mktree", "--missing"], cwd=work, check=True, capture_output=True, text=True,
                          input=f"160000 commit {'1' * 40}\t..\n").stdout.strip()
    commit = run(["git", "commit-tree", tree, "-m", "dotdot"], work)
    run(["git", "update-ref", "refs/heads/main", commit], work)
    return work, outside


def test_a_gitlink_named_dot_dot_is_reported_blocks_the_run_and_leaves_the_outside_git(tmp_path):
    work, outside = _dotdot_gitlink_repo(tmp_path)
    assert gitops.gitlink_paths(work) == {".."}  # git lists it: validating is the callers' job
    assert gitops.populated_gitlinks(work) == [".."]  # fails closed, although it was never looked up
    with pytest.raises(gitops.NestedRepositoryError, match="could NOT be removed"):
        gitops.block_populated_gitlinks(work)
    assert (outside / "config").read_text() == "[core]\n" and (outside / "objects").is_dir()


def test_stage_safely_blocks_on_an_unsafe_gitlink_and_gives_git_no_such_path(settings, tmp_path, monkeypatch):
    work, outside = _dotdot_gitlink_repo(tmp_path)
    (work / "new.txt").write_text("new\n")
    seen: list[tuple[str, ...]] = []
    real = gitops.git_process

    def spy(*args, **kwargs):
        seen.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(gitops, "git_process", spy)
    with pytest.raises(gitops.NestedRepositoryError):
        gitops.stage_safely(settings, work)
    assert not any(".." in call for call in seen)  # no git command was given the path
    assert not any(call[0] in ("add", "rm") for call in seen)  # nothing was staged
    assert (outside / "config").exists()


def test_nested_never_uses_an_unsafe_gitlink_path_on_the_file_system(tmp_path, monkeypatch):
    (tmp_path / "wt").mkdir()
    looked_at: list[str] = []
    real = os.path.lexists
    monkeypatch.setattr(os.path, "lexists", lambda path: looked_at.append(str(path)) or real(path))
    assert gitops._nested(tmp_path / "wt", "plain.txt", "??", {"..", "../x", "/abs", ".GIT"}) is False
    assert looked_at  # the path of the change itself is looked at
    assert not any(".." in path.split(os.sep) or path.startswith("/abs") or ".GIT" in path for path in looked_at)


@pytest.mark.parametrize("path, unsafe", [
    ("sub", False), ("a/b/c", False), ("a.b/.gitmodules", False), ("..", True), ("../x", True), ("a/../b", True),
    ("a/..", True), (".", True), ("./a", True), ("a/.", True), ("/abs", True), ("a//b", True), ("a/", True),
    ("", True), ("a\\b", True), ("a\0b", True), (".git", True), (".GIT", True), ("a/.Git/b", True),
    ("sub/.git", True)])
def test_unsafe_gitlink_path(path, unsafe):
    assert gitops._unsafe_gitlink_path(path) is unsafe


@pytest.mark.parametrize("link", ["../x", "a/../../x", "/abs", "a//b", "./a", ".GIT"])
def test_remove_planted_git_refuses_an_unsafe_path_and_touches_nothing(tmp_path, link):
    root = tmp_path / "wt"
    for directory in ("a/b/.git", "a/.git", ".GIT/.git", "sub/.git"):
        (root / directory).mkdir(parents=True)
    (root / "a" / "b" / ".git" / "config").write_text("[core]\n")
    outside = _outside_repo(tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / ".git").mkdir()
    before = (_snapshot(root), _snapshot(tmp_path))
    assert gitops.remove_planted_git(root, link) is False
    assert gitops.remove_planted_git(root, str(outside)) is False  # an absolute path to a real repository
    assert (_snapshot(root), _snapshot(tmp_path)) == before
    assert _untouched(outside)


def test_gitlink_paths_with_an_unborn_branch_other_than_main_still_lists_the_index(tmp_path):
    repository = tmp_path / "unborn"
    repository.mkdir()
    run(["git", "init", "-q"], repository)
    run(["git", "symbolic-ref", "HEAD", "refs/heads/some/other-branch"], repository)
    run(["git", "update-index", "--add", "--cacheinfo", f"160000,{'2' * 40},sub"], repository)
    assert gitops.gitlink_paths(repository) == {"sub"}


@pytest.mark.parametrize("head", ["3" * 40 + "\n", "not a ref\n"])
def test_gitlink_paths_with_a_corrupt_head_raises_instead_of_listing_the_index(tmp_path, head):
    repository = tmp_path / "corrupt"
    repository.mkdir()
    run(["git", "init", "-q"], repository)
    run(["git", "update-index", "--add", "--cacheinfo", f"160000,{'2' * 40},sub"], repository)
    (repository / ".git" / "HEAD").write_text(head)
    with pytest.raises(gitops.GitError):
        gitops.gitlink_paths(repository)


def test_a_planted_git_that_cannot_be_deleted_is_reported_by_its_quarantine_name(route_b, monkeypatch):
    dotgit = route_b.path / "sub" / ".git"
    dotgit.unlink()
    dotgit.mkdir()
    (dotgit / "config").write_text("[core]\n")

    def busy(*args, **kwargs):
        raise OSError("busy")

    busy.avoids_symlink_attacks = True  # type: ignore[attr-defined]
    monkeypatch.setattr(shutil, "rmtree", busy)
    with pytest.raises(gitops.NestedRepositoryError) as caught:
        gitops.block_populated_gitlinks(route_b.path)
    monkeypatch.undo()
    left = _leftovers(route_b.path / "sub")
    assert len(left) == 1 and not os.path.lexists(dotgit)
    message = str(caught.value)
    assert f"sub/{left[0]}" in message and "moved to" in message and "by hand" in message
    assert "could NOT be removed" not in message


def test_the_environment_for_gh_is_refused_in_a_worktree_with_a_populated_gitlink(repo, route_b):
    write_gitmodules(route_b.path)
    for cwd in (route_b.path, route_b.path / "sub"):
        with pytest.raises(gitops.NestedRepositoryError, match="sub"):
            gitops.git_environment(cwd)
    assert gitops.git_environment(repo)["GIT_LITERAL_PATHSPECS"] == "1"  # the main checkout is no worktree
    (route_b.path / "sub" / ".git").unlink()
    assert gitops.git_environment(route_b.path / "sub")["GIT_WORK_TREE"] == str(route_b.path.resolve())


def test_a_run_whose_executor_plants_a_git_under_a_submodule_of_the_base_ends_blocked(
        repo, settings, monkeypatch, sentinel, capsys, foreground, tmp_path):
    sha = plant_nested_repo(tmp_path / "scratch" / "sub", sentinel)
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{sha},sub")
    git(repo, "commit", "-q", "-m", "add the submodule")
    (repo / "sub").mkdir()  # the main checkout has the (empty) submodule directory, as after a clone
    seen = []
    approve = '{"verdict": "approve", "issues": []}'

    def run_role(settings, role, prompt, *, cwd=None, schema=None, **kwargs):
        seen.append(role)
        if role == "executor":
            assert plant_nested_repo(Path(cwd) / "sub", sentinel) == sha
            write_gitmodules(Path(cwd))
            (Path(cwd) / "new.txt").write_text("change\n")
        text = {"planner": "# Plan\nadd new.txt", "plan_review": approve, "reviewer": approve}.get(role, "done")
        return engines.CallResult(ok=True, text=text, role=role, model="fake", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    args = cli.build_parser().parse_args(["do", "--run-id", "populated", "task"])
    assert cli.cmd_do(args, settings) == 1
    meta = pipeline.load_run(settings, "populated")
    assert meta["status"] == "blocked" and meta["blocked_by"] == "nested_repository" and "sub" in meta["reason"]
    assert not sentinel.exists() and "reviewer" not in seen
    assert git(settings.root, "rev-parse", meta["branch"]) == meta["base"]  # nothing was committed
    assert not os.path.lexists(Path(meta["worktree"]) / "sub" / ".git")
    assert "blocked:" in capsys.readouterr().out


@pytest.mark.parametrize("mode", TAMPER_MODES)
def test_the_chat_tool_runs_nothing_in_a_worktree_with_a_tampered_git(repo, settings, sentinel, mode):
    worktree, _base, _branch = gitops.create_worktree(settings, "chat-tamper")
    tamper_git_dir(worktree, sentinel, mode)
    out, is_error = t.run_tool(t.Context(root=worktree), ToolCall("b", "bash", {"command": "git status"}),
                               t.tool_set("edit"))
    assert is_error and "not running a command in this worktree" in out
    assert not sentinel.exists()


def test_the_chat_tool_runs_git_pinned_to_the_registered_git_directory_without_secrets(repo, settings, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "secret-value")
    worktree, _base, _branch = gitops.create_worktree(settings, "chat-pin")
    ctx = t.Context(root=worktree)
    out = t.tool_bash(ctx, "git rev-parse --absolute-git-dir")
    assert Path(out.strip()).resolve() == gitops.expected_git_dir(worktree).resolve()
    env = t.bash_environment(worktree)
    assert "MY_API_KEY" not in env and env["GIT_LITERAL_PATHSPECS"] == "1"
    assert env["GIT_CONFIG_COUNT"] == str(len(gitsafe.GIT_SAFE_CONFIG)) and env["GIT_CONFIG_KEY_0"]
    assert t.tool_bash(ctx, "echo $MY_API_KEY").strip() == ""


def test_gitmodules_is_a_protected_path_and_is_never_staged(repo, settings):
    from agent_harness.core import shell_policy

    worktree, _base, _branch = gitops.create_worktree(settings, "gm")
    write_gitmodules(worktree)
    (worktree / "x.txt").write_text("x\n")
    result = gitops.stage_safely(settings, worktree)
    assert result.staged == ["x.txt"] and (".gitmodules", "protected path") in result.refused
    assert ".gitmodules" in settings.protect() and ".gitmodules" in shell_policy.PROTECTED_WRITE
    assert gitops.git("diff", "--cached", "--name-only", cwd=worktree) == "x.txt"


def test_safe_bare_repository_explicit_makes_git_ignore_a_bare_repository_in_a_directory(tmp_path):
    """A worker may write a bare repository into a subdirectory; with ``explicit`` git does not discover it."""
    bare = tmp_path / "trap"
    run(["git", "init", "-q", "--bare", str(bare)], tmp_path)
    assert gitsafe.GIT_SAFE_CONFIG[-1] == ("safe.bareRepository", "explicit")
    control = subprocess.run(["git", "rev-parse", "--git-dir"], cwd=bare, capture_output=True, text=True)
    assert control.returncode == 0  # control: plain git finds the repository
    guarded = subprocess.run(["git", "rev-parse", "--git-dir"], cwd=bare, capture_output=True, text=True,
                             env=gitsafe.git_config_env(dict(os.environ)))
    assert guarded.returncode != 0 and "bare repository" in guarded.stderr
