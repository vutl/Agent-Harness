"""B2: the harness's own git calls must not follow a worker-controlled ``.git``.

A linked worktree's ``.git`` is a file inside a directory a worker may write. These tests run real git in tmp
repositories. The "attacker's command" is a script that only appends a line to a sentinel file in the test's tmp
directory, so "it ran" is "the sentinel exists". Each vector is first shown to work against plain git (the control),
then shown not to work through the harness.
"""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import gitops
from conftest import TAMPER_MODES, git, tamper_git_dir


@pytest.fixture
def victim(repo, settings, tmp_path):
    """A harness worktree with one new file, and the sentinel a crafted git directory would write."""
    worktree, base, branch = gitops.create_worktree(settings, "victim")
    (worktree / "new.txt").write_text("new\n")
    return SimpleNamespace(path=worktree, base=base, branch=branch, sentinel=tmp_path / "ran",
                           git_dir=gitops.expected_git_dir(worktree))


def staged_names(repo, victim):
    """What is staged in the victim's real git directory, read with git pointed at it explicitly (never through
    the worktree's own ``.git``)."""
    return git(repo, f"--git-dir={victim.git_dir}", f"--work-tree={victim.path}", "diff", "--cached", "--name-only")


# --- the attack is real ----------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", TAMPER_MODES)
def test_control_plain_git_runs_the_crafted_filter(victim, mode):
    """Without the harness's pin, ``git add`` in a tampered worktree runs the crafted clean filter."""
    tamper_git_dir(victim.path, victim.sentinel, mode)
    subprocess.run(["git", "add", "-A"], cwd=victim.path, capture_output=True, check=False)
    assert victim.sentinel.exists()


# --- a changed .git is refused ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", TAMPER_MODES)
def test_a_changed_git_pointer_is_refused_and_nothing_runs(repo, settings, victim, mode):
    tamper_git_dir(victim.path, victim.sentinel, mode)
    calls = {
        "status": lambda: gitops.changed_paths(victim.path),
        "stage": lambda: gitops.stage_safely(settings, victim.path),
        "staged check": lambda: gitops.unsafe_staged(settings, victim.path),
        "commit": lambda: gitops.commit_if_staged(victim.path, "x", settings=settings),
        "diff text": lambda: gitops.diff_text(victim.path, victim.base, "HEAD"),
        "diff raw": lambda: gitops.branch_diff(victim.path, victim.base),
        "unsafe changes": lambda: gitops.unsafe_changes(settings, victim.path, victim.base),
        "plain diff": lambda: gitops.git("diff", victim.base, cwd=victim.path),
        "push": lambda: gitops.git("push", "-q", "-u", "origin", victim.branch, cwd=victim.path),
        "rev-parse": lambda: gitops.git_process("rev-parse", "HEAD", cwd=victim.path),
        "environment for gh": lambda: gitops.git_environment(victim.path),
        "sub directory": lambda: gitops.git("status", cwd=victim.path / "sub"),
    }
    (victim.path / "sub").mkdir()
    for name, call in calls.items():
        with pytest.raises(gitops.GitTamperError):
            call()
        assert not victim.sentinel.exists(), name
    assert git(repo, "rev-parse", victim.branch) == victim.base  # no commit
    assert staged_names(repo, victim) == ""  # nothing staged


def test_a_deleted_git_pointer_is_refused(repo, settings, victim):
    """Without ``.git`` git would climb to the main checkout and stage into its index."""
    (victim.path / ".git").unlink()
    with pytest.raises(gitops.GitTamperError, match="missing"):
        gitops.stage_safely(settings, victim.path)
    assert git(repo, "diff", "--cached", "--name-only") == ""


def test_the_git_error_handlers_also_fail_closed(settings, victim):
    (victim.path / ".git").write_text("gitdir: /elsewhere\n")
    with pytest.raises(gitops.GitError):  # a handler that only knows GitError still stops
        gitops.stage_safely(settings, victim.path)


@pytest.mark.parametrize("pointer", [
    "gitdir: {git_dir}/../../..\n", "gitdir: {git_dir}\ngitdir: /elsewhere\n", "gitdir: {git_dir} \n",
    "gitdir:{git_dir}\n", "", "x" * 5000,
])
def test_only_the_exact_pointer_is_accepted(settings, victim, pointer):
    (victim.path / ".git").write_text(pointer.format(git_dir=victim.git_dir))
    with pytest.raises(gitops.GitTamperError):
        gitops.stage_safely(settings, victim.path)


def test_a_directory_below_the_worktree_root_that_git_did_not_register_is_refused(repo, settings):
    """A whole fake repository placed where a worktree should be is not mistaken for the main checkout."""
    fake = settings.state_dir / "wt" / "fake"
    fake.mkdir(parents=True)
    git(fake, "init", "-q")
    with pytest.raises(gitops.GitTamperError, match="not a worktree"):
        gitops.git_process("status", cwd=fake)


@pytest.mark.parametrize("damage", ["commondir", "config.worktree", "config", "gitdir"])
def test_the_registration_outside_the_worktree_is_checked_too(repo, settings, victim, tmp_path, damage):
    entry = victim.git_dir
    if damage == "commondir":
        (entry / "commondir").write_text(str(tmp_path / "other-repository") + "\n")
    elif damage == "gitdir":
        (entry / "gitdir").write_text(str(tmp_path / "elsewhere" / ".git") + "\n")
    else:
        (entry / damage).write_text("[core]\n\tsshCommand = false\n")
    with pytest.raises(gitops.GitTamperError):
        gitops.git("rev-parse", "HEAD", cwd=victim.path)


def test_a_run_that_recorded_its_git_directory_notices_a_different_registration(victim, tmp_path):
    gitops.check_recorded_git_dir(victim.path, str(victim.git_dir))
    gitops.check_recorded_git_dir(victim.path, None)  # an older run.json has no record
    with pytest.raises(gitops.GitTamperError, match="recorded"):
        gitops.check_recorded_git_dir(victim.path, str(tmp_path / "other" / "worktrees" / "victim"))


# --- even without the check, the crafted directory is never read -----------------------------------------


@pytest.mark.parametrize("mode", TAMPER_MODES)
def test_the_pin_alone_keeps_the_crafted_configuration_out(repo, settings, victim, monkeypatch, mode):
    """The environment names the repository, its shared config and the work tree, so even a call that gets past the
    ``.git`` check (a race, a bug) never loads the crafted ``filter``/``diff``/``core.sshCommand``/``include``."""
    tamper_git_dir(victim.path, victim.sentinel, mode)
    monkeypatch.setattr(gitops, "_check_pin", lambda pin: None)
    assert "new.txt" in gitops.stage_safely(settings, victim.path).staged
    gitops.git("diff", "--cached", victim.base, cwd=victim.path, check=False)  # an external diff driver would run
    gitops.git("diff", victim.base, cwd=victim.path, check=False)
    gitops.diff_text(victim.path, victim.base, "HEAD")
    gitops.branch_diff(victim.path, victim.base)
    for key in ("filter.a.clean", "diff.d.command", "diff.d.textconv", "crafted.marker"):  # the last one: an include
        assert gitops.git("config", "--get", key, cwd=victim.path, check=False) == "", key
    assert not victim.sentinel.exists()
    assert "new.txt" in staged_names(repo, victim).splitlines()  # it staged into the real git directory


# --- the normal path -------------------------------------------------------------------------------------


def test_an_untouched_worktree_stages_commits_and_diffs(repo, settings, victim):
    assert gitops.stage_safely(settings, victim.path).staged == ["new.txt"]
    assert gitops.unsafe_staged(settings, victim.path) == []
    assert gitops.commit_if_staged(victim.path, "add new.txt", settings=settings)
    assert [entry.path for entry in gitops.branch_diff(victim.path, victim.base)] == ["new.txt"]
    assert "new.txt" in gitops.diff_text(victim.path, victim.base, "HEAD")
    assert gitops.unsafe_changes(settings, victim.path, victim.base) == []
    assert git(repo, "rev-parse", victim.branch) == git(victim.path, "rev-parse", "HEAD")
    assert gitops.verify_worktree(victim.path) == victim.git_dir
    common = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve()
    assert victim.git_dir == common / "worktrees" / "victim"


def test_a_sub_directory_and_a_relative_pointer_spelling_are_fine(settings, victim):
    (victim.path / "sub").mkdir()
    assert gitops.git("rev-parse", "--show-prefix", cwd=victim.path / "sub") == "sub/"
    relative = os.path.relpath(victim.git_dir, victim.path.resolve())  # ``worktree.useRelativePaths`` writes this
    (victim.path / ".git").write_text(f"gitdir: {relative}\n")
    assert gitops.verify_worktree(victim.path) == victim.git_dir


def test_cleaning_up_a_tampered_worktree_without_force_stops_and_runs_nothing(settings, victim):
    tamper_git_dir(victim.path, victim.sentinel, "pointer")
    with pytest.raises(gitops.GitError):  # the check for unsaved work would have to run git in the worktree
        gitops.remove_worktree(settings, victim.path, victim.branch)
    assert not victim.sentinel.exists() and victim.path.exists()


# --- what the environment looks like ---------------------------------------------------------------------


def test_worktree_calls_are_pinned_and_main_checkout_calls_are_not(repo, settings, victim, monkeypatch):
    common = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve()
    seen = []
    real_run = subprocess.run

    def spy(argv, **kwargs):
        seen.append((Path(kwargs["cwd"]), kwargs["env"]))
        return real_run(argv, **kwargs)

    monkeypatch.setattr(gitops, "subprocess",
                        SimpleNamespace(run=spy, CalledProcessError=subprocess.CalledProcessError))
    monkeypatch.setenv("GIT_DIR", "/nonexistent")  # inherited from a hook or a wrapper: must not choose the repository
    monkeypatch.setenv("GIT_INDEX_FILE", "/nonexistent")
    gitops.git("rev-parse", "HEAD", cwd=victim.path)
    gitops.git("rev-parse", "HEAD", cwd=repo)
    (_, inside), (_, outside) = seen
    assert inside["GIT_DIR"] == str(victim.git_dir) and inside["GIT_COMMON_DIR"] == str(common)
    assert inside["GIT_WORK_TREE"] == str(victim.path.resolve())
    assert inside["GIT_CEILING_DIRECTORIES"] == str(victim.path.resolve().parent)
    assert inside["GIT_CONFIG_NOSYSTEM"] == "1" and inside["GIT_NO_REPLACE_OBJECTS"] == "1"
    assert "GIT_INDEX_FILE" not in inside
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        assert name not in outside, name
    assert outside["GIT_CEILING_DIRECTORIES"] == str(repo.resolve().parent)
    assert outside["GIT_CONFIG_NOSYSTEM"] == "1" and outside["GIT_NO_REPLACE_OBJECTS"] == "1"


def test_gh_gets_the_pinned_environment(victim):
    env = gitops.git_environment(victim.path)
    assert env["GIT_DIR"] == str(victim.git_dir) and env["GIT_WORK_TREE"] == str(victim.path.resolve())


def test_merge_into_the_main_checkout_ends_refs_with_end_of_options(repo, settings, victim, git_spy):
    gitops.stage_safely(settings, victim.path)
    gitops.commit_if_staged(victim.path, "add", settings=settings)
    gitops.merge_locally(settings, victim.branch)
    [merge] = [argv for argv in git_spy.calls if git_spy.args(argv)[:1] == ("merge",)]
    assert merge[-2:] == ["--end-of-options", victim.branch]
