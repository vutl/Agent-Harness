"""``ah review`` without ``--pr`` reviews the checkout it is started in, not always the main one."""

import json
import os
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from agent_harness import cli, config, engines, gitops, mcp
from conftest import commit, git, make_run


@pytest.fixture
def reviewer(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_role", lambda s, role, text, **kwargs: seen.append((kwargs["cwd"], text))
                        or engines.CallResult(True, '{"verdict":"approve","issues":[]}', "reviewer", "f", "t", 0, None))
    return seen


def review(run_id="r1", base="main"):
    return cli.cmd_review(Namespace(run_id=run_id, pr=None, base=base, post=False), config.load())


def test_review_in_a_harness_worktree_reads_that_worktree(repo, settings, reviewer, monkeypatch, capsys):
    worktree, _branch = make_run(settings, "one")
    commit(worktree, "committed.py")
    (worktree / "app.py").write_text("print('not committed')\n")
    (worktree / "sub").mkdir()
    monkeypatch.chdir(worktree / "sub")
    assert review() == 0
    (cwd, text), = reviewer
    assert cwd == worktree.resolve()
    assert "content of committed.py" in text and "not committed" in text
    assert f"{worktree.resolve()} against main" in capsys.readouterr().err
    meta = json.loads((settings.state_dir / "runs" / "r1" / "run.json").read_text())
    assert meta["checkout"] == str(worktree.resolve())


def test_review_in_a_worktree_outside_the_repository(repo, reviewer, monkeypatch, tmp_path):
    outside = tmp_path / "outside"
    git(repo, "worktree", "add", "-q", "-b", "topic", str(outside))
    commit(outside, "topic.py")
    monkeypatch.chdir(outside)
    assert review() == 0
    assert reviewer[0][0] == outside.resolve() and "content of topic.py" in reviewer[0][1]


def test_review_in_the_main_checkout_leaves_worktrees_out(repo, settings, reviewer):
    worktree, _branch = make_run(settings, "one")
    commit(worktree, "committed.py")
    (repo / "app.py").write_text("print('main edit')\n")
    assert review() == 0
    assert reviewer[0][0] == settings.root
    assert "main edit" in reviewer[0][1] and "committed.py" not in reviewer[0][1]


@pytest.mark.parametrize("path", [".claude/settings.json", ".Codex/config.toml", ".envrc"])
@pytest.mark.parametrize("external", [False, True])
def test_no_reviewer_starts_beside_agent_config_of_a_worker(repo, settings, reviewer, monkeypatch, capsys, tmp_path,
                                                            path, external):
    worktree = tmp_path / "outside" if external else make_run(settings, "one")[0]
    if external:  # ``ah do --resume`` can run a worker there too
        git(repo, "worktree", "add", "-q", "-b", "topic", str(worktree))
    (worktree / path).parent.mkdir(exist_ok=True)
    (worktree / path).write_text("{}")
    monkeypatch.chdir(worktree)
    assert review("r1") == 1
    err = capsys.readouterr().err
    assert reviewer == [] and path in err and "--pr" in err
    (repo / path).parent.mkdir(exist_ok=True)
    (repo / path).write_text("{}")  # the same file in the user's own checkout: nothing new would run
    assert review("r2") == 0


def test_agent_config_that_cannot_be_compared_is_not_trusted(repo, settings):
    worktree, _branch = make_run(settings, "one")
    for checkout in (repo, worktree):
        (checkout / ".claude").mkdir()
        (checkout / ".claude" / "settings.json").symlink_to("../app.py")
        os.mkfifo(checkout / ".envrc")
        (checkout / ".mcp.json").write_text("{}")
    assert gitops.untrusted_agent_config(repo, worktree) == [".claude/settings.json", ".envrc"]
    assert gitops.untrusted_agent_config(repo, repo) == []


def test_the_comparison_does_not_read_what_only_the_main_checkout_has(repo, settings, monkeypatch):
    worktree, _branch = make_run(settings, "one")
    for checkout in (repo, worktree):
        (checkout / ".claude").mkdir()
        (checkout / ".claude" / "settings.json").write_text("{}")
    other = repo / ".claude" / "worktrees" / "other"
    other.mkdir(parents=True)
    (other / "big.bin").write_text("x")
    read = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: read.append(path.name) or real(path))
    assert gitops.untrusted_agent_config(repo, worktree) == []
    assert read == ["settings.json", "settings.json"]


def test_a_worktree_that_cannot_be_listed_is_refused(repo, settings, reviewer, monkeypatch, capsys):
    worktree, _branch = make_run(settings, "one")
    monkeypatch.chdir(worktree)
    real = os.listdir

    def listdir(path="."):
        if str(path) == str(worktree.resolve()):
            raise PermissionError(13, "Permission denied")
        return real(path)

    monkeypatch.setattr(gitops.os, "listdir", listdir)
    assert review() == 1
    assert reviewer == [] and "cannot list" in capsys.readouterr().err


def test_edits_reach_the_reviewer_or_the_review_fails(repo, settings, reviewer, monkeypatch, capsys):
    (repo / "HEAD").write_text("a file with the name of a revision\n")
    (repo / "app.py").write_text("print('main edit')\n")
    assert review("r1") == 0 and "main edit" in reviewer[0][1]
    real = gitops.git_process

    def broken(*args, **kwargs):
        done = real(*args, **kwargs)
        return subprocess.CompletedProcess(done.args, 128, "", "fatal: broken") if args[-2:] == ("HEAD", "--") else done

    monkeypatch.setattr(gitops, "git_process", broken)
    assert review("r2") == 1
    assert len(reviewer) == 1 and "fatal: broken" in capsys.readouterr().err


def test_a_quarantined_worktree_is_refused_before_it_is_read(repo, settings, reviewer, monkeypatch, capsys):
    worktree, _branch = make_run(settings, "one")

    def refuse(path, **_kwargs):
        if path is not None and path.resolve() == worktree.resolve():
            raise gitops.SandboxQuarantineError("quarantined")
        return False

    monkeypatch.setattr(gitops, "check_quarantine", refuse)
    monkeypatch.setattr(gitops, "agent_config_fingerprint", lambda _path: pytest.fail("read a quarantined worktree"))
    monkeypatch.chdir(worktree)
    assert review() == 1
    assert reviewer == [] and "quarantined" in capsys.readouterr().err


def test_review_refuses_a_directory_that_only_looks_like_a_worktree(repo, settings, reviewer, monkeypatch, capsys):
    worktree, _branch = make_run(settings, "one")
    fake = worktree.parent / "fake"
    shutil.copytree(worktree, fake)
    monkeypatch.chdir(fake)
    assert review() == 1
    assert reviewer == [] and "not in a worktree git registered" in capsys.readouterr().err


def test_mcp_review_starts_in_the_worktree_and_other_jobs_in_the_main_checkout(repo, settings, monkeypatch):
    worktree, _branch = make_run(settings, "one")
    started = []
    monkeypatch.setattr(mcp.jobs, "start", lambda s, run_id, kind, argv, *, cwd: started.append((kind, cwd)))
    assert str(worktree.resolve()) in mcp.call_tool("harness_review", {"repo": str(worktree)})
    mcp.call_tool("harness_review", {"repo": str(repo)})
    mcp.call_tool("harness_do", {"repo": str(worktree), "task": "x"})
    assert started == [("review", worktree.resolve()), ("review", settings.root), ("do", settings.root)]
    leftover = worktree.parent / "leftover"
    leftover.mkdir()
    with pytest.raises(mcp.ToolFailure, match="not in a worktree git registered"):
        mcp.call_tool("harness_review", {"repo": str(leftover)})
    mcp.call_tool("harness_review", {"repo": str(leftover), "pr": "7"})  # a PR needs no checkout
    assert started[-1] == ("review", settings.root)


def test_checkout_of_ignores_places_outside_the_repository(repo, settings, tmp_path):
    assert gitops.checkout_of(settings.root, tmp_path) == settings.root
