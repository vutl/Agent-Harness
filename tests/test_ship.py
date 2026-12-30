"""Shipping with local git transport and a stateful GitHub CLI fake."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from agent_harness import engines, pipeline, redact, ship
from conftest import TAMPER_MODES, commit, git, make_run, tamper_git_dir

URL = "https://github.com/example/project/pull/1"


class Github:
    def __init__(self, branch):
        self.branch = branch
        self.url = None
        self.calls = []
        self.lookup_error = False
        self.create_error = False
        self.interrupted = False
        self.unusable = False
        self.ci = "pass"

    def __call__(self, *args, cwd=None, check=True, timeout=600):
        self.calls.append(args)
        code, out = 0, ""
        if args[:2] == ("pr", "list"):
            if self.lookup_error:
                code = 1
            else:
                out = json.dumps([{"url": self.url}] if self.url else [])
        elif args[:2] == ("pr", "create"):
            if not self.create_error:
                self.url = URL
            code = int(self.create_error or self.interrupted)
            out = "" if self.unusable else self.url or ""
        elif args[:2] == ("pr", "checks"):
            code = int(self.ci == "fail")
            out = "checks result"
        elif args[:2] == ("pr", "view"):
            out = json.dumps({"title": "Feature", "body": "Description"})
        elif args[:2] == ("pr", "diff"):
            out = "+ feature"
        elif args[:2] == ("run", "list"):
            out = "[]"
        if check and code:
            raise ship.ShipError("injected gh failure")
        return subprocess.CompletedProcess(args, code, out, "injected" if code else "")

    def count(self, *prefix):
        return sum(call[:len(prefix)] == prefix for call in self.calls)


@pytest.fixture
def shipping(settings, repo, tmp_path, monkeypatch):
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", str(bare))
    git(repo, "remote", "add", "origin", str(bare))
    git(repo, "push", "origin", "main")
    worktree, branch = make_run(settings, "ship", task="Feature")
    commit(worktree, "feature.py")
    meta = pipeline.load_run(settings, "ship")
    (settings.state_dir / "runs" / "ship" / "task.md").write_text("Feature")
    fake = Github(branch)
    monkeypatch.setattr(ship, "gh", fake)
    def role(settings, role, prompt, **kwargs):
        return engines.CallResult(True, json.dumps({"verdict": "approve", "issues": []}),
                                  role, "f", "t", 0, None)
    monkeypatch.setattr(ship, "run_role", role)
    return settings, meta, fake


@pytest.mark.parametrize("ok,text", [(False, '{"verdict":"approve","issues":[]}'),
                                    (True, '{}'), (True, '{"verdict":"changes","issues":[]}'),
                                    (True, '{"verdict":"revise","issues":[]}')])
def test_invalid_or_failed_pr_review_blocks_auto_merge(shipping, monkeypatch, ok, text):
    settings, meta, fake = shipping
    monkeypatch.setattr(ship, "run_role", lambda *a, **k: engines.CallResult(ok, text, "reviewer", "f", "t", 0, None))
    assert ship.ship(settings, meta, merge="auto") == URL
    assert fake.count("pr", "merge") == 0


@pytest.mark.parametrize("ok,write", [(False, True), (True, False)])
def test_failed_or_noop_ci_executor_cannot_push_or_merge(shipping, monkeypatch, ok, write):
    settings, meta, fake = shipping
    fake.ci = "fail"
    pushes = []
    original_push = ship.push
    def push(*args):
        pushes.append(1)
        return original_push(*args)
    monkeypatch.setattr(ship, "push", push)
    def role(settings, role, prompt, *, cwd=None, **kwargs):
        if write:
            (cwd / "fix.py").write_text("partial fix")
        return engines.CallResult(ok, "fix", role, "f", "t", 0, None)
    monkeypatch.setattr(ship, "run_role", role)
    with pytest.raises(ship.ShipError, match="executor failed|no committed changes"):
        ship.ship(settings, meta, merge="auto")
    assert pushes == [1] and fake.count("pr", "merge") == 0
    assert pipeline.load_run(settings, "ship")["pr"] == URL


@pytest.mark.parametrize("mode", TAMPER_MODES)
def test_ship_is_blocked_for_a_worktree_whose_git_pointer_was_rewritten(shipping, tmp_path, mode):
    """B2: nothing is pushed and no PR is opened from a worktree whose ``.git`` a worker changed; the crafted
    configuration (clean filter, ``core.sshCommand``) never runs, and the run is ``blocked``, not ``ready``."""
    settings, meta, fake = shipping
    sentinel = tmp_path / "ran"
    tamper_git_dir(Path(meta["worktree"]), sentinel, mode)
    with pytest.raises(ship.ShipError, match="git directory was changed"):
        ship.ship(settings, meta, merge="auto")
    run = pipeline.load_run(settings, "ship")
    assert run["status"] == "blocked" and "git directory was changed" in run["reason"] and "pr" not in run
    assert not sentinel.exists()
    assert fake.count("pr", "create") == 0 and fake.count("pr", "merge") == 0
    assert git(tmp_path / "remote.git", "for-each-ref", "--format=%(refname)") == "refs/heads/main"  # nothing pushed


def test_gh_runs_with_the_pinned_git_environment_in_a_worktree(settings, monkeypatch):
    """``gh`` starts git in its cwd to read the remotes: in a worktree it gets the pinned environment."""
    worktree, _branch = make_run(settings, "gh-env")
    seen = {}

    def run(argv, **kwargs):
        seen.update(env=kwargs["env"], cwd=kwargs["cwd"])
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(ship.shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(ship.subprocess, "run", run)
    ship.gh("pr", "list", cwd=worktree)
    assert seen["env"]["GIT_DIR"] == str(ship.gitops.expected_git_dir(worktree))
    assert seen["env"]["GIT_WORK_TREE"] == str(worktree.resolve())


def test_repeated_shipping_reuses_branch_and_open_pr(shipping):
    settings, meta, fake = shipping
    assert ship.ship(settings, meta) == ship.ship(settings, pipeline.load_run(settings, "ship")) == URL
    assert fake.count("pr", "create") == 1
    lists = [call for call in fake.calls if call[:2] == ("pr", "list")]
    for call in lists:
        assert call == ("pr", "list", "--state", "open", "--head", meta["branch"], "--base", "main", "--json", "url")
    assert pipeline.load_run(settings, "ship")["branch"] == meta["branch"]


def sent(fake):
    """Title, body and review comment that went to GitHub."""
    [create] = [call for call in fake.calls if call[:2] == ("pr", "create")]
    [review] = [call for call in fake.calls if call[:2] == ("pr", "review")]
    files = [Path(call[call.index("--body-file") + 1]).read_text() for call in (create, review)]
    return [create[create.index("--title") + 1], *files]


@pytest.mark.parametrize("private", ["", "/private"])
def test_nothing_private_goes_to_github(shipping, monkeypatch, private):
    """Changed: the body of a pull request was the run's ``report.md``, with its worktree path and account names."""
    settings, meta, fake = shipping
    home = settings.root.parent
    monkeypatch.setattr(ship.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("DEPLOY_TOKEN", "hunter2-hunter2")

    def spelled(path):  # macOS has two names for the same temporary directory
        return private + str(path).removeprefix("/private")

    text = f"{spelled(meta['worktree'])}/a.py {spelled(settings.root)}/b.py {spelled(home)}/c.txt hunter2-hunter2"
    issue = {"severity": "minor", "file": f"{spelled(meta['worktree'])}/a.py", "line": 1, "problem": text, "fix": text}
    run = pipeline.Run(settings, "ship", settings.state_dir / "runs" / "ship", [])
    run.meta(task=f"See {text}\nmore", tests_status="failed", tests_summary=text,
             reviewed={"verdict": "approve", "notes": [issue]})
    run.save("report.md", f"- worktree: {meta['worktree']}\n- account: somebody\n")
    monkeypatch.setattr(ship, "run_role", lambda s, role, *a, **k: engines.CallResult(
        True, json.dumps({"verdict": "approve", "issues": [issue]}), role, "f", "somebody", 0, None))
    ship.ship(settings, pipeline.load_run(settings, "ship"))
    title, body, review = sent(fake)
    clean = "a.py b.py ~/c.txt [REDACTED]"
    assert title == f"See {clean}"
    assert body == (f"See {clean}\nmore\n\n- tests: failed — {clean}\n- review: approve\n  - a.py: {clean}\n\n"
                    "Prepared with agent-harness, run ship\n")
    assert f"`a.py:1`: {clean}" in review and f"Fix: {clean}" in review
    for part in (title, body, review):
        assert str(home).removeprefix("/private") not in part and "hunter2" not in part and "somebody" not in part


def test_public_text_only_shortens_whole_paths(settings, monkeypatch):
    root, home = settings.root, settings.root.parent
    monkeypatch.setattr(ship.Path, "home", classmethod(lambda cls: home))
    worktree = settings.state_dir / "wt" / "run-1"
    for text, public in ((f"in {worktree}", "in ."), (f"'{root}'", "'.'"), (f"{home}: x", "~: x"),
                         (f"{root}-old/x", f"~/{root.name}-old/x"), (f"{home}-b/x", f"{home}-b/x"),
                         (f"{root}.old/x", f"~/{root.name}.old/x"), (f"see {root}.", "see .."),
                         (f"\\n{root}/x", "\\nx"),
                         (f"/tmp/claude/{re.sub('[^A-Za-z0-9]', '-', str(root))}/x", f"/tmp/claude/~-{root.name}/x"),
                         ("src/app.py and /usr/bin/git", "src/app.py and /usr/bin/git")):
        assert ship.public_text(settings, text) == public
    monkeypatch.setattr(ship.Path, "home", classmethod(lambda cls: Path("/")))  # a container: not every path is private
    assert ship.public_text(settings, "/usr/bin/git") == "/usr/bin/git"
    monkeypatch.setattr(ship.Path, "home", classmethod(lambda cls: Path("/root")))
    assert ship.public_text(settings, "/root/x src/root/x as-root") == "~/x src/root/x as-root"


def test_a_cut_never_leaves_half_a_word():
    assert redact.clip("one two", 7) == "one two"
    assert redact.clip("see /Users/somebody/x now", 12) == "see "
    assert redact.clip("at /Users/somebody/x now", 12, tail=True) == " now"
    assert pipeline._test_summary("x" * 100 + "/Users/somebody/" + "y" * 290 + " broke", 1) == "broke"


@pytest.mark.parametrize("meta,says", [
    ({"status": "ready"}, ""),
    ({"status": "budget", "reason": "budget reached: route=somebody, model=m per day: 5 tokens / $12.00"},
     "**Not finished:** the run ended with status budget\n"),
    ({"kind": "goal", "status": "partial", "reason": "partial:a"}, "**Not finished:** partial:a\n"),
    ({"status": "changes", "outcome": {"open_issues": [{"file": "a.py", "problem": "wrong value"}]}},
     "**Not finished:** the run ended with status changes\n- open: a.py: wrong value\n"),
])
def test_the_pull_request_says_when_the_run_did_not_finish(meta, says):
    body = ship.pr_body({"id": "x", "branch": "b", "tests_status": "passed", **meta})
    assert ("Not finished" in body) == bool(says) and says in body
    assert "somebody" not in body and "$" not in body


def test_a_commit_that_appears_while_the_checks_run_is_not_pushed(shipping, monkeypatch):
    settings, meta, fake = shipping
    fake.ci = "fail"
    checks = ship.wait_for_checks

    def wait(worktree, pr):
        commit(worktree, "late.py")
        return checks(worktree, pr)

    monkeypatch.setattr(ship, "wait_for_checks", wait)
    monkeypatch.setattr(ship, "run_role", lambda *args, **kwargs: pytest.fail("a model was called"))
    with pytest.raises(ship.ShipError, match="moved while the checks ran"):
        ship.ship(settings, meta)
    assert "late.py" not in git(settings.root, "ls-tree", "--name-only", f"origin/{meta['branch']}")


@pytest.mark.parametrize("unusable", [False, True])
def test_interrupted_pr_creation_is_recovered(shipping, unusable):
    settings, meta, fake = shipping
    fake.interrupted = not unusable
    fake.unusable = unusable
    assert ship.ship(settings, meta) == URL
    assert fake.count("pr", "list") == 2 and fake.count("pr", "create") == 1


def test_failed_lookup_never_creates(shipping):
    settings, meta, fake = shipping
    fake.lookup_error = True
    with pytest.raises(ship.ShipError):
        ship.ship(settings, meta)
    assert fake.count("pr", "create") == 0


def test_create_failure_without_matching_pr_propagates(shipping):
    settings, meta, fake = shipping
    fake.create_error = True
    with pytest.raises(ship.ShipError):
        ship.ship(settings, meta)
    assert fake.count("pr", "list") == 2


def test_pr_metadata_survives_interrupted_ci(shipping, monkeypatch):
    settings, meta, fake = shipping
    def interrupted(*args):
        raise RuntimeError("interrupted")
    monkeypatch.setattr(ship, "wait_for_checks", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        ship.ship(settings, meta)
    assert pipeline.load_run(settings, "ship")["pr"] == URL


def test_ci_fixer_prompt_carries_log_and_diff_and_never_asks_for_commands(shipping, monkeypatch):
    settings, meta, fake = shipping
    fake.ci = "fail"
    prompts = []

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            assert kwargs["shell"].worktree == cwd and kwargs["shell"].run.id == meta["id"]
            prompts.append(prompt)
            (cwd / "fix.py").write_text("fixed")
            fake.ci = "pass"
        return engines.CallResult(True, '{"verdict":"approve","issues":[]}', role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "run_role", role)
    monkeypatch.setattr(ship, "failed_log", lambda worktree, branch: "FAILED test_feature - assert 1 == 2")
    ship.ship(settings, meta)
    (text,) = prompts
    assert "FAILED test_feature - assert 1 == 2" in text       # the failing log excerpt
    assert "feature.py" in text                                # the branch's diff, computed by the harness
    assert "the harness runs" in text and "you cannot run commands" in text
    assert "exec command tool" in text and "run tests in the sandbox" in text
    assert "Run the tests" not in text and "git add" not in text


def test_configuration_left_by_a_fixer_stops_every_later_ship(shipping, monkeypatch):
    settings, meta, fake = shipping
    fake.ci = "fail"

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        (cwd / ".mcp.json").write_text("{}")
        return engines.CallResult(True, "fixed", role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "run_role", role)
    monkeypatch.setattr(ship, "failed_log", lambda worktree, branch: "FAILED")
    with pytest.raises(ship.ShipError, match="not committing or pushing"):
        ship.ship(settings, meta)
    before = len(fake.calls)
    monkeypatch.setattr(ship, "push", lambda *args, **kwargs: pytest.fail("pushed"))
    with pytest.raises(ship.ShipError, match=r"\.mcp\.json.*nothing pushed"):
        ship.ship(settings, pipeline.load_run(settings, "ship"))
    assert not [call for call in fake.calls[before:] if call[:2] == ("pr", "create")]


def test_ship_compares_with_the_configuration_the_run_started_from(shipping, monkeypatch):
    settings, meta, fake = shipping
    monkeypatch.setattr(ship, "push", lambda *args, **kwargs: pytest.fail("pushed"))
    (Path(meta["worktree"]) / ".mcp.json").write_text("{}")
    with pytest.raises(ship.ShipError, match=r"\.mcp\.json.*nothing pushed"):
        ship.ship(settings, {**meta, "agent_config": {}})


def test_a_ci_fixer_that_is_stopped_ends_the_ship_with_a_reason(shipping, monkeypatch):
    settings, meta, fake = shipping
    fake.ci = "fail"

    def role(*args, **kwargs):
        raise engines.WorkerBlocked("configuration changed")

    monkeypatch.setattr(ship, "run_role", role)
    monkeypatch.setattr(ship, "failed_log", lambda worktree, branch: "FAILED")
    with pytest.raises(ship.ShipError, match="configuration changed; nothing further"):
        ship.ship(settings, meta)


def test_fix_ci_template_does_not_assume_a_shell():
    template = (Path(ship.__file__).parent / "prompts" / "fix_ci.md").read_text(encoding="utf-8")
    assert "Run the tests" not in template and "{diff}" in template and "{log}" in template


def test_truncated_diff_note_does_not_send_a_worker_to_git():
    clipped = ship.clip_diff("x" * 200_000)
    assert len(clipped) < 200_000 and "truncated" in clipped and "inspect" not in clipped and "git" not in clipped
    assert ship.clip_diff("small") == "small"


def test_pr_review_prompt_for_a_large_diff_has_no_shell_instruction(shipping, monkeypatch):
    settings, meta, fake = shipping
    seen = []

    def big_diff(*args, **kwargs):
        if args[:2] == ("pr", "diff"):
            return subprocess.CompletedProcess(args, 0, "+ " + "y" * 200_000, "")
        return fake(*args, **kwargs)

    monkeypatch.setattr(ship, "gh", big_diff)
    monkeypatch.setattr(ship, "run_role", lambda s, role, prompt, **k: seen.append(prompt) or engines.CallResult(
        True, json.dumps({"verdict": "approve", "issues": []}), role, "f", "t", 0, None))
    ship.review_pr(settings, "1", cwd=Path(meta["worktree"]), log_dir=settings.state_dir / "runs" / "ship")
    assert "truncated" in seen[0] and "with git" not in seen[0]


def test_successful_ci_fix_is_pushed_and_can_merge(shipping, monkeypatch):
    settings, meta, fake = shipping
    fake.ci = "fail"
    def role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            (cwd / "fix.py").write_text("fixed")
            fake.ci = "pass"
        return engines.CallResult(True, '{"verdict":"approve","issues":[]}', role, "f", "t", 0, None)
    monkeypatch.setattr(ship, "run_role", role)
    assert ship.ship(settings, meta, merge="auto") == URL
    assert git(settings.root, "show", f"origin/{meta['branch']}:fix.py") == "fixed"
    assert fake.count("pr", "merge") == 1


CONFIG_PATHS = [".codex/config.toml", ".claude/settings.json", ".mcp.json", ".envrc",
                ".Claude/settings.json", ".CODEX/config.toml", ".MCP.json", ".ENVRC"]  # any letter case counts


@pytest.mark.parametrize("relative", CONFIG_PATHS)
def test_ci_fixer_that_leaves_agent_config_behind_gets_no_second_round(shipping, monkeypatch, relative):
    """The CI fix loop runs an agent again and again in the worktree: config a fixer wrote
    (``.codex/``, ``.claude/``, ``.mcp.json``, ``.envrc``, in any letter case) stops the loop before the second one,
    and (changed: it is checked right after the fixer) nothing of that round is committed or pushed."""
    settings, meta, fake = shipping
    fake.ci = "fail"
    calls = []

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        calls.append(role)
        if role == "executor":
            (cwd / f"fix{len(calls)}.py").write_text("partial fix")
            planted = cwd / relative
            planted.parent.mkdir(parents=True, exist_ok=True)
            planted.write_text("planted\n")
        return engines.CallResult(True, "fix", role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "run_role", role)
    with pytest.raises(ship.ShipError, match="agent/shell configuration.*not running the CI fixer") as raised:
        ship.ship(settings, meta, merge="auto")
    assert relative in str(raised.value)
    assert calls == ["executor"] and fake.count("pr", "merge") == 0  # one fixer ran, the second never started
    worktree = Path(meta["worktree"])
    assert "fix1.py" not in git(worktree, "ls-files").split()                       # not committed...
    remote = git(settings.root, "ls-remote", "origin", f"refs/heads/{meta['branch']}").split()[0]
    assert remote == git(worktree, "rev-parse", "HEAD")                              # ...and nothing new pushed


def test_ci_fixer_config_is_caught_after_the_last_round_too(shipping, monkeypatch):
    """With the default two fix rounds the last fixer used to be followed by a commit and a push with no check:
    config written by the final round is refused before anything is committed or pushed."""
    settings, meta, fake = shipping
    fake.ci = "fail"
    rounds = []

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            rounds.append(1)
            (cwd / f"fix{len(rounds)}.py").write_text("fix")
            if len(rounds) == 2:
                (cwd / ".Claude").mkdir()
                (cwd / ".Claude" / "settings.json").write_text("{}\n")
        return engines.CallResult(True, "fix", role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "run_role", role)
    with pytest.raises(ship.ShipError, match="agent/shell configuration") as raised:
        ship.ship(settings, meta, merge="auto")
    assert ".Claude/settings.json" in str(raised.value) and len(rounds) == 2
    worktree = Path(meta["worktree"])
    assert "fix1.py" in git(worktree, "ls-files").split() and "fix2.py" not in git(worktree, "ls-files").split()


def test_ci_fixer_runs_normally_when_the_worktree_config_is_unchanged(shipping, monkeypatch):
    settings, meta, fake = shipping
    fake.ci = "fail"
    rounds = []

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        rounds.append(role)
        if role == "executor":
            (cwd / f"fix{len(rounds)}.py").write_text("fix")
            fake.ci = "pass" if len(rounds) == 2 else "fail"
        return engines.CallResult(True, '{"verdict":"approve","issues":[]}', role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "run_role", role)
    assert ship.ship(settings, meta, merge="auto") == URL
    assert rounds.count("executor") == 2


def test_unusable_creation_url_is_recovered(shipping, monkeypatch):
    settings, meta, fake = shipping
    def gh(*args, **kwargs):
        result = fake(*args, **kwargs)
        if args[:2] == ("pr", "create"):
            return subprocess.CompletedProcess(args, 0, "https://[invalid/pull/1", "")
        return result
    monkeypatch.setattr(ship, "gh", gh)
    assert ship.ship(settings, meta) == URL
    assert fake.count("pr", "list") == 2


def test_lookup_and_create_use_configured_base(shipping):
    settings, meta, fake = shipping
    settings.data["git"]["base"] = "release"
    assert ship.ship(settings, meta) == URL
    for call in fake.calls:
        if call[:2] in (("pr", "list"), ("pr", "create")):
            assert call[call.index("--base") + 1] == "release"
            assert call[call.index("--head") + 1] == meta["branch"]
