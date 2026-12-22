"""Shipping with local git transport and a stateful GitHub CLI fake."""

import json
import subprocess

import pytest

from agent_harness import engines, pipeline, ship
from conftest import commit, git, make_run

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


def test_repeated_shipping_reuses_branch_and_open_pr(shipping):
    settings, meta, fake = shipping
    assert ship.ship(settings, meta) == ship.ship(settings, pipeline.load_run(settings, "ship")) == URL
    assert fake.count("pr", "create") == 1
    lists = [call for call in fake.calls if call[:2] == ("pr", "list")]
    for call in lists:
        assert call == ("pr", "list", "--state", "open", "--head", meta["branch"], "--base", "main", "--json", "url")
    assert pipeline.load_run(settings, "ship")["branch"] == meta["branch"]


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


@pytest.mark.parametrize("relative", [".codex/config.toml", ".claude/settings.json", ".mcp.json", ".envrc"])
def test_ci_fixer_that_leaves_agent_config_behind_gets_no_second_round(shipping, monkeypatch, relative):
    """The CI fix loop runs an agent again and again in the worktree: config the first fixer wrote
    (``.codex/``, ``.claude/``, ``.mcp.json``, ``.envrc``) stops the loop before the second one."""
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
