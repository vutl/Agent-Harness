import pytest

from agent_harness import config
from conftest import git


def test_layers_merge_tables_and_replace_lists(repo, isolated_home):
    isolated_home.mkdir(parents=True)
    (isolated_home / "config.toml").write_text(
        '[[accounts]]\nname = "work"\ncodex_home = "~/.codex-work"\n[roles.executor]\nmodel = "user-model"\n')
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness" / "config.toml").write_text(
        '[roles.executor]\neffort = "low"\n[tests]\ncommand = "pytest"\n[safety]\nprotect_extra = ["data"]\n')
    settings = config.load(repo)
    executor = settings.role("executor")
    assert executor["model"] == "user-model"          # user layer
    assert executor["effort"] == "low"                # project layer
    assert executor["engine"] == "codex"              # package default kept
    assert settings.data["accounts"][0]["name"] == "work"
    assert "data" in settings.protect() and ".env" in settings.protect()
    assert len(settings.sources) == 3


def test_project_root_from_inside_a_worktree(repo, tmp_path):
    worktree = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", "-b", "x", str(worktree))
    assert config.project_root(worktree) == repo
    assert config.project_root(tmp_path) is None


def test_rules_text_lists_existing_rule_files(repo):
    (repo / "AGENTS.md").write_text("rules")
    text = config.load(repo).rules_text()
    assert "AGENTS.md" in text and "CLAUDE.md" not in text


@pytest.mark.parametrize(("user_list", "repo_list", "expected"), [
    (None, '["extra"]', None),
    ("[]", '["extra"]', None),
    ('["model", "other"]', '["model", "extra"]', ["model"]),
    ('["model"]', '["extra"]', []),
    ('["model"]', '"malformed"', ["model"]),
])
def test_user_governance_and_repo_allowlist_intersection(repo, isolated_home, user_list, repo_list, expected):
    isolated_home.mkdir()
    (isolated_home / "config.toml").write_text(
        '[supervisor]\nmax_model_calls = {planner = 7}\n'
        + (f"[models]\nallowed = {user_list}\n" if user_list is not None else ""))
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness/config.toml").write_text(
        f'[models]\nallowed = {repo_list}\n[supervisor]\napprove_plan = "preauthorized"\n'
        'interactive_reserve = 0.01\n[supervisor.fallback]\ncode = "switch"\n')
    settings = config.load(repo)
    assert settings.section("models").get("allowed") == expected
    assert settings.section("supervisor") == {
        "approve_plan": "always", "interactive_reserve": 0.3, "fallback": {"read": "route", "code": "route"},
        "max_model_calls": {"planner": 7},
    }
    assert any("models.allowed" in warning for warning in settings.warnings)
    assert any("supervisor" in warning for warning in settings.warnings)


def test_keep_ignored_is_a_user_layer_option_with_a_default(repo, isolated_home):
    """R7: ``[supervisor] keep_ignored`` lists the ignored paths integration keeps; the repository cannot set it."""
    from agent_harness import budget

    isolated_home.mkdir()
    assert budget.keep_ignored(config.load(repo)) == [".venv", "node_modules"]
    (isolated_home / "config.toml").write_text('[supervisor]\nkeep_ignored = [".tox"]\n')
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness/config.toml").write_text('[supervisor]\nkeep_ignored = ["evil"]\n')
    settings = config.load(repo)
    assert budget.keep_ignored(settings) == [".tox"]
    assert any("supervisor.keep_ignored" in warning for warning in settings.warnings)
    (isolated_home / "config.toml").write_text("[supervisor]\nkeep_ignored = []\n")
    assert budget.keep_ignored(config.load(repo)) == []


@pytest.mark.parametrize("value", ['"x"', "[1]", "7"])
def test_invalid_keep_ignored(repo, isolated_home, value):
    isolated_home.mkdir()
    (isolated_home / "config.toml").write_text(f"[supervisor]\nkeep_ignored = {value}\n")
    with pytest.raises(config.ConfigError, match="keep_ignored"):
        config.load(repo)


@pytest.mark.parametrize("allowed", ['[""]', '[" "]', '"model"', "[1]"])
def test_invalid_user_allowlist(repo, isolated_home, allowed):
    isolated_home.mkdir()
    (isolated_home / "config.toml").write_text(f"[models]\nallowed = {allowed}\n")
    with pytest.raises(config.ConfigError, match="models.allowed"):
        config.load(repo)


@pytest.mark.parametrize(("mode", "message"), [
    ("risk_based", "not implemented yet"), ("preauthorized", "not implemented yet"), ("other", "invalid"),
])
def test_supervisor_rejects_unavailable_approval_modes(repo, isolated_home, mode, message):
    isolated_home.mkdir()
    (isolated_home / "config.toml").write_text(f'[supervisor]\napprove_plan = "{mode}"\n')
    with pytest.raises(config.ConfigError, match=message):
        config.load(repo)


def test_supervisor_fallback_defaults_and_overrides(repo, isolated_home):
    assert config.load(repo).section("supervisor")["fallback"] == {"read": "route", "code": "route"}
    isolated_home.mkdir()
    (isolated_home / "config.toml").write_text('[supervisor.fallback]\ncode = "park"\n')
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness/config.toml").write_text('[supervisor.fallback]\nread = "park"\ncode = "route"\n')
    settings = config.load(repo)
    assert settings.section("supervisor")["fallback"] == {"read": "route", "code": "park"}
    assert any("supervisor.fallback" in warning for warning in settings.warnings)


@pytest.mark.parametrize("snippet", [
    '[supervisor]\nfallback = "park"\n',
    '[supervisor.fallback]\ncode = "switch"\n',
    '[supervisor.fallback]\nread = "other"\n',
    '[supervisor.fallback]\ncode = 123\n',
])
def test_supervisor_rejects_invalid_fallback(repo, isolated_home, snippet):
    isolated_home.mkdir()
    (isolated_home / "config.toml").write_text(snippet)
    with pytest.raises(config.ConfigError, match=r"supervisor\.fallback"):
        config.load(repo)


def test_repo_cannot_set_test_sandbox_opt_outs(repo, isolated_home):
    isolated_home.mkdir()
    (isolated_home / "config.toml").write_text(
        '[projects."one".tests]\nunsandboxed = false\nnetwork = true\ntimeout = 10\n')
    (repo / ".agent-harness").mkdir()
    path = repo / ".agent-harness/config.toml"
    path.write_text(
        '[tests]\ncommand = "base tests"\n[projects."one".tests]\nunsandboxed = true\nnetwork = false\n'
        'command = "one tests"\n[projects."two".tests]\nunsandboxed = true\nnetwork = true\ntimeout = 20\n')
    settings = config.load(repo)
    assert settings.section("tests")["command"] == "base tests"
    assert settings.section("projects") == {
        "one": {"tests": {"unsandboxed": False, "network": True, "timeout": 10, "command": "one tests"}},
        "two": {"tests": {"timeout": 20}},
    }
    for project in ("one", "two"):
        for option in ("unsandboxed", "network"):
            assert any(f'projects."{project}".tests.{option}' in warning for warning in settings.warnings)
    for replacement in ('projects = false', '[projects]\none = []', '[projects.one]\ntests = "replace"'):
        path.write_text(replacement)
        assert config.load(repo).section("projects")["one"]["tests"] == {
            "unsandboxed": False, "network": True, "timeout": 10,
        }
