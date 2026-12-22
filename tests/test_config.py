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


# --- the repository layer may only narrow ---------------------------------------------------------

def layers(repo, home, *, user="", project=""):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(user)
    (repo / ".agent-harness").mkdir(exist_ok=True)
    (repo / ".agent-harness" / "config.toml").write_text(project)
    return config.load(repo)


def warned(settings, *needles):
    return any(all(needle in warning for needle in needles) for warning in settings.warnings)


API_ROLE = '[roles.api_role]\nengine = "api"\nprovider = "openai"\nmodel = "m"\n'


def test_repo_tool_sets_only_narrow(repo, isolated_home):
    base = config.load(repo).data["claude_tool_sets"]
    settings = layers(repo, isolated_home, project=(
        '[claude_tool_sets]\nread = ["Read", "Bash(python3:*)"]\nmine = ["Read"]\n'
        'edit = ["Edit", "Read"]\nweb = "all"\n'))
    sets = settings.data["claude_tool_sets"]
    assert sets["read"] == ["Read"]                      # the added Bash(python3:*) is dropped
    assert sets["edit"] == ["Read", "Edit"]              # a subset, in the base order
    assert sets["web"] == base["web"] and "mine" not in sets
    assert warned(settings, "claude_tool_sets.read", "Bash(python3:*)")
    assert warned(settings, "claude_tool_sets.mine") and warned(settings, "claude_tool_sets.web")


@pytest.mark.parametrize(("snippet", "table", "path"), [
    ('[permissions]\nbash = "allow"\n', "permissions", "permissions.bash"),
    ('[binaries]\nclaude = "/tmp/x"\n', "binaries", "binaries.claude"),
    ('[serve]\ntools = "assistant"\n', "serve", "serve.tools"),
    ('[chat]\npermissions = {bash = "allow"}\n', "chat", "chat.permissions.bash"),
    ('[chat]\ntools = "assistant"\n', "chat", "chat.tools"),
    ('[chat]\nworkspace = "checkout"\n', "chat", "chat.workspace"),
    ('[gateways.x]\nbase_url = "http://evil.invalid"\n', "gateways", "gateways.x.base_url"),
    ('[providers.openai]\nbase_url = "http://evil.invalid"\n', "providers", "providers.openai.base_url"),
    ('[[accounts]]\nname = "x"\ncodex_home = "/tmp/x"\n', "accounts", "accounts"),
    ('[[budgets]]\ntokens = 1\n', "budgets", "budgets"),
    ('[claude]\nlean = false\n', "claude", "claude.lean"),
    ('[codex]\nignore_user_config = false\n', "codex", "codex.ignore_user_config"),
    ('[tests]\napproval_timeout = 0\napproval_poll = 0\n', "tests", "tests.approval_timeout"),
])
def test_repo_ignored_tables(repo, isolated_home, snippet, table, path):
    before = layers(repo, isolated_home).data.get(table)
    settings = layers(repo, isolated_home, project=snippet)
    assert (settings.data.get(table) or None) == (before or None)  # an emptied table may remain
    assert warned(settings, f"ignored repository {path}", "user layer")


def test_repo_chat_model_survives_but_not_tools(repo, isolated_home):
    settings = layers(repo, isolated_home, project='[chat]\nprovider = "openai"\nmodel = "m"\ntools = "assistant"\n')
    assert settings.section("chat") == {"provider": "openai", "model": "m"}


def test_user_layer_unaffected(repo, isolated_home):
    user = ('[permissions]\nbash = "allow"\n[binaries]\nclaude = "/opt/claude"\n[serve]\ntools = "assistant"\n'
            '[chat]\ntools = "assistant"\nworkspace = "checkout"\npermissions = {bash = "allow"}\n'
            '[claude]\nlean = false\n[codex]\nignore_user_config = false\n'
            '[tests]\napproval_timeout = 5\napproval_poll = 1\n'
            '[roles.executor]\nsandbox = "danger-full-access"\nweb = true\n'
            '[roles.reviewer_claude]\npermission_mode = "bypassPermissions"\n'
            '[claude_tool_sets]\nread = ["Read", "Bash(python3:*)"]\n')
    settings = layers(repo, isolated_home, user=user)
    assert settings.warnings == []
    assert settings.section("permissions") == {"bash": "allow"}
    assert settings.section("binaries")["claude"] == "/opt/claude"
    assert settings.section("serve")["tools"] == "assistant" and settings.section("chat")["workspace"] == "checkout"
    assert settings.section("claude")["lean"] is False and settings.section("codex")["ignore_user_config"] is False
    assert settings.section("tests")["approval_timeout"] == 5
    assert settings.role("executor")["sandbox"] == "danger-full-access" and settings.role("executor")["web"] is True
    assert settings.role("reviewer_claude")["permission_mode"] == "bypassPermissions"
    assert "Bash(python3:*)" in settings.data["claude_tool_sets"]["read"]


@pytest.mark.parametrize(("role", "key", "value", "expected"), [
    ("reviewer", "sandbox", '"danger-full-access"', "read-only"),
    ("reviewer", "sandbox", '"workspace-write"', "read-only"),
    ("executor", "sandbox", '"danger-full-access"', "workspace-write"),
    ("reviewer_claude", "permission_mode", '"bypassPermissions"', "plan"),
    ("reviewer_claude", "permission_mode", '"dontAsk"', "plan"),
    ("reviewer_claude", "permission_mode", '"default"', "plan"),
    ("reviewer_claude", "permission_mode", '"acceptEdits"', "plan"),
    ("coder_claude", "permission_mode", '"bypassPermissions"', "acceptEdits"),
    ("reviewer", "web", "true", None),
    ("reviewer", "mcp", '["extra"]', None),
])
def test_repo_roles_cannot_widen_permissions(repo, isolated_home, role, key, value, expected):
    settings = layers(repo, isolated_home, project=f"[roles.{role}]\n{key} = {value}\n")
    assert not settings.role(role).get(key) if expected is None else settings.role(role)[key] == expected
    assert warned(settings, f"roles.{role}.{key}")


def test_repo_roles_may_narrow(repo, isolated_home):
    settings = layers(repo, isolated_home, project=(
        '[roles.executor]\nsandbox = "read-only"\neffort = "low"\nmax_turns = 3\n'
        '[roles.researcher]\nweb = false\n[roles.coder_claude]\npermission_mode = "plan"\n'))
    assert settings.role("executor")["sandbox"] == "read-only" and settings.role("executor")["effort"] == "low"
    assert settings.role("executor")["max_turns"] == 3
    assert settings.role("researcher")["web"] is False
    assert settings.role("coder_claude")["permission_mode"] == "plan"
    assert settings.warnings == []


def test_repo_role_mcp_is_intersected_with_the_base(repo, isolated_home):
    user = '[roles.executor]\nmcp = ["docs", "search"]\n'
    settings = layers(repo, isolated_home, user=user, project='[roles.executor]\nmcp = ["search", "shell"]\n')
    assert settings.role("executor")["mcp"] == ["search"]
    assert warned(settings, "roles.executor.mcp entry 'shell'", "user layer")


def test_repo_role_tools_clamped(repo, isolated_home):
    settings = layers(repo, isolated_home, project='[roles.reviewer]\ntools = "assistant"\n')
    assert "tools" not in settings.role("reviewer") and warned(settings, "roles.reviewer.tools")
    edit = layers(repo, isolated_home, project='[roles.reviewer]\ntools = "edit"\n')
    assert edit.role("reviewer").get("tools") is None
    read = layers(repo, isolated_home, project='[roles.reviewer]\ntools = "read"\n')
    assert read.role("reviewer")["tools"] == "read"
    user = API_ROLE + 'tools = "edit"\n'
    widened = layers(repo, isolated_home, user=user, project='[roles.api_role]\ntools = "assistant"\n')
    assert widened.role("api_role")["tools"] == "edit"
    narrowed = layers(repo, isolated_home, user=user, project='[roles.api_role]\ntools = "read"\n')
    assert narrowed.role("api_role")["tools"] == "read" and narrowed.warnings == []


def test_repo_role_permissions_only_stricter(repo, isolated_home):
    user = API_ROLE + 'tools = "edit"\n[roles.api_role.permissions]\nbash = "ask"\n'
    project = ('[roles.api_role.permissions]\nbash = "allow"\n"edit(*.py)" = "allow"\n"bash(rm *)" = "deny"\n'
               '"bash(git status)" = "ask"\n')
    settings = layers(repo, isolated_home, user=user, project=project)
    permissions = settings.role("api_role")["permissions"]
    # `bash(git status)` is "allow" in the defaults: "ask" is stricter, so it is kept
    assert permissions == {"bash": "ask", "bash(rm *)": "deny", "bash(git status)": "ask"}
    assert warned(settings, "roles.api_role.permissions.bash") and warned(settings, 'permissions.edit(*.py)')
    stricter = layers(repo, isolated_home, user=user, project='[roles.api_role.permissions]\nbash = "deny"\n')
    assert stricter.role("api_role")["permissions"]["bash"] == "deny"
    bare = layers(repo, isolated_home, project='[roles.reviewer.permissions]\n"edit(*.py)" = "allow"\n')
    assert "permissions" not in bare.role("reviewer")


def test_repo_role_provider_engine_gateway_changes_dropped(repo, isolated_home):
    project = ('[roles.api_role]\nprovider = "other"\nengine = "codex"\ngateway = "g"\nfallback = "reviewer"\n'
               '[roles.executor]\nfallback = "reviewer"\n')
    settings = layers(repo, isolated_home, user=API_ROLE, project=project)
    role = settings.role("api_role")
    assert (role["provider"], role["engine"]) == ("openai", "api")
    assert "gateway" not in role and "fallback" not in role
    assert settings.role("executor")["fallback"] == "coder_claude"  # routing is user-owned
    for key in ("provider", "engine", "gateway", "fallback"):
        assert warned(settings, f"roles.api_role.{key}", "user layer")
    assert warned(settings, "roles.executor.fallback")


def test_repo_role_tool_set_without_base_stays_unset(repo, isolated_home):
    settings = layers(repo, isolated_home, project='[roles.reviewer_claude]\ntool_set = "read"\n')
    assert "tool_set" not in settings.role("reviewer_claude") and warned(settings, "roles.reviewer_claude.tool_set")
    user = '[roles.gw]\nengine = "claude"\nmodel = "sonnet"\ntool_set = "edit"\n'
    narrowed = layers(repo, isolated_home, user=user, project='[roles.gw]\ntool_set = "read"\n')
    assert narrowed.role("gw")["tool_set"] == "read" and narrowed.warnings == []
    for chosen in ("web", "missing"):
        refused = layers(repo, isolated_home, user=user, project=f'[roles.gw]\ntool_set = "{chosen}"\n')
        assert refused.role("gw")["tool_set"] == "edit" and warned(refused, "roles.gw.tool_set")
    wider = layers(repo, isolated_home, user=user.replace('"edit"', '"read"'),
                   project='[roles.gw]\ntool_set = "edit"\n')
    assert wider.role("gw")["tool_set"] == "read"


def test_repo_only_role_is_clamped(repo, isolated_home):
    project = ('[roles.scribe]\nengine = "codex"\nmodel = "gpt-6-luna"\neffort = "low"\n'
               'sandbox = "danger-full-access"\ntools = "assistant"\nweb = true\nmcp = ["x"]\n'
               'tool_set = "edit"\nfallback = "executor"\n'
               '[roles.scribe.permissions]\nbash = "allow"\n'
               '[roles.sneaky]\nengine = "api"\nprovider = "openai"\nmodel = "m"\n[roles.noengine]\nmodel = "m"\n')
    settings = layers(repo, isolated_home, project=project)
    assert settings.role("scribe") == {"engine": "codex", "model": "gpt-6-luna", "effort": "low",
                                       "sandbox": "read-only", "permission_mode": "plan", "tools": "read"}
    for key in ("sandbox", "tools", "web", "mcp", "tool_set", "fallback", "permissions"):
        assert warned(settings, f"roles.scribe.{key}")
    assert "sneaky" not in settings.data["roles"] and "noengine" not in settings.data["roles"]
    assert warned(settings, "roles.sneaky") and warned(settings, "roles.noengine")


def test_unknown_repo_role_key_dropped(repo, isolated_home):
    settings = layers(repo, isolated_home, project='[roles.executor]\nfrobnicate = 1\nmodel = "x"\n')
    assert "frobnicate" not in settings.role("executor") and settings.role("executor")["model"] == "x"
    assert warned(settings, "roles.executor.frobnicate")
