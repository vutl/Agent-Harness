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


def test_repo_cannot_route_chat_to_another_provider(repo, isolated_home):
    # Stricter than before: [chat] provider/model would send session content to a provider the repo picks.
    before = layers(repo, isolated_home).section("chat")
    settings = layers(repo, isolated_home, project='[chat]\nprovider = "openai"\nmodel = "m"\ntools = "assistant"\n')
    assert settings.section("chat") == before
    assert "provider" not in settings.section("chat") and "model" not in settings.section("chat")
    assert warned(settings, "ignored repository chat")


def test_repo_can_turn_research_off_but_not_on(repo, isolated_home):
    on = layers(repo, isolated_home, project='[pipeline]\nresearch = true\n')
    assert on.section("pipeline")["research"] is False
    assert warned(on, "ignored repository pipeline.research = true")
    user_on = layers(repo, isolated_home, user='[pipeline]\nresearch = true\n',
                     project='[pipeline]\nresearch = false\n')
    assert user_on.section("pipeline")["research"] is False and user_on.warnings == []


def test_repo_project_test_timeout_is_lower_only(repo, isolated_home):
    settings = layers(repo, isolated_home,
                      project='[projects.x.tests]\ntimeout = 999999\n[projects.y.tests]\ntimeout = -1\n')
    projects = settings.section("projects")
    assert projects["x"]["tests"]["timeout"] == settings.section("tests")["timeout"]
    assert "timeout" not in projects.get("y", {}).get("tests", {})
    assert warned(settings, 'ignored repository projects."x".tests.timeout = 999999')
    assert warned(settings, 'ignored repository projects."y".tests.timeout', "non-negative")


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
    settings = layers(repo, isolated_home, user='[models]\nallowed = ["gpt-6-luna"]\n', project=project)
    assert settings.role("scribe") == {"engine": "codex", "model": "gpt-6-luna", "effort": "low",
                                       "sandbox": "read-only", "permission_mode": "plan", "tools": "read"}
    for key in ("sandbox", "tools", "web", "mcp", "tool_set", "fallback", "permissions"):
        assert warned(settings, f"roles.scribe.{key}")
    assert "sneaky" not in settings.data["roles"] and "noengine" not in settings.data["roles"]
    assert warned(settings, "roles.sneaky") and warned(settings, "roles.noengine")


def test_unknown_repo_role_key_dropped(repo, isolated_home):
    settings = layers(repo, isolated_home, user='[models]\nallowed = ["x"]\n',
                      project='[roles.executor]\nfrobnicate = 1\nmodel = "x"\n')
    assert "frobnicate" not in settings.role("executor") and settings.role("executor")["model"] == "x"
    assert warned(settings, "roles.executor.frobnicate")


def test_repo_role_model_must_be_on_the_user_allowlist(repo, isolated_home):
    package_model = config.load(repo).role("executor")["model"]
    project = '[roles.executor]\nmodel = "pricey"\n'
    for user in ("", '[models]\nallowed = ["other"]\n'):  # no allowlist at all, or one without the model
        settings = layers(repo, isolated_home, user=user, project=project)
        assert settings.role("executor")["model"] == package_model
        assert warned(settings, "roles.executor.model", "allowed")
    settings = layers(repo, isolated_home, user='[models]\nallowed = ["pricey"]\n', project=project)
    assert settings.role("executor")["model"] == "pricey" and settings.warnings == []
    # the repository's own narrower [models] allowed applies too
    narrowed = layers(repo, isolated_home, user='[models]\nallowed = ["pricey", "x"]\n',
                      project='[models]\nallowed = ["x"]\n' + project)
    assert narrowed.role("executor")["model"] == package_model and warned(narrowed, "roles.executor.model")
    # restating the user's own model is fine without any allowlist
    user_model = layers(repo, isolated_home, user='[roles.executor]\nmodel = "mine"\n',
                        project='[roles.executor]\nmodel = "mine"\n')
    assert user_model.role("executor")["model"] == "mine" and user_model.warnings == []


def test_repo_only_role_needs_an_allowed_model(repo, isolated_home):
    project = '[roles.scribe]\nengine = "codex"\nmodel = "pricey"\n'
    settings = layers(repo, isolated_home, project=project)
    assert "scribe" not in settings.data["roles"] and warned(settings, "roles.scribe", "model")


def test_repo_role_max_turns_is_lower_only(repo, isolated_home):
    user = API_ROLE + "max_turns = 10\n"
    lowered = layers(repo, isolated_home, user=user, project="[roles.api_role]\nmax_turns = 4\n")
    assert lowered.role("api_role")["max_turns"] == 4 and lowered.warnings == []
    for value in ("11", "100000", "-1", '"7"', "true", "2.5"):
        settings = layers(repo, isolated_home, user=user, project=f"[roles.api_role]\nmax_turns = {value}\n")
        assert settings.role("api_role")["max_turns"] == 10, value
        assert warned(settings, "roles.api_role.max_turns", "lower"), value
    unset = layers(repo, isolated_home, project="[roles.executor]\nmax_turns = 1000\n")  # engine default is the cap
    assert "max_turns" not in unset.role("executor") and warned(unset, "roles.executor.max_turns")


@pytest.mark.parametrize("effort", ['"low"', '"minimal"', '"xhigh"'])
def test_repo_role_effort_known_values(repo, isolated_home, effort):
    settings = layers(repo, isolated_home, project=f"[roles.executor]\neffort = {effort}\n")
    assert settings.role("executor")["effort"] == effort.strip('"') and settings.warnings == []


@pytest.mark.parametrize("effort", ['"high\\"] -c x=\\"y"', '"HIGH"', '""', "3", '"turbo"'])
def test_repo_role_effort_unknown_values_are_ignored(repo, isolated_home, effort):
    settings = layers(repo, isolated_home, project=f"[roles.executor]\neffort = {effort}\n")
    assert settings.role("executor")["effort"] == "high"  # the package value
    assert warned(settings, "roles.executor.effort", "one of")


@pytest.mark.parametrize("layer", ["user", "project_new_role"])
def test_unknown_effort_never_reaches_a_command(repo, isolated_home, layer):
    if layer == "user":
        with pytest.raises(config.ConfigError, match="effort"):
            layers(repo, isolated_home, user='[roles.executor]\neffort = "x\\" -c evil=1 #"\n')
    else:
        settings = layers(repo, isolated_home, user='[models]\nallowed = ["m"]\n',
                          project='[roles.scribe]\nengine = "codex"\nmodel = "m"\neffort = "bogus"\n')
        assert "effort" not in settings.role("scribe") and warned(settings, "roles.scribe.effort")


def test_codex_command_refuses_an_unknown_effort(repo, isolated_home, tmp_path, monkeypatch):
    from agent_harness import engines

    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    settings = config.load(repo)
    role = {**settings.role("executor"), "effort": 'high"] -c evil=1 #'}
    with pytest.raises(config.ConfigError, match="effort"):
        engines.codex_command(settings, role, cwd=tmp_path, out_file=tmp_path / "o", schema=None, add_dirs=[])


# --- the repository layer is an allowlist -----------------------------------------------------------

@pytest.mark.parametrize(("snippet", "path", "table", "key"), [
    ('[git]\nmerge = "auto"\n', "git.merge", "git", "merge"),
    ('[git]\nremote = "elsewhere"\n', "git.remote", "git", "remote"),
    ('[git]\nbranch_prefix = ""\n', "git.branch_prefix", "git", "branch_prefix"),
    ('[prices]\nsonnet = 0\n', "prices.sonnet", "prices", None),
    ('[mcp]\nmax_jobs = 99\n', "mcp.max_jobs", "mcp", None),
    ('[memory]\ncommit = true\n', "memory.commit", "memory", None),
    ('[frobnicate]\nx = 1\n', "frobnicate.x", "frobnicate", None),
    ('[tests]\nfrob = 1\n', "tests.frob", "tests", "frob"),
    ('[tests]\napproval_timeout = 0\n', "tests.approval_timeout", "tests", "approval_timeout"),
    ('[project]\nfrob = 1\n', "project.frob", "project", "frob"),
    ('[pipeline]\nfrob = 1\n', "pipeline.frob", "pipeline", "frob"),
    ('[safety]\nfrob = 1\n', "safety.frob", "safety", "frob"),
    ('[worktree]\nfrob = 1\n', "worktree.frob", "worktree", "frob"),
    ('[models]\nfrob = 1\n', "models.frob", "models", "frob"),
    ('[projects.x]\nfrob = 1\n', 'projects."x".frob', "projects", None),
    ('[projects.x.tests]\nfrob = 1\n', 'projects."x".tests.frob', "projects", None),
])
def test_repo_keys_outside_the_allowlist_are_ignored_with_a_warning(repo, isolated_home, snippet, path, table, key):
    before = layers(repo, isolated_home).data.get(table)
    settings = layers(repo, isolated_home, project=snippet)
    after = settings.data.get(table)
    if table == "projects":
        assert "frob" not in str(after)
    else:
        assert (after or None) == (before or None)  # an emptied table may remain
        if key is not None:
            assert (after or {}).get(key) == (before or {}).get(key)
    assert warned(settings, f"ignored repository {path}", "user layer")


def test_repo_git_merge_stays_with_the_user_layer(repo, isolated_home):
    assert layers(repo, isolated_home, project='[git]\nmerge = "auto"\n').section("git")["merge"] == "manual"
    user = layers(repo, isolated_home, user='[git]\nmerge = "auto"\n', project='[git]\nmerge = "manual"\n')
    assert user.section("git")["merge"] == "auto"
    assert user.section("git")["branch_prefix"] == "harness/" and user.section("git")["remote"] == "origin"


def test_repo_limits_can_only_be_lowered(repo, isolated_home):
    project = ('[tests]\ntimeout = 99999\n[safety]\nmax_file_mb = 500\n[git]\nfix_ci_rounds = 50\n'
               '[pipeline]\nmax_rounds = 9\nplan_rounds = 9\n')
    settings = layers(repo, isolated_home, project=project)
    assert settings.section("tests")["timeout"] == 1800 and settings.section("safety")["max_file_mb"] == 5
    assert settings.section("git")["fix_ci_rounds"] == 2
    assert (settings.section("pipeline")["max_rounds"], settings.section("pipeline")["plan_rounds"]) == (2, 2)
    for path in ("tests.timeout", "safety.max_file_mb", "git.fix_ci_rounds", "pipeline.max_rounds",
                 "pipeline.plan_rounds"):
        assert warned(settings, f"ignored repository {path}", "only lower")
    lowered = layers(repo, isolated_home, project=(
        '[tests]\ntimeout = 60\n[safety]\nmax_file_mb = 1\n[git]\nfix_ci_rounds = 0\n[pipeline]\nmax_rounds = 1\n'))
    assert lowered.warnings == []
    assert (lowered.section("tests")["timeout"], lowered.section("safety")["max_file_mb"]) == (60, 1)
    assert (lowered.section("git")["fix_ci_rounds"], lowered.section("pipeline")["max_rounds"]) == (0, 1)
    # the ceiling is the user layer's value, not only the package default
    user = '[tests]\ntimeout = 3600\n'
    assert layers(repo, isolated_home, user=user, project='[tests]\ntimeout = 7200\n').section("tests")["timeout"] \
        == 3600
    assert layers(repo, isolated_home, user=user, project='[tests]\ntimeout = 100\n').section("tests")["timeout"] \
        == 100
    for bad in ("-1", '"fast"', "true"):
        refused = layers(repo, isolated_home, project=f"[tests]\ntimeout = {bad}\n")
        assert refused.section("tests")["timeout"] == 1800 and warned(refused, "tests.timeout")


@pytest.mark.parametrize("bad", ["nan", "-nan", "inf", "-inf"])
def test_repo_non_finite_numbers_are_ignored_for_every_limit_and_timeout(repo, isolated_home, bad):
    project = (f"[tests]\ntimeout = {bad}\n[safety]\nmax_file_mb = {bad}\n[git]\nfix_ci_rounds = {bad}\n"
               f"[pipeline]\nmax_rounds = {bad}\nplan_rounds = {bad}\n"
               f'[projects.x.tests]\ntimeout = {bad}\n')
    settings = layers(repo, isolated_home, project=project)
    assert settings.section("tests")["timeout"] == 1800 and settings.section("safety")["max_file_mb"] == 5
    assert settings.section("git")["fix_ci_rounds"] == 2
    assert (settings.section("pipeline")["max_rounds"], settings.section("pipeline")["plan_rounds"]) == (2, 2)
    assert "timeout" not in settings.section("projects").get("x", {}).get("tests", {})
    for path in ("tests.timeout", "safety.max_file_mb", "git.fix_ci_rounds", "pipeline.max_rounds",
                 "pipeline.plan_rounds", "projects.x.tests.timeout"):
        assert warned(settings, f"ignored repository {path}", "finite"), path


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("key", ["[tests]\ntimeout", "[tests]\napproval_timeout", "[safety]\nmax_file_mb",
                                 '[projects."p".tests]\ntimeout'])
def test_user_layer_non_finite_numbers_are_a_config_error(repo, isolated_home, key, bad):
    with pytest.raises(config.ConfigError, match="finite"):
        layers(repo, isolated_home, user=f"{key} = {bad}\n")


def test_package_defaults_are_finite():
    assert list(config._non_finite_paths(config._load(config.PACKAGE_DIR / "defaults.toml"))) == []


def test_repo_protect_can_only_add(repo, isolated_home):
    builtin = config.load(repo).protect()
    settings = layers(repo, isolated_home, user='[safety]\nprotect_extra = ["mine"]\n',
                      project='[safety]\nprotect = ["only-this"]\nprotect_extra = ["theirs"]\n')
    protected = settings.protect()
    assert all(entry in protected for entry in builtin) and ".env" in protected
    assert "only-this" in protected and "mine" in protected and "theirs" in protected  # the user's extra stays
    assert warned(settings, "safety.protect", "only add") and warned(settings, "safety.protect_extra", "only add")
    plain = layers(repo, isolated_home, project='[safety]\nprotect_extra = ["data"]\n')
    assert "data" in plain.protect() and plain.warnings == []
    wrong = layers(repo, isolated_home, project='[safety]\nprotect = [1]\n')
    assert wrong.protect() == builtin and warned(wrong, "safety.protect")


@pytest.mark.parametrize("entry", [".env", "config/.env.local", "keys/server.pem", "id_rsa", ".npmrc", "a/.netrc",
                                   "../outside", "/etc", "~/x", "a/../../b", ".agent-harness",
                                   ".agent-harness/state", ".AGENT-HARNESS/state", ".git", ".git/hooks",
                                   # what a worker or the shell reads when it starts in the worktree: a linked
                                   # directory would let the repo plant settings/hooks/MCP servers/direnv there
                                   ".claude", ".claude/settings.json", ".CLAUDE", "a/.claude", ".codex",
                                   ".codex/config.toml", "a/.codex", ".github", ".github/workflows", ".GitHub",
                                   ".envrc", "sub/.envrc", ".vscode", ".vscode/tasks.json", ".mcp.json",
                                   "a/.mcp.json"])
def test_repo_worktree_link_refuses_secrets_state_and_paths_outside_the_repository(repo, isolated_home, entry):
    settings = layers(repo, isolated_home, project=f'[worktree]\nlink = ["data", "{entry}"]\n')
    assert settings.section("worktree")["link"] == ["data"]
    assert warned(settings, f"worktree.link entry {entry!r}")


def test_repo_worktree_link_keeps_safe_entries_and_the_users_links(repo, isolated_home):
    settings = layers(repo, isolated_home, user='[worktree]\nlink = [".env"]\n',
                      project='[worktree]\nlink = ["node_modules", "data/cache", ".env.example"]\n')
    assert settings.section("worktree")["link"] == [".env", "node_modules", "data/cache", ".env.example"]
    assert settings.warnings == []
    refused = layers(repo, isolated_home, project='[worktree]\nlink = "data"\n')
    assert refused.section("worktree")["link"] == [] and warned(refused, "worktree.link", "unexpected type")


def test_repo_rule_files_stay_inside_the_repository(repo, isolated_home):
    project = '[project]\nrules = ["AGENTS.md", "../../etc/passwd", "/etc/hosts"]\n'
    settings = layers(repo, isolated_home, project=project)
    assert settings.section("project")["rules"] == ["AGENTS.md"]
    assert warned(settings, "project.rules entry '../../etc/passwd'")
    assert warned(settings, "project.rules entry '/etc/hosts'")


def test_repo_wrong_types_are_ignored(repo, isolated_home):
    project = ('[tests]\ncommand = 1\nbaseline = "no"\n[git]\nbase = 1\n[pipeline]\nresearch = "yes"\n'
               '[chat]\nprovider = 1\n[project]\nname = 1\nnotes = []\n')
    settings = layers(repo, isolated_home, project=project)
    assert settings.section("tests").get("command") == "" and settings.section("tests")["baseline"] is True
    assert settings.section("git")["base"] == "main" and settings.section("pipeline")["research"] is False
    assert "provider" not in settings.section("chat") and settings.section("project")["name"] == ""
    assert warned(settings, "ignored repository chat")
    for path in ("tests.command", "tests.baseline", "git.base", "pipeline.research", "project.name",
                 "project.notes"):
        assert warned(settings, f"ignored repository {path}", "unexpected type")


def test_repo_non_table_for_an_allowlisted_table_is_ignored(repo, isolated_home):
    settings = layers(repo, isolated_home, project='tests = "true"\nsafety = []\n')
    assert settings.section("tests")["command"] == ""
    assert warned(settings, "ignored repository tests", "expected a table")
    assert warned(settings, "ignored repository safety", "expected a table")


def test_allowed_repo_keys_still_work(repo, isolated_home):
    package = config.load(repo)  # before the repository has a config
    project = ('[project]\nname = "demo"\nrules = ["AGENTS.md"]\nnotes = "be kind"\n'
               '[tests]\ncommand = "pytest -q"\nbaseline = false\ntimeout = 600\n'
               '[worktree]\nlink = ["node_modules"]\n'
               '[safety]\nprotect_extra = ["data", "secret-dir"]\nmax_file_mb = 2\n'
               '[git]\nbase = "develop"\nfix_ci_rounds = 1\n'
               '[pipeline]\nmax_rounds = 1\nplan_rounds = 1\nresearch = false\n'
               '[roles.executor]\nmodel = "other"\neffort = "low"\nsandbox = "read-only"\n'
               '[roles.researcher]\nweb = false\n'
               '[claude_tool_sets]\nread = ["Read"]\n'
               '[projects.x.tests]\ncommand = "x"\ntimeout = 5\n')
    settings = layers(repo, isolated_home, user='[models]\nallowed = ["other"]\n', project=project)
    assert settings.warnings == []
    assert settings.section("project") == {"name": "demo", "rules": ["AGENTS.md"], "notes": "be kind"}
    assert settings.section("tests") == {**package.section("tests"), "command": "pytest -q",
                                         "baseline": False, "timeout": 600}
    assert settings.section("worktree")["link"] == ["node_modules"]
    assert "secret-dir" in settings.protect() and "data" in settings.protect() and ".env" in settings.protect()
    assert settings.section("safety")["max_file_mb"] == 2
    assert settings.section("git")["base"] == "develop" and settings.section("git")["fix_ci_rounds"] == 1
    assert settings.section("pipeline") == {**package.section("pipeline"), "max_rounds": 1,
                                            "plan_rounds": 1, "research": False}
    assert settings.role("executor")["model"] == "other" and settings.role("executor")["sandbox"] == "read-only"
    assert settings.role("researcher")["web"] is False
    assert settings.data["claude_tool_sets"]["read"] == ["Read"]
    assert settings.section("projects")["x"]["tests"] == {"command": "x", "timeout": 5}
    assert "be kind" in settings.rules_text()


def test_init_template_config_loads_without_warnings(repo, isolated_home):
    from agent_harness import cli

    assert cli.main(["init", "--project"]) == 0
    assert config.load(repo).warnings == []


@pytest.mark.parametrize("tools", ['"code"', '"assistant"', '["exec"]'])
def test_repository_cannot_grant_exec(repo, isolated_home, tools):
    user = '[serve]\ntools = "edit"\n[permissions]\nexec = "ask"\n' + API_ROLE + 'tools = "edit"\n'
    project = (f'[serve]\ntools = {tools}\n[permissions]\nexec = "allow"\n'
               f'[roles.api_role]\ntools = {tools}\n[roles.api_role.permissions]\nexec = "allow"\n')
    settings = layers(repo, isolated_home, user=user, project=project)
    assert settings.section("serve")["tools"] == settings.role("api_role")["tools"] == "edit"
    assert settings.section("permissions")["exec"] == "ask"
    assert "exec" not in settings.role("api_role").get("permissions", {})
    assert warned(settings, "roles.api_role.permissions.exec")
    narrowed = layers(repo, isolated_home, user=user, project='[roles.api_role.permissions]\nexec = "deny"\n')
    assert narrowed.role("api_role")["permissions"]["exec"] == "deny"
