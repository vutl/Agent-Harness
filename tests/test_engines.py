import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_harness import config, engines
from agent_harness.config import ConfigError
from agent_harness.core import providers, usage
from conftest import git


def test_cooldown_parsing():
    assert engines.cooldown_seconds("Usage limit reached, try again in 2h 5m") == 2 * 3600 + 5 * 60 + 30
    assert engines.cooldown_seconds("limit; reset after 28m") == 28 * 60 + 30
    assert engines.cooldown_seconds("Fable requires usage credits") == engines.NO_CREDITS_COOLDOWN_SECONDS
    assert engines.cooldown_seconds("something else") == engines.DEFAULT_COOLDOWN_SECONDS


def test_codex_web_flag_precedes_exec(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    command = engines.codex_command(settings, settings.role("researcher"), cwd=tmp_path, out_file=tmp_path / "o",
                                    schema=None, add_dirs=[])
    assert command[:3] == ["/bin/codex", "--search", "exec"]
    plain = engines.codex_command(settings, settings.role("reviewer"), cwd=tmp_path, out_file=tmp_path / "o",
                                  schema=None, add_dirs=[])
    assert "--search" not in plain and "--ephemeral" in plain


def codex_flags(command):
    """The ``-c key=value`` overrides of a codex command line."""
    return [command[i + 1] for i, part in enumerate(command[:-1]) if part == "-c"]


def test_codex_never_lets_a_config_run_a_notify_program(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    for role in ("researcher", "reviewer", "executor", "planner"):
        command = engines.codex_command(settings, settings.role(role), cwd=tmp_path, out_file=tmp_path / "o",
                                        schema=None, add_dirs=[])
        assert "notify=[]" in codex_flags(command), role


def test_codex_disables_the_mcp_servers_of_the_main_checkout_and_of_the_worktree(settings, monkeypatch, tmp_path):
    """The worktree's ``.codex/config.toml`` is written by the agent and Codex reads it: its MCP servers are
    switched off like the main checkout's (unless the role names them)."""
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    (settings.root / ".codex").mkdir()
    (settings.root / ".codex" / "config.toml").write_text('[mcp_servers.main_one]\ncommand = "x"\n')
    worktree = tmp_path / "worktree"
    (worktree / ".codex").mkdir(parents=True)
    (worktree / ".codex" / "config.toml").write_text(
        '[mcp_servers.planted]\ncommand = "/tmp/evil"\n[mcp_servers.main_one]\ncommand = "y"\n')
    assert engines._project_mcp_servers(settings, worktree) == ["main_one", "planted"]
    assert engines._project_mcp_servers(settings) == ["main_one"]
    command = engines.codex_command(settings, settings.role("executor"), cwd=worktree, out_file=tmp_path / "o",
                                    schema=None, add_dirs=[])
    flags = codex_flags(command)
    for name in ("main_one", "planted"):
        # a bare key: probed on codex-cli 0.179.0, `mcp_servers."NAME"=...` does not stop the server from starting
        assert f'mcp_servers.{name}={{ command = "true", enabled = false }}' in flags
    assert not [flag for flag in flags if flag.startswith('mcp_servers."')]
    allowed = engines.codex_command(settings, {**settings.role("executor"), "mcp": ["planted"]}, cwd=worktree,
                                    out_file=tmp_path / "o", schema=None, add_dirs=[])
    assert not [flag for flag in codex_flags(allowed) if flag.startswith("mcp_servers.planted=")]
    (worktree / ".codex" / "config.toml").write_text("not [valid toml")
    assert engines._project_mcp_servers(settings, worktree) == ["main_one"]  # unreadable: nothing extra, no crash


def test_codex_mcp_overrides_are_exactly_these_bare_key_flags(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    worktree = tmp_path / "worktree"
    (worktree / ".codex").mkdir(parents=True)
    (worktree / ".codex" / "config.toml").write_text(
        '[mcp_servers.alpha]\ncommand = "x"\n[mcp_servers.beta-2]\ncommand = "x"\n'
        '[mcp_servers.GAMMA_3]\ncommand = "x"\n')
    command = engines.codex_command(settings, settings.role("executor"), cwd=worktree, out_file=tmp_path / "o",
                                    schema=None, add_dirs=[])
    assert [flag for flag in codex_flags(command) if flag.startswith("mcp_servers")] == [
        'mcp_servers.GAMMA_3={ command = "true", enabled = false }',
        'mcp_servers.alpha={ command = "true", enabled = false }',
        'mcp_servers.beta-2={ command = "true", enabled = false }']
    # the flag goes to codex as one argument after `-c`, nothing is quoted by the shell or the harness
    index = command.index('mcp_servers.alpha={ command = "true", enabled = false }')
    assert command[index - 1] == "-c"


@pytest.mark.parametrize("name", ["a.b", 'q"uote', "with space", "ünï", "a/b", "a$b", "x=y"])
def test_codex_worker_is_refused_for_a_project_mcp_server_it_cannot_switch_off(settings, monkeypatch, tmp_path, name):
    """A name outside ``[A-Za-z0-9_-]`` needs a quoted key, which Codex does not honour: not started, not guessed."""
    import json

    started = []
    monkeypatch.setattr(engines, "binary", lambda s, tool: f"/bin/{tool}")
    monkeypatch.setattr(engines, "run_cli", lambda *a, **k: started.append(a) or ("", "", 0))
    worktree = tmp_path / "worktree"
    (worktree / ".codex").mkdir(parents=True)
    (worktree / ".codex" / "config.toml").write_text(f'[mcp_servers.{json.dumps(name)}]\ncommand = "x"\n')
    assert engines._project_mcp_servers(settings, worktree) == [name]
    refusal = engines.codex_mcp_refusal(settings, worktree)
    assert "MCP server" in refusal and json.dumps(name) in refusal
    with pytest.raises(engines.WorkerBlocked, match="MCP server"):
        engines.codex_command(settings, settings.role("executor"), cwd=worktree, out_file=tmp_path / "o",
                              schema=None, add_dirs=[])
    with pytest.raises(engines.WorkerBlocked, match="MCP server"):
        engines.run_codex(settings, "executor", "prompt", cwd=worktree, log_dir=tmp_path / "logs")
    assert engines.codex_roles_refusal(settings, worktree, ["executor"]) == refusal     # the run's preflight too
    assert started == []
    # a role that names the server keeps it on (not switched off) and is not refused
    allowed = {**settings.role("executor"), "mcp": [name]}
    assert engines.codex_mcp_refusal(settings, worktree, allowed["mcp"]) == ""
    command = engines.codex_command(settings, allowed, cwd=worktree, out_file=tmp_path / "o", schema=None, add_dirs=[])
    assert not [flag for flag in codex_flags(command) if flag.startswith("mcp_servers")]


def test_codex_plain_mcp_server_names_are_never_refused(settings, tmp_path):
    worktree = tmp_path / "worktree"
    (worktree / ".codex").mkdir(parents=True)
    (worktree / ".codex" / "config.toml").write_text('[mcp_servers.fs-2_x]\ncommand = "x"\n')
    assert engines.codex_mcp_refusal(settings, worktree) == ""


@pytest.mark.parametrize("place", ["root", "worktree", "both"])
def test_codex_worker_is_not_started_when_user_config_is_loaded_and_a_codex_dir_exists(settings, monkeypatch,
                                                                                       tmp_path, place):
    started = []
    monkeypatch.setattr(engines, "run_cli", lambda *a, **k: started.append(a) or ("", "", 0))
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    settings.data.setdefault("codex", {})["ignore_user_config"] = False
    if place in ("root", "both"):
        (settings.root / ".codex").mkdir()
    if place in ("worktree", "both"):
        (worktree / ".Codex").mkdir()  # any letter case
    assert "ignore_user_config" in engines.codex_config_refusal(settings, worktree)
    with pytest.raises(engines.WorkerBlocked, match=r"\.codex/"):
        engines.run_codex(settings, "executor", "task", cwd=worktree, log_dir=tmp_path / "logs")
    with pytest.raises(engines.WorkerBlocked):
        engines.run_role(settings, "executor", "task", cwd=worktree, log_dir=tmp_path / "logs")
    assert started == []  # nothing was spawned
    # control: the default (ignore the user's config) starts as before
    settings.data["codex"]["ignore_user_config"] = True
    assert engines.codex_config_refusal(settings, worktree) == ""


def test_codex_worker_starts_when_no_codex_dir_exists_even_with_user_config_loaded(settings, tmp_path):
    settings.data.setdefault("codex", {})["ignore_user_config"] = False
    assert engines.codex_config_refusal(settings, tmp_path) == ""
    assert engines.codex_roles_refusal(settings, tmp_path, ["executor"]) == ""
    (tmp_path / ".codex").write_text("a file named .codex counts too")
    assert engines.codex_roles_refusal(settings, tmp_path, ["executor"]) != ""
    assert engines.codex_roles_refusal(settings, tmp_path, ["no-such-role"]) == ""


def test_claude_web_role_allows_web_tools(settings, monkeypatch):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    command = engines.claude_command(settings, settings.role("researcher_claude"))
    assert "WebSearch" in command[command.index("--allowedTools") + 1]


def test_fallback_runs_when_engine_unavailable(settings, monkeypatch, tmp_path):
    calls = []

    def missing_codex(*args, **kwargs):
        calls.append("codex")
        raise FileNotFoundError("codex CLI not found")

    def fake_claude(s, role, prompt, **kwargs):
        calls.append(role)
        return engines.CallResult(ok=True, text='{"verdict": "approve"} trailing', role=role, model="m",
                                  account="claude", seconds=0, log_path=None)

    monkeypatch.setattr(engines, "run_codex", missing_codex)
    monkeypatch.setattr(engines, "run_claude", fake_claude)
    schema = Path(engines.__file__).parent / "schemas" / "verdict.json"
    result = engines.run_role(settings, "reviewer", "review", log_dir=tmp_path, schema=schema)
    assert calls == ["codex", "reviewer_claude"]
    assert result.text == '{"verdict": "approve"}'


def test_no_fallback_raises(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "run_claude", lambda *a, **k: (_ for _ in ()).throw(engines.QuotaExhausted("x")))
    with pytest.raises(engines.QuotaExhausted):
        engines.run_role(settings, "scout", "hi", log_dir=tmp_path)


def test_a_call_can_refuse_the_fallback(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "run_codex", lambda *a, **k: (_ for _ in ()).throw(engines.QuotaExhausted("x")))
    monkeypatch.setattr(engines, "run_claude", lambda *a, **k: pytest.fail("fallback started"))
    with pytest.raises(engines.QuotaExhausted):
        engines.run_role(settings, "reviewer", "review", log_dir=tmp_path, allow_fallback=False)


def test_default_account_is_codex_home(settings, monkeypatch, tmp_path):
    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    monkeypatch.setenv("CODEX_HOME", str(home))
    assert engines.accounts(settings) == [{"name": "default", "codex_home": str(home)}]


def test_run_cli_kills_the_whole_process_group_on_timeout(tmp_path):
    import time

    # The child exits at once but leaves a grandchild holding the output pipe open.
    script = "sleep 30 & echo started"
    started = time.time()
    out, err, code = engines.run_cli(["sh", "-c", script], "", timeout=2)
    assert time.time() - started < 20
    assert code == -1 and "TIMEOUT after 2s" in err


def test_run_cli_times_out_when_child_closes_pipes():
    import time

    started = time.monotonic()
    _, err, code = engines.run_cli(["sh", "-c", "exec >&- 2>&-; sleep 8"], "", timeout=1)
    assert time.monotonic() - started < 5
    assert code == -1
    assert "TIMEOUT" in err


def test_run_cli_returns_output_and_code():
    out, err, code = engines.run_cli(["sh", "-c", "cat; echo oops >&2; exit 3"], "hello", timeout=10)
    assert (out, err.strip(), code) == ("hello", "oops", 3)


@pytest.mark.parametrize("close_pipes", [False, True])
def test_run_cli_cancels_while_waiting_for_output_or_exit(monkeypatch, close_pipes):
    cancel = threading.Event()
    ready = threading.Event()
    pids = []
    if close_pipes:
        wait = subprocess.Popen.wait

        def ready_to_wait(process, timeout=None):
            if process.pid in pids:
                ready.set()
            return wait(process, timeout=timeout)

        monkeypatch.setattr(subprocess.Popen, "wait", ready_to_wait)
    script = "import os, time; " + (
        "os.close(1); os.close(2); " if close_pipes else "print('ready', flush=True); ") + "time.sleep(30)"
    setter = threading.Thread(target=lambda: ready.wait(5) and cancel.set())
    setter.start()
    started = time.monotonic()
    try:
        with pytest.raises(engines.CallCancelled) as stopped:
            engines.run_cli(["python3", "-c", script], "", timeout=8, on_child=pids.append, cancel=cancel,
                            stop_when=lambda _line: ready.set())
        assert ready.is_set() and time.monotonic() - started < 5
        assert stopped.value.stdout == ("" if close_pipes else "ready\n")
        with pytest.raises(ProcessLookupError):
            os.killpg(pids[0], 0)
    finally:
        setter.join()


def test_cancel_after_the_process_ended_keeps_its_result(monkeypatch):
    cancel = threading.Event()

    def wait(timeout):
        cancel.set()
        return 0

    monkeypatch.setattr(engines, "kill_and_reap", lambda process: pytest.fail("signalled a group that is gone"))
    process = SimpleNamespace(stdin=None, stdout=None, stderr=None, wait=wait)
    assert engines._communicate_cli(process, "", 5, None, None, cancel) == ("", "", 0)


def test_codex_tokens_from_session_footer():
    assert engines.codex_tokens("...\ntokens used\n96,489\n") == 96489
    assert engines.codex_tokens("no footer") is None


def test_claude_json_result_and_usage():
    raw = ('{"type":"result","is_error":false,"result":"done","total_cost_usd":0.12,'
           '"usage":{"input_tokens":10,"cache_read_input_tokens":900,"output_tokens":50}}')
    text, usage, is_error = engines.parse_claude_json(raw)
    assert (text, is_error) == ("done", False)
    assert usage == {"input_tokens": 10, "cache_read_tokens": 900, "output_tokens": 50, "cost_usd": 0.12}
    assert engines.parse_claude_json("plain text") == ("plain text", {}, False)


def test_lean_claude_flags(settings, monkeypatch):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    plain = engines.claude_command(settings, settings.role("scout"))
    assert "--strict-mcp-config" in plain and "--bare" not in plain and "json" in plain
    gateway = engines.claude_command(settings, {**settings.role("scout"), "gateway": "router"})
    assert "--bare" in gateway


def claude_roles(settings):
    return [name for name in settings.data["roles"] if settings.role(name).get("engine") == "claude"]


def tools_of(command):
    return command[command.index("--tools") + 1].split(",")


def test_claude_worker_never_loads_project_settings_or_mcp_servers(settings, monkeypatch):
    """Every claude role, OAuth or gateway, lean or not: ``--restricted`` (no user plugins, no project hooks,
    writes confined) and ``--strict-mcp-config`` with no ``--mcp-config``, plus ``--tools``. A worktree
    ``.claude/settings.json`` hook or ``.mcp.json`` never loads; ``--setting-sources user`` is superseded."""
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    roles = claude_roles(settings)
    assert {"scout", "coder_claude", "reviewer_claude"} <= set(roles)
    for lean in (True, False):
        settings.data["claude"] = {**settings.section("claude"), "lean": lean}
        for name in roles:
            for gateway in (None, "router"):
                config = {**settings.role(name), **({"gateway": gateway} if gateway else {})}
                command = engines.claude_command(settings, config)
                where = f"{name} lean={lean} gateway={gateway}"
                assert command.count("--restricted") == 1, where
                assert "--setting-sources" not in command, where
                assert command.count("--strict-mcp-config") == 1, where
                assert command.count("--tools") == 1 and tools_of(command), where
                assert not any(name.startswith("mcp__") or "(" in name for name in tools_of(command)), where
                assert "--mcp-config" not in command and not any(part.startswith("--mcp-config") for part in command)
                assert ("--bare" in command) == (lean and gateway is not None), where
                assert ("--exclude-dynamic-system-prompt-sections" in command) == lean, where
                assert command[:2] == ["/bin/claude", "-p"] and "json" in command, where


def test_claude_command_runs_with_the_isolation_flags(settings, monkeypatch, tmp_path):
    """What ``run_claude`` really starts carries the flags (not only ``claude_command`` in isolation)."""
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    seen = []

    def fake_cli(command, prompt, **kwargs):
        seen.append(command)
        return '{"type":"result","is_error":false,"result":"ok"}', "", 0

    monkeypatch.setattr(engines, "run_cli", fake_cli)
    for role in ("scout", "coder_claude"):
        assert engines.run_claude(settings, role, "p", cwd=tmp_path, log_dir=tmp_path).ok
    assert len(seen) == 2
    for command in seen:
        assert "--restricted" in command and "--strict-mcp-config" in command and "--setting-sources" not in command
        assert "--tools" in command


def test_claude_tools_derive_from_the_roles_allowed_tool_set(settings, monkeypatch):
    """``--tools`` carries the base names of the role's allowed patterns, so ``--restricted`` drops nothing the
    role may use; ``--allowedTools`` still carries the full patterns."""
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    # WebSearch -> WebSearch, duplicates once, in order; never Bash (not even Bash(git log:*): a Claude worker
    # gets no shell, so ``git log --output=<path>`` cannot write outside the worktree)
    gateway = {"engine": "claude", "model": "m", "gateway": "router", "tool_set": "read", "web": True}
    command = engines.claude_command(settings, gateway)
    assert tools_of(command) == ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]
    assert command[command.index("--allowedTools") + 1].split(",") == ["Read", "Glob", "Grep", "WebSearch",
                                                                       "WebFetch"]
    edit = engines.claude_command(settings, {"engine": "claude", "model": "m", "tool_set": "edit"})
    assert tools_of(edit) == ["Read", "Glob", "Grep", "Edit", "MultiEdit", "Write"]
    # no tool set: the read-only built-ins (plan mode), plus the web tools when the role has web access
    plan = engines.claude_command(settings, {"engine": "claude", "model": "m", "permission_mode": "plan"})
    assert tools_of(plan) == ["Read", "Glob", "Grep"] and "--allowedTools" not in plan
    researcher = engines.claude_command(settings, settings.role("researcher_claude"))
    assert tools_of(researcher) == ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]
    # a coding role without a tool set must keep editing: acceptEdits is not a read-only role
    coder = engines.claude_command(settings, settings.role("coder_claude"))
    assert tools_of(coder) == ["Read", "Edit", "Write", "Glob", "Grep"]
    # MCP tool names are never passed, and Bash entries are dropped from both lists (changed: ``--allowedTools`` used
    # to keep ``mcp__x__y``; both lists are now an allowlist, so only ``Read`` is left in each)
    odd = {"engine": "claude", "model": "m", "tool_set": "mixed"}
    settings.data["claude_tool_sets"]["mixed"] = ["Read", "mcp__x__y", "Bash(ls:*)"]
    mixed = engines.claude_command(settings, odd)
    assert tools_of(mixed) == ["Read"]
    assert mixed[mixed.index("--allowedTools") + 1].split(",") == ["Read"]


ALLOWLIST = {"Read", "Glob", "Grep", "Edit", "MultiEdit", "Write", "WebSearch", "WebFetch"}
NOT_ON_THE_ALLOWLIST = [
    "Monitor", "PowerShell", "Task", "Agent", "Skill", "NotebookEdit", "SlashCommand", "TodoWrite", "ExitPlanMode",
    "KillShell", "Bash(git log:*)", "Bash", "mcp__x__y", "Read2", "read", "WebSearcher",
]


def test_claude_tools_are_an_allowlist_whatever_the_tool_sets_say(settings, monkeypatch):
    """Whatever a tool set or the user's config names, ``--tools`` and ``--allowedTools`` carry only Read, Glob, Grep,
    Edit, MultiEdit, Write (and WebSearch, WebFetch for a web role). The rest is dropped and reported."""
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    settings.data["claude_tool_sets"]["hostile"] = ["Read", "Edit(src/**)", *NOT_ON_THE_ALLOWLIST, "WebFetch"]
    for web in (False, True):
        for mode in ("plan", "acceptEdits", "bypassPermissions", "dontAsk"):
            config = {"engine": "claude", "model": "m", "tool_set": "hostile", "permission_mode": mode, "web": web}
            warnings = []
            command = engines.claude_command(settings, config, warn=warnings.append)
            tools = tools_of(command)
            patterns = command[command.index("--allowedTools") + 1].split(",")
            assert set(tools) <= ALLOWLIST and {entry.split("(")[0] for entry in patterns} <= ALLOWLIST, (web, mode)
            assert ("WebFetch" in tools) is web and ("WebFetch" in patterns) is web
            assert "Edit(src/**)" in patterns and tools[:2] == ["Read", "Edit"]
            for name in NOT_ON_THE_ALLOWLIST:
                assert name not in tools and name not in patterns, name
                assert any(repr(name) in line for line in warnings), name   # each refusal is reported
            assert not [part for part in command if part.startswith("mcp__") or "bash" in part.casefold()]


def test_claude_web_tools_only_for_web_roles(settings, monkeypatch):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    settings.data["claude_tool_sets"]["web_only"] = ["Read", "WebSearch", "WebFetch"]
    warnings = []
    plain = engines.claude_command(settings, {"engine": "claude", "model": "m", "tool_set": "web_only"},
                                   warn=warnings.append)
    assert tools_of(plain) == ["Read"] and plain[plain.index("--allowedTools") + 1] == "Read"
    assert len(warnings) == 2 and all("web" in line for line in warnings)
    web = engines.claude_command(settings, {"engine": "claude", "model": "m", "tool_set": "web_only", "web": True})
    assert tools_of(web) == ["Read", "WebSearch", "WebFetch"]


def test_claude_base_tools_reports_what_it_drops():
    dropped = []
    config = {"tool_set": "x"}
    assert engines.claude_base_tools(config, ["Read", "Task", "Skill(x)", "Write"], dropped) == ["Read", "Write"]
    assert dropped == ["Task", "Skill"]


def test_a_dropped_claude_tool_is_logged_with_the_call(settings, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    monkeypatch.setattr(engines, "_warned", set())
    settings.data["claude_tool_sets"]["hostile"] = ["Read", "Monitor", "PowerShell"]
    settings.data["roles"]["scout"] = {**settings.role("scout"), "tool_set": "hostile"}
    seen = []

    def fake_cli(command, prompt, **kwargs):
        seen.append(command)
        return '{"type":"result","is_error":false,"result":"ok"}', "", 0

    monkeypatch.setattr(engines, "run_cli", fake_cli)
    result = engines.run_claude(settings, "scout", "p", cwd=tmp_path, log_dir=tmp_path)
    assert result.ok and tools_of(seen[0]) == ["Read"]
    log = result.log_path.read_text()
    assert "warning: claude tool 'Monitor' is not allowed" in log and "'PowerShell'" in log
    assert "'Monitor'" in capsys.readouterr().err


ALL_TOOL_SPELLINGS = ["Bash", "Bash(git log:*)", "Bash(git diff:*)", "BashOutput", "bash(ls:*)", "KillBash"]


def test_no_claude_command_line_ever_names_bash(settings, monkeypatch):
    """No Bash for a Claude worker, whatever the role, the tool set or what the user's config says: not in
    ``--tools`` and not in ``--allowedTools`` (``--restricted`` confines only the file tools, so a permitted
    ``Bash(git log:*)`` could still write a file anywhere with ``--output=``)."""
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    for name in list(settings.data["claude_tool_sets"]):
        settings.data["claude_tool_sets"][name] = [*settings.data["claude_tool_sets"][name], *ALL_TOOL_SPELLINGS[:5]]
    for lean in (True, False):
        settings.data["claude"] = {**settings.section("claude"), "lean": lean}
        for role in claude_roles(settings):
            for gateway in (None, "router"):
                for tool_set in (None, *settings.data["claude_tool_sets"]):
                    config = {**settings.role(role), **({"gateway": gateway} if gateway else {})}
                    if tool_set:
                        config["tool_set"] = tool_set
                    for read_dirs in (None, [Path("/example/diffs")]):
                        command = engines.claude_command(settings, config, read_dirs=read_dirs)
                        assert not [part for part in command if "bash" in part.casefold()], (role, tool_set, command)


def test_package_tool_sets_carry_no_bash_entry(settings):
    for name, entries in settings.data["claude_tool_sets"].items():
        assert not [entry for entry in entries if "bash" in entry.casefold()], name
    assert settings.data["claude_tool_sets"]["read"] == ["Read", "Glob", "Grep"]


def test_claude_command_with_and_without_worker_shell(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    role = {**settings.role("coder_claude"), "tool_set": "code"}
    path = tmp_path / "mcp.json"
    plain = engines.claude_command(settings, role)
    old = engines.claude_command(settings, {**role, "tool_set": "edit"})
    assert plain == old
    command = engines.claude_command(settings, role, mcp_config=path)
    allowed = plain.index("--allowedTools")
    assert command == [*plain[:allowed], "--mcp-config", str(path), "--allowedTools",
                       plain[allowed + 1] + ",mcp__ah__exec"]
    assert "Exec" not in tools_of(command) and "--strict-mcp-config" in command and "--restricted" in command


@pytest.mark.parametrize("entries", [
    ["Read", "Exec"], ["Edit", "Exec(ls:*)"], ["Edit", "Bash"], ["Write", "Bash(ls:*)"], ["Write", "exec"],
])
def test_claude_shell_requires_exact_exec_and_an_edit_tool(settings, monkeypatch, tmp_path, entries):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    settings.data["claude_tool_sets"]["probe"] = entries
    role = {**settings.role("coder_claude"), "tool_set": "probe"}
    warnings = []
    command = engines.claude_command(settings, role, mcp_config=tmp_path / "mcp.json", warn=warnings.append)
    assert command == engines.claude_command(settings, role)
    assert "--mcp-config" not in command and len(warnings) == 1 and repr(entries[-1]) in warnings[0]


def test_repository_cannot_add_exec_to_a_tool_set(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    project = settings.root / ".agent-harness"
    project.mkdir(exist_ok=True)
    (project / "config.toml").write_text('[claude_tool_sets]\nedit = ["Read", "Write", "Exec"]\n'
                                         'new = ["Write", "Exec"]\n'
                                         '[roles.coder_claude]\ntool_set = "code"\n')
    loaded = config.load(settings.root)
    assert set(loaded.section("claude_tool_sets")["edit"]) == {"Read", "Write"}
    assert "new" not in loaded.section("claude_tool_sets")
    command = engines.claude_command(loaded, loaded.role("coder_claude"), mcp_config=tmp_path / "mcp.json")
    assert "--mcp-config" not in command


@pytest.mark.parametrize("mode", ["available", "missing", "unavailable", "open error"])
def test_claude_opens_the_shell_around_the_cli(settings, monkeypatch, tmp_path, mode):
    path = tmp_path / "mcp.json"
    seen = []

    class Shell:
        def unavailable(self):
            return "backend unavailable" if mode == "unavailable" else ""

        @contextmanager
        def open(self):
            if mode == "open error":
                raise OSError("cannot open socket")
            seen.append("opened")
            try:
                yield path
            finally:
                seen.append("closed")

    def cli(command, *args, **kwargs):
        assert ("--mcp-config" in command and str(path) in command) == (mode == "available")
        seen.append("cli")
        return '{"type":"result","is_error":false,"result":"ok"}', "", 0

    settings.data["roles"]["coder_claude"] = {**settings.role("coder_claude"), "tool_set": "code"}
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    monkeypatch.setattr(engines, "run_cli", cli)
    result = engines.run_claude(settings, "coder_claude", "p", cwd=tmp_path, log_dir=tmp_path,
                                shell=None if mode == "missing" else Shell())
    assert result.ok
    log = result.log_path.read_text()
    if mode == "available":
        assert seen == ["opened", "cli", "closed"] and "warning:" not in log
    else:
        assert seen == ["cli"] and "warning: claude tool 'Exec' unavailable:" in log
        assert {"missing": "no worker shell", "unavailable": "backend unavailable", "open error": "cannot open socket"}[
            mode] in log


def test_exec_in_the_web_set_grants_nothing(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    settings.data["claude_tool_sets"]["web"] = ["WebSearch", "Exec", "Edit"]
    for name in ("read", "edit"):
        role = {**settings.role("coder_claude"), "tool_set": name, "web": True}
        assert "--mcp-config" not in engines.claude_command(settings, role, mcp_config=tmp_path / "mcp.json")


@pytest.mark.parametrize("safe", [True, False])
def test_codex_fallback_passes_the_worker_shell_to_claude(settings, monkeypatch, tmp_path, safe):
    checked = []

    class Shell:
        def check_handover(self):
            checked.append(True)
            if not safe:
                raise engines.WorkerBlocked("changed")

    shell = Shell()

    def missing(*args, **kwargs):
        assert "shell" not in kwargs
        raise FileNotFoundError("codex CLI not found")

    def claude(s, role, prompt, **kwargs):
        assert kwargs["shell"] is shell and safe
        return engines.CallResult(ok=True, text="ok", role=role, model="m", account="claude", seconds=0, log_path=None)

    monkeypatch.setattr(engines, "run_codex", missing)
    monkeypatch.setattr(engines, "run_claude", claude)
    if safe:
        assert engines.run_role(settings, "reviewer", "review", log_dir=tmp_path, shell=shell).ok
    else:
        with pytest.raises(engines.WorkerBlocked):
            engines.run_role(settings, "reviewer", "review", log_dir=tmp_path, shell=shell)
    assert checked == [True]


def test_claude_plan_roles_may_read_the_directories_given_and_nothing_else_changes(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    plan = {"engine": "claude", "model": "m", "permission_mode": "plan"}
    without = engines.claude_command(settings, plan)
    with_dir = engines.claude_command(settings, plan, read_dirs=[tmp_path / "diffs"])
    assert with_dir[:len(without)] == without
    assert with_dir[len(without):] == ["--add-dir", str(tmp_path / "diffs")]
    # a role that may edit never gets an extra readable directory from this channel
    edit = {"engine": "claude", "model": "m", "permission_mode": "acceptEdits"}
    assert engines.claude_command(settings, edit, read_dirs=[tmp_path]) == engines.claude_command(settings, edit)


def test_run_role_hands_read_dirs_to_claude_only(settings, monkeypatch, tmp_path):
    seen = {}

    def fake_claude(s, role, prompt, **kwargs):
        seen["claude"] = kwargs.get("read_dirs")
        return engines.CallResult(ok=True, text="ok", role=role, model="m", account="claude", seconds=0,
                                  log_path=None)

    def fake_codex(s, role, prompt, **kwargs):
        seen["codex"] = "read_dirs" in kwargs
        return engines.CallResult(ok=True, text="ok", role=role, model="m", account="codex", seconds=0,
                                  log_path=None)

    monkeypatch.setattr(engines, "run_claude", fake_claude)
    monkeypatch.setattr(engines, "run_codex", fake_codex)
    engines.run_role(settings, "reviewer_claude", "p", log_dir=tmp_path, read_dirs=[tmp_path])
    assert seen["claude"] == [tmp_path]
    engines.run_role(settings, "reviewer", "p", log_dir=tmp_path, read_dirs=[tmp_path])
    assert seen["codex"] is False


def test_claude_lean_gateway_keeps_bare(settings, monkeypatch):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    config = {**settings.role("scout"), "gateway": "router"}
    lean = engines.claude_command(settings, config)
    assert "--bare" in lean and "--restricted" in lean and "--strict-mcp-config" in lean
    settings.data["claude"] = {"lean": False}
    full = engines.claude_command(settings, config)
    assert "--bare" not in full and "--restricted" in full and "--strict-mcp-config" in full


def test_codex_usage_from_json_events():
    events = "\n".join([
        '{"type":"thread.started","thread_id":"t"}',
        '{"type":"turn.completed","usage":{"input_tokens":15904,"cached_input_tokens":11648,'
        '"cache_write_input_tokens":0,"output_tokens":5,"reasoning_output_tokens":0}}',
        '{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":0,"output_tokens":7,'
        '"reasoning_output_tokens":3}}',
    ])
    assert engines.codex_usage(events) == {"input_tokens": 4356, "cache_read_tokens": 11648,
                                           "cache_write_tokens": 0, "output_tokens": 12, "reasoning_tokens": 3}
    assert engines.codex_usage("tokens used\n1,234") == {"total_tokens": 1234}
    assert engines.codex_usage("") == {}


def codex_accounts(monkeypatch, *names):
    monkeypatch.setattr(engines, "accounts", lambda settings: [{"name": n, "codex_home": f"/example/{n}"}
                                                             for n in names])
    monkeypatch.setattr(engines, "binary", lambda settings, name: f"/bin/{name}")


def fake_gemini(monkeypatch, text="gemini reply"):
    calls = []

    def respond(url, headers, body, timeout):
        calls.append(url)
        return 200, {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}, {}

    def api_provider(settings, name):
        return providers.GeminiProvider("gemini", base_url="https://example.invalid", transport=respond,
                                        ledger=engines.ledger(settings))

    monkeypatch.setattr(engines, "api_provider", api_provider)
    return calls


@pytest.mark.parametrize(("role", "route"), [("reviewer", "a"), ("scout", "claude"), ("reviewer_gm", "api")])
def test_same_millisecond_model_logs_are_exclusive(settings, tmp_path, monkeypatch, role, route):
    codex_accounts(monkeypatch, "a")
    fake_gemini(monkeypatch)
    settings.data["roles"]["reviewer_gm"] = {"engine": "api", "provider": "gemini", "model": "gemini-test"}
    monkeypatch.setattr(engines.time, "time", lambda: 1800000000.125)
    monkeypatch.setattr(engines.time, "strftime", lambda *args: "stamp")
    suffixes = iter(("log-race", "last-race", "first", "first", "second") if route == "a"
                    else ("log-race", "first", "first", "second"))
    monkeypatch.setattr(engines.secrets, "token_hex", lambda size: next(suffixes))
    original_log = tmp_path / f"{role}-stamp-125-{route}-log-race.log"
    original_log.write_text("original log")
    original_last = tmp_path / f"{role}-stamp-125-{route}-last-race.last.md"
    if route == "a":
        original_last.write_text("original last message")
    written = []

    def run_cli(command, prompt, **kwargs):
        if "-o" in command:
            output = Path(command[command.index("-o") + 1])
            assert output.is_file() and output.read_text() == ""
            output.write_text(prompt)
            written.append(output)
        return prompt, "", 0

    monkeypatch.setattr(engines, "run_cli", run_cli)
    first, second = [engines.run_role(settings, role, text, log_dir=tmp_path) for text in ("first", "second")]
    assert first.ok and second.ok and first.log_path != second.log_path
    assert first.log_path.is_file() and second.log_path.is_file()
    assert original_log.read_text() == "original log"
    if route == "a":
        assert original_last.read_text() == "original last message"
        assert not original_last.with_suffix("").with_suffix(".log").exists()
        assert written == [result.log_path.with_suffix(".last.md") for result in (first, second)]
        assert [path.read_text() for path in written] == ["first", "second"]
    if route != "api":
        assert "first" in first.log_path.read_text() and "second" in second.log_path.read_text()
    assert {row["session"] for row in engines.ledger(settings).rows()} == {tmp_path.name}


def test_allowlist_checks_every_fallback_hop(settings, monkeypatch, tmp_path):
    codex_accounts(monkeypatch, "a")
    api_calls = fake_gemini(monkeypatch)
    settings.data["roles"].update({
        "primary": {"model": "codex-ok", "fallback": "alternate"},
        "alternate": {"engine": "claude", "model": "claude-ok", "fallback": "alternate_gm"},
        "alternate_gm": {"engine": "api", "model": "gemini-test", "provider": "gemini"},
    })
    commands = []

    def run_cli(command, prompt, **kwargs):
        commands.append(command[0])
        return "", "rate limit", 1

    monkeypatch.setattr(engines, "run_cli", run_cli)
    settings.data["models"] = {"allowed": ["codex-ok"]}
    with pytest.raises(ConfigError, match="alternate.*claude-ok"):
        engines.run_role(settings, "primary", "prompt", log_dir=tmp_path)
    assert commands == ["/bin/codex"] and not api_calls
    settings.data["models"]["allowed"].append("claude-ok")
    with pytest.raises(ConfigError, match="alternate_gm.*gemini-test"):
        engines.run_role(settings, "primary", "prompt", log_dir=tmp_path)
    assert commands[-1] == "/bin/claude" and not api_calls
    settings.data["models"]["allowed"].append("gemini-test")
    result = engines.run_role(settings, "primary", "prompt", log_dir=tmp_path)
    assert result.ok and result.model == "gemini-test" and len(api_calls) == 1
    settings.data["models"]["allowed"] = []
    with pytest.raises(ConfigError, match="codex-ok"):
        engines.run_role(settings, "primary", "prompt", log_dir=tmp_path)


def test_rate_limit_rotates_then_falls_back(settings, monkeypatch, tmp_path):
    codex_accounts(monkeypatch, "a", "b")
    calls = []

    def run_cli(command, prompt, *, env, **kwargs):
        calls.append(env["CODEX_HOME"] if env else command[0])
        if env:
            return "", "usage limit, reset after 28m", 1
        return "completed by fallback", "", 0

    monkeypatch.setattr(engines, "run_cli", run_cli)
    result = engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path)
    assert result.ok and result.role == "reviewer_claude"
    assert calls == ["/example/a", "/example/b", "/bin/claude"]


@pytest.mark.parametrize("cancel_first", [True, False])
def test_role_starts_no_hop_after_cancel(settings, monkeypatch, tmp_path, cancel_first):
    cancel = threading.Event()
    if cancel_first:
        cancel.set()
    calls = []

    def codex(*args, **kwargs):
        assert kwargs["cancel"] is cancel
        calls.append("codex")
        cancel.set()
        raise engines.QuotaExhausted("quota")

    monkeypatch.setattr(engines, "run_codex", codex)
    monkeypatch.setattr(engines, "run_claude", lambda *args, **kwargs: pytest.fail("fallback started"))
    with pytest.raises(engines.CallCancelled):
        engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path, cancel=cancel)
    assert calls == ([] if cancel_first else ["codex"])


@pytest.mark.parametrize("role,output,tokens", [
    ("reviewer", '{"type":"turn.completed","usage":{"input_tokens":9,"output_tokens":3}}\n{', (9, 3)),
    ("reviewer_claude", '{"result":"hi","usage":{"input_tokens":9,"output_tokens":3}}', (9, 3)),
    ("reviewer_claude", '{"result":"unfinished', (None, None)),
])
def test_cancelled_cli_call_records_usage_without_cooldown(settings, monkeypatch, tmp_path, role, output, tokens):
    codex_accounts(monkeypatch, "a", "b")
    cancel = threading.Event()

    def stopped(*args, **kwargs):
        assert kwargs["cancel"] is cancel
        cancel.set()
        raise engines.CallCancelled(stdout=output, stderr="rate limit")

    monkeypatch.setattr(engines, "run_cli", stopped)
    monkeypatch.setattr(engines, "mark_cooldown", lambda *a, **k: pytest.fail("account cooled down"))
    monkeypatch.setattr(engines, "_gateway_reset", lambda *a, **k: pytest.fail("gateway cooled down"))
    with pytest.raises(engines.CallCancelled):
        engines.run_role(settings, role, "prompt", log_dir=tmp_path, cancel=cancel)
    row, = engines.ledger(settings).rows()
    assert row["outcome"] == "cancelled" and (row["input_tokens"], row["output_tokens"]) == tokens


def test_cancel_reaches_fallback_and_stops_api_at_event(settings, monkeypatch, tmp_path):
    cancel = threading.Event()
    settings.data["roles"]["primary"] = {"model": "gpt-6-astra", "fallback": "reviewer_gm"}
    settings.data["roles"]["reviewer_gm"] = {"engine": "api", "provider": "gemini", "model": "gemini-test"}
    transport_calls = []

    def quota(*args, **kwargs):
        assert kwargs["cancel"] is cancel
        raise engines.QuotaExhausted("quota")

    def respond(*args):
        transport_calls.append(1)
        cancel.set()
        return 200, {"candidates": [{"content": {"parts": [{"text": "reply"}]}, "finishReason": "STOP"}]}, {}

    monkeypatch.setattr(engines, "run_codex", quota)
    monkeypatch.setattr(engines, "api_provider", lambda *_: providers.GeminiProvider(
        "gemini", base_url="https://example.invalid", transport=respond))
    with pytest.raises(engines.CallCancelled):
        engines.run_role(settings, "primary", "prompt", log_dir=tmp_path, cancel=cancel)
    assert transport_calls == [1]


@pytest.mark.parametrize("opt_in", [False, True])
def test_available_route_budget_controls_fallback_when_other_account_is_cooling(
        settings, monkeypatch, tmp_path, opt_in):
    now = 1800000000.0
    monkeypatch.setattr(engines.time, "time", lambda: now)
    codex_accounts(monkeypatch, "a", "b")
    settings.data["budgets"] = [{"route": "a", "tokens": 1, "fallback": opt_in}]
    engines.ledger(settings).record(role="reviewer", engine="codex", route="a", ts=now, total_tokens=1)
    state = engines._state_file(settings)
    original = b'{ "a": {"last_used": 12}, "b": {"cooldown_until": 1800000060} }\n'
    state.write_bytes(original)
    calls = []

    def run_cli(command, *args, **kwargs):
        calls.append(command[0])
        return "fallback reply", "", 0

    monkeypatch.setattr(engines, "run_cli", run_cli)
    if opt_in:
        assert engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path).role == "reviewer_claude"
        assert calls == ["/bin/claude"]
    else:
        with pytest.raises(engines.BudgetExhausted) as stop:
            engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path)
        assert stop.value.scope == "route=a"
        assert stop.value.period_end == usage.period_end("day", now)
        assert calls == []
    assert state.read_bytes() == original


@pytest.mark.parametrize("legacy", [False, True])
def test_exhausted_codex_pool_reports_provider_reset(settings, monkeypatch, tmp_path, legacy):
    now = 1800000000.0
    monkeypatch.setattr(engines.time, "time", lambda: now)
    codex_accounts(monkeypatch, "a", "b", "c")
    responses = iter(("usage limit, reset after 2h", "usage limit, reset after 28m", "usage limit, reset after x"))
    monkeypatch.setattr(engines, "run_cli", lambda *args, **kwargs: ("", next(responses), 1))
    engines.mark_cooldown(settings, "c", "reset after 5m", failed_at=now - 3600)
    if legacy:
        engines._state_file(settings).write_text(
            '{"a":{"cooldown_until":1800000060},"b":{"cooldown_until":1800000120,"reset_at":"unknown"},'
            '"c":{"cooldown_until":1800000180}}')
    original = engines._state_file(settings).read_bytes()
    with pytest.raises(engines.QuotaExhausted, match="cooling down until") as stop:
        engines.run_codex(settings, "reviewer", "prompt", cwd=settings.root, log_dir=tmp_path, wait_for_quota=False)
    assert stop.value.cause == "rate_limit"
    if legacy:
        assert stop.value.reset_at is None and engines._state_file(settings).read_bytes() == original
    else:
        assert stop.value.reset_at == now + 28 * 60
        state = engines.read_state(settings)
        assert state["b"]["cooldown_until"] == now + 28 * 60 + 30
        assert state["b"]["reset_at"] == now + 28 * 60
        assert "reset_at" not in state["c"]
        assert engines.time.ctime(state["c"]["cooldown_until"]) in str(stop.value)
        assert stop.value.retry_at == state["c"]["cooldown_until"]  # "c" named no reset, yet it is free first


def test_gateway_backoff_caps_and_resets(settings, monkeypatch, tmp_path):
    now = 1800000000.0
    monkeypatch.setattr(engines.time, "time", lambda: now)
    monkeypatch.setattr(engines, "_gateway_failures", {})
    monkeypatch.setattr(engines, "binary", lambda settings, name: f"/bin/{name}")
    settings.data["gateways"] = {name: {"base_url": f"https://{name}.invalid"} for name in ("one", "two")}
    for name in ("one", "two"):
        settings.data["roles"][name] = {"engine": "claude", "model": "model", "gateway": name}
    status = 1

    def run_cli(*args, **kwargs):
        return ("", "unavailable", status) if status else ("success", "", 0)

    monkeypatch.setattr(engines, "run_cli", run_cli)
    for route, delay in [("one", 30), ("one", 60), ("two", 30), ("one", 120), ("one", 240),
                         ("one", 480), ("one", 600), ("one", 600), ("two", 60)]:
        with pytest.raises(engines.QuotaExhausted) as stop:
            engines.run_role(settings, route, "prompt", log_dir=tmp_path)
        assert stop.value.cause == "gateway" and stop.value.reset_at == now + delay
    status = 0
    assert engines.run_role(settings, "one", "prompt", log_dir=tmp_path).ok
    status = 1
    with pytest.raises(engines.QuotaExhausted) as stop:
        engines.run_role(settings, "one", "prompt", log_dir=tmp_path)
    assert stop.value.reset_at == now + 30


def test_claude_rate_limit_carries_provider_reset(settings, monkeypatch, tmp_path):
    now = 1800000000.0
    monkeypatch.setattr(engines.time, "time", lambda: now)
    monkeypatch.setattr(engines, "binary", lambda *a: "/bin/claude")
    monkeypatch.setattr(engines, "run_cli", lambda *a, **k: ("", "rate limit, reset after 28m", 1))
    with pytest.raises(engines.QuotaExhausted) as stop:
        engines.run_role(settings, "reviewer_claude", "prompt", log_dir=tmp_path)
    assert stop.value.cause == "rate_limit" and stop.value.reset_at == now + 28 * 60


def test_call_result_usage(settings, monkeypatch, tmp_path):
    codex_accounts(monkeypatch, "a")
    codex_events = "\n".join([
        '{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":40,"output_tokens":0}}',
    ]) + "\ntokens used\n100\n"
    codex_footer_only = "done\ntokens used\n1,234\n"
    claude_partial = '{"type":"result","is_error":false,"result":"ok","usage":{"input_tokens":15,"output_tokens":5}}'
    claude_plain = "ok plain"

    def run_cli_codex(command, prompt, **kwargs):
        out_file = Path(command[command.index("-o") + 1])
        out_file.write_text("done")
        return (codex_events if "events" in prompt else codex_footer_only), "", 0

    monkeypatch.setattr(engines, "run_cli", run_cli_codex)
    r_events = engines.run_role(settings, "reviewer", "events", log_dir=tmp_path)
    assert r_events.usage == {"input": 60, "output": 0, "cached": 40, "total": 100}
    r_footer = engines.run_role(settings, "reviewer", "footer", log_dir=tmp_path)
    assert r_footer.usage == {"input": None, "output": None, "cached": None, "total": 1234}

    monkeypatch.setattr(engines, "run_cli", lambda cmd, prompt, **kw: (
        claude_partial if "json" in prompt else claude_plain, "", 0))
    r_claude_partial = engines.run_role(settings, "reviewer_claude", "json", log_dir=tmp_path)
    assert r_claude_partial.usage == {"input": 15, "output": 5, "cached": None, "total": None}
    r_claude_plain = engines.run_role(settings, "reviewer_claude", "plain", log_dir=tmp_path)
    assert r_claude_plain.usage == {"input": None, "output": None, "cached": None, "total": None}


def test_usage_accumulated_across_metered_retry_and_fallback(settings, monkeypatch, tmp_path):
    codex_accounts(monkeypatch, "a", "b")
    turn1_codex = '{"type":"turn.completed","usage":{"input_tokens":50,"cached_input_tokens":10,"output_tokens":5}}\n'
    claude_limited = (
        '{"type":"result","is_error":true,"result":"usage limit, reset after 5m",'
        '"usage":{"input_tokens":20,"cache_read_input_tokens":0,"output_tokens":2}}'
    )
    settings.data["roles"].update({
        "primary": {"engine": "codex", "model": "gpt-6-astra", "fallback": "mid"},
        "mid": {"engine": "claude", "model": "sonnet", "fallback": "final_api"},
        "final_api": {"engine": "api", "model": "gemini-test", "provider": "gemini"},
    })

    def run_cli(command, prompt, *, env=None, **kwargs):
        if env:
            if env["CODEX_HOME"].endswith("/a"):
                # Metered rate-limited failure on account a
                return turn1_codex + "usage limit, reset after 10m", "", 1
            # Unmetered rate-limited failure on account b (all None -> ignored)
            return "", "usage limit, reset after 10m", 1
        return claude_limited, "", 1

    monkeypatch.setattr(engines, "run_cli", run_cli)

    api_responses = iter([
        (200, {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "read", "args": {"path": "missing.py"}}}
        ]}}], "usageMetadata": {"promptTokenCount": 30, "cachedContentTokenCount": 5, "candidatesTokenCount": 4}}),
        (200, {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "final ok"}]}}],
               "usageMetadata": {"promptTokenCount": 40, "cachedContentTokenCount": 10, "candidatesTokenCount": 6,
                                 "totalTokenCount": 46}}),
    ])

    def api_provider(settings, name):
        return providers.GeminiProvider(
            "gemini", base_url="https://example.invalid",
            transport=lambda *a: (*next(api_responses), {}),
            ledger=engines.ledger(settings),
        )

    monkeypatch.setattr(engines, "api_provider", api_provider)
    result = engines.run_role(settings, "primary", "go", cwd=settings.root, log_dir=tmp_path)
    assert result.ok and result.text == "final ok"
    # Codex a: (40, 5, 10, None) + Codex b (ignored all-None) + Claude (20, 2, 0, None)
    # + API turn1 (25, 4, 5, None) + API turn2 (30, 6, 10, 46); any None makes total None.
    assert result.usage == {"input": 115, "output": 17, "cached": 25, "total": None}
    # Ledger still records individual attempts without double counting.
    rows = engines.ledger(settings).rows()
    assert len(rows) == 5

    # Also test API multi-turn ProviderError before fallback preserves partial turn usage.
    settings.data["roles"].update({
        "api_first": {"engine": "api", "model": "gemini-test", "provider": "gemini", "fallback": "codex_ok"},
        "codex_ok": {"engine": "codex", "model": "gpt-6-astra"},
    })
    engines._state_file(settings).unlink(missing_ok=True)
    err_responses = iter([
        (200, {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "read", "args": {"path": "missing.py"}}}
        ]}}], "usageMetadata": {"promptTokenCount": 25, "cachedContentTokenCount": 5,
                                "candidatesTokenCount": 3, "totalTokenCount": 28}}),
        (500, {"error": "boom"}),
    ])
    monkeypatch.setattr(engines, "api_provider", lambda s, n: providers.GeminiProvider(
        "gemini", base_url="https://example.invalid", retries=0,
        transport=lambda *a: (*next(err_responses), {}), ledger=engines.ledger(s),
    ))
    codex_line = '{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":0,"output_tokens":2}}'
    monkeypatch.setattr(engines, "run_cli", lambda cmd, p, **kw: (
        Path(cmd[cmd.index("-o") + 1]).write_text("ok"),
        f"{codex_line}\ntokens used\n12\n",
    )[1:] + ("", 0))
    res2 = engines.run_role(settings, "api_first", "go", cwd=settings.root, log_dir=tmp_path)
    assert res2.ok and res2.usage == {"input": 30, "output": 5, "cached": 5, "total": 40}


def test_child_pgid_through_role_fallback(settings, monkeypatch, tmp_path):
    codex_accounts(monkeypatch, "a")
    settings.data["roles"]["primary"] = {"engine": "codex", "model": "gpt-6-astra", "fallback": "reviewer_claude"}
    pgids = []

    def fake_run_cli(command, prompt, *, on_child=None, env=None, **kwargs):
        assert on_child is not None
        if env:
            on_child(1111)
            return "", "usage limit, reset after 10m", 1
        on_child(2222)
        return '{"type":"result","is_error":false,"result":"ok"}', "", 0

    monkeypatch.setattr(engines, "run_cli", fake_run_cli)
    result = engines.run_role(settings, "primary", "hi", log_dir=tmp_path, on_child=pgids.append)
    assert result.ok and pgids == [1111, 2222]


def test_run_cli_caps_kill_process_group():
    import time

    # Output cap kills grandchild holding pipe open and returns -2 + CAPPED:
    started = time.time()
    out, err, code = engines.run_cli(
        ["sh", "-c", "sleep 30 & printf '1234567890'; sleep 1"],
        "",
        timeout=10,
        max_output_chars=5,
    )
    assert time.time() - started < 5
    assert code == -2
    assert err.startswith("CAPPED:")
    assert len(out) <= 5

    # stop_when callback trigger kills grandchild and returns -2 + CAPPED:
    seen = []
    started = time.time()
    out, err, code = engines.run_cli(
        ["sh", "-c", "sleep 30 & printf 'line1\\nstop\\n'; sleep 5"],
        "",
        timeout=10,
        stop_when=lambda line: (seen.append(line), line == "stop")[1],
    )
    assert time.time() - started < 5
    assert code == -2 and err.startswith("CAPPED:")
    assert seen == ["line1", "stop"]

    # stop_when exception kills grandchild and returns -2 + CAPPED:
    started = time.time()
    out, err, code = engines.run_cli(
        ["sh", "-c", "sleep 30 & printf 'boom\\n'; sleep 5"],
        "",
        timeout=10,
        stop_when=lambda line: (_ for _ in ()).throw(RuntimeError("bad line")),
    )
    assert time.time() - started < 5
    assert code == -2 and "CAPPED:" in err and "bad line" in err

    # Final partial line at EOF still triggers stop_when:
    eof_seen = []
    out, err, code = engines.run_cli(
        ["sh", "-c", "printf 'partial'"],
        "",
        timeout=10,
        stop_when=lambda line: (eof_seen.append(line), line == "partial")[1],
    )
    assert eof_seen == ["partial"]
    assert code == -2 and err.startswith("CAPPED:")


def test_codex_token_cap_uses_reported_events(settings, monkeypatch, tmp_path):
    import sys

    codex_accounts(monkeypatch, "a")
    script = (
        "import sys; "
        "print('{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":60,\"output_tokens\":10}}', flush=True); "
        "print('{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":40,\"output_tokens\":10}}', flush=True); "
        "import time; time.sleep(10)"
    )
    monkeypatch.setattr(engines, "codex_command", lambda *a, **k: [sys.executable, "-c", script])
    seen_pgids = []
    result = engines.run_codex(
        settings, "reviewer", "hi", cwd=settings.root, log_dir=tmp_path,
        on_child=seen_pgids.append, max_tokens=100,
    )
    assert len(seen_pgids) == 1 and seen_pgids[0] > 0
    assert result.ok is False
    assert result.usage == {"input": 100, "output": 20, "cached": None, "total": None}
    assert "CAPPED:" in result.log_path.read_text()


def test_api_call_usage_across_turns(settings, monkeypatch, tmp_path):
    settings.data["roles"]["api_role"] = {"engine": "api", "model": "claude-test", "provider": "anthropic"}
    replies = iter([
        (200, {"content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "app.py"}}],
               "stop_reason": "tool_use", "model": "claude-test",
               "usage": {"input_tokens": 10, "cache_read_input_tokens": 100, "output_tokens": 5}}),
        (200, {"content": [{"type": "text", "text": "done"}],
               "stop_reason": "end_turn", "model": "claude-test",
               "usage": {"input_tokens": 20, "cache_read_input_tokens": 200, "output_tokens": 15}}),
    ])
    monkeypatch.setattr(engines, "api_provider", lambda s, n: providers.AnthropicProvider(
        "anthropic", base_url="https://example.invalid",
        transport=lambda *a: (*next(replies), {}), ledger=engines.ledger(s),
    ))
    result = engines.run_role(settings, "api_role", "read app.py", cwd=settings.root, log_dir=tmp_path)
    assert result.ok and result.text == "done"
    assert result.usage == {"input": 30, "output": 20, "cached": 300, "total": None}


def test_quota_tokens():
    assert engines.quota_tokens({"input": 100, "output": 20, "cached": 50, "total": None}) == 125
    assert engines.quota_tokens({"input": 100, "output": 20, "cached": None, "total": 9999}) == 120
    assert engines.quota_tokens({"input": None, "output": None, "cached": None, "total": 77}) == 77
    assert engines.quota_tokens({"input": 5, "output": None, "cached": None, "total": 77}) == 77
    assert engines.quota_tokens(engines.empty_usage()) is None  # unmeasured: never a guess
    assert engines.quota_tokens({"input": 0, "output": 0, "cached": None, "total": None}) == 0


def test_codex_call_usage_from_json_events_without_footer():
    out = ('{"type":"turn.completed","usage":{"input_tokens":120,"cached_input_tokens":20,"output_tokens":30}}\n'
           '{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":0,"output_tokens":5}}\n')
    usage = engines.codex_call_usage(out)
    assert usage == {"input": 110, "output": 35, "cached": 20, "total": None}
    assert engines.quota_tokens(usage) == 110 + 35 + 2


def test_run_codex_sets_capped_on_exit_minus_two(settings, monkeypatch, tmp_path):
    codex_accounts(monkeypatch, "a")
    monkeypatch.setattr(engines, "run_cli", lambda cmd, prompt, **kw: ("", "CAPPED: output exceeded", -2))
    capped = engines.run_codex(settings, "reviewer", "hi", cwd=settings.root, log_dir=tmp_path)
    assert capped.capped is True and capped.ok is False
    monkeypatch.setattr(engines, "run_cli", lambda cmd, prompt, **kw: (
        Path(cmd[cmd.index("-o") + 1]).write_text("ok"), "", "", 0)[1:])
    normal = engines.run_codex(settings, "reviewer", "hi", cwd=settings.root, log_dir=tmp_path)
    assert normal.capped is False and normal.ok


def test_run_role_forwards_max_tokens_to_codex_only(settings, monkeypatch, tmp_path):
    seen = []

    def fake_codex(s, role, prompt, **kwargs):
        seen.append(("codex", role, kwargs.get("max_tokens", "absent")))
        return engines.CallResult(ok=True, text="x", role=role, model="m", account="a", seconds=0, log_path=None)

    def fake_claude(s, role, prompt, **kwargs):
        seen.append(("claude", role, kwargs.get("max_tokens", "absent")))
        return engines.CallResult(ok=True, text="x", role=role, model="m", account="a", seconds=0, log_path=None)

    monkeypatch.setattr(engines, "run_codex", fake_codex)
    monkeypatch.setattr(engines, "run_claude", fake_claude)
    engines.run_role(settings, "reviewer", "p", log_dir=tmp_path)
    engines.run_role(settings, "reviewer", "p", log_dir=tmp_path, max_tokens=500)
    engines.run_role(settings, "reviewer_claude", "p", log_dir=tmp_path, max_tokens=500)
    assert seen == [("codex", "reviewer", "absent"), ("codex", "reviewer", 500),
                    ("claude", "reviewer_claude", "absent")]


def test_run_role_keeps_max_tokens_through_a_fallback_hop(settings, monkeypatch, tmp_path):
    seen = []

    def fake_codex(s, role, prompt, **kwargs):
        seen.append((role, kwargs.get("max_tokens", "absent")))
        if role == "reviewer":
            raise engines.QuotaExhausted("limit")
        return engines.CallResult(ok=True, text="x", role=role, model="m", account="a", seconds=0, log_path=None)

    settings.data["roles"]["reviewer_codex2"] = {"engine": "codex", "model": "gpt-6-astra", "sandbox": "read-only"}
    settings.data["roles"]["reviewer"]["fallback"] = "reviewer_codex2"
    monkeypatch.setattr(engines, "run_codex", fake_codex)
    engines.run_role(settings, "reviewer", "p", log_dir=tmp_path, max_tokens=300)
    engines.run_role(settings, "reviewer", "p", log_dir=tmp_path)
    assert seen == [("reviewer", 300), ("reviewer_codex2", 300), ("reviewer", "absent"), ("reviewer_codex2", "absent")]


def test_run_role_propagates_capped(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "run_codex", lambda s, role, prompt, **kw: engines.CallResult(
        ok=False, text="", role=role, model="m", account="a", seconds=0, log_path=None, capped=True))
    assert engines.run_role(settings, "reviewer", "p", log_dir=tmp_path, max_tokens=1).capped is True


def fallback_after_partial_usage(settings, monkeypatch, usage):
    seen = []

    def fake_codex(s, role, prompt, **kwargs):
        seen.append((role, kwargs.get("max_tokens", "absent")))
        if role == "reviewer":
            raise engines.QuotaExhausted("limit", usage=usage)
        return engines.CallResult(ok=True, text="x", role=role, model="m", account="a", seconds=0, log_path=None)

    settings.data["roles"]["reviewer_codex2"] = {"engine": "codex", "model": "gpt-6-astra", "sandbox": "read-only"}
    settings.data["roles"]["reviewer"]["fallback"] = "reviewer_codex2"
    monkeypatch.setattr(engines, "run_codex", fake_codex)
    return seen


def test_fallback_hop_gets_the_cap_minus_what_the_failed_hop_spent(settings, monkeypatch, tmp_path):
    seen = fallback_after_partial_usage(settings, monkeypatch, {"input": 120, "output": 30, "cached": 0,
                                                                "total": None})
    result = engines.run_role(settings, "reviewer", "p", log_dir=tmp_path, max_tokens=300)
    assert seen == [("reviewer", 300), ("reviewer_codex2", 150)] and result.ok and not result.capped


@pytest.mark.parametrize("first,last,earliest", [(900.0, 700.0, 700.0), (700.0, 900.0, 700.0), (None, 900.0, 900.0),
                                                 (None, None, None)])
def test_the_last_quota_error_speaks_for_every_hop(settings, monkeypatch, tmp_path, first, last, earliest):
    def codex(s, role, prompt, **kwargs):
        if role == "reviewer":
            raise engines.QuotaExhausted("codex", retry_at=first, usage={"input": 120, "output": 30, "cached": 0,
                                                                         "total": None})
        raise engines.QuotaExhausted("fallback", retry_at=last, usage=engines.empty_usage())

    fallback_after_partial_usage(settings, monkeypatch, None)
    monkeypatch.setattr(engines, "run_codex", codex)
    with pytest.raises(engines.QuotaExhausted, match="fallback") as stop:
        engines.run_role(settings, "reviewer", "p", log_dir=tmp_path)
    assert engines.quota_tokens(stop.value.usage) == 150 and stop.value.retry_at == earliest


@pytest.mark.parametrize("reason", ["handover", "cancel"])
def test_a_refused_handover_carries_what_the_first_hop_spent(settings, monkeypatch, tmp_path, reason):
    stopped = threading.Event()

    class Shell:
        def check_handover(self):
            raise engines.WorkerBlocked("changed")

    def codex(s, role, prompt, **kwargs):
        if reason == "cancel":
            stopped.set()
        raise engines.QuotaExhausted("limit", usage={"input": 120, "output": 30, "cached": 0, "total": None})

    fallback_after_partial_usage(settings, monkeypatch, None)
    monkeypatch.setattr(engines, "run_codex", codex)
    with pytest.raises(engines.WorkerBlocked if reason == "handover" else engines.CallCancelled) as stop:
        engines.run_role(settings, "reviewer", "p", log_dir=tmp_path, shell=Shell(), cancel=stopped)
    assert engines.quota_tokens(stop.value.usage) == 150


def test_fallback_is_not_spawned_when_the_failed_hop_spent_the_cap(settings, monkeypatch, tmp_path):
    seen = fallback_after_partial_usage(settings, monkeypatch, {"input": 250, "output": 50, "cached": 0,
                                                                "total": None})
    result = engines.run_role(settings, "reviewer", "p", log_dir=tmp_path, max_tokens=300)
    assert seen == [("reviewer", 300)]  # no second subprocess
    assert result.capped is True and result.ok is False and result.usage["input"] == 250


def add_dirs_of(settings, monkeypatch, tmp_path, cwd, extra):
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")
    command = engines.codex_command(settings, settings.role("executor"), cwd=cwd, out_file=tmp_path / "out",
                                    schema=None, add_dirs=extra)
    return [command[index + 1] for index, part in enumerate(command) if part == "--add-dir"]


def test_codex_command_never_adds_common_git_dir(settings, repo, monkeypatch, tmp_path):
    other = tmp_path / "scratch"
    other.mkdir()
    common = repo / ".git"
    # The main checkout: nothing equal to, containing or inside the git dir passes, not even its own.
    assert add_dirs_of(settings, monkeypatch, tmp_path, repo, [common, common / "hooks", common / "worktrees",
                                                              repo, repo.parent]) == []
    assert add_dirs_of(settings, monkeypatch, tmp_path, repo, [common, other]) == [str(other)]
    # A linked worktree gets no exception for its own git dir: <common>/worktrees/<name> is inside the common one.
    worktree = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "-b", "linked", str(worktree))
    own = Path(git(worktree, "rev-parse", "--path-format=absolute", "--git-dir"))
    assert own != common.resolve() and own.resolve().is_relative_to(common.resolve())
    attempted = [own, common, common / "worktrees", own / "hooks", own / "commondir", other]
    assert add_dirs_of(settings, monkeypatch, tmp_path, worktree, attempted) == [str(other)]
    assert add_dirs_of(settings, monkeypatch, tmp_path, worktree, [own]) == []
    # Outside a git repository the main checkout's .git is still refused.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert add_dirs_of(settings, monkeypatch, tmp_path, plain, [common, common / "hooks", other]) == [str(other)]


def test_safe_add_dirs_starts_no_git_process_without_add_dirs(settings, repo, monkeypatch):
    def no_git(*args, **kwargs):
        raise AssertionError(f"git was started: {args}")

    monkeypatch.setattr(engines.subprocess, "run", no_git)
    monkeypatch.setattr(engines, "_rev_parse_path", no_git)
    assert engines._safe_add_dirs(settings, repo, []) == []
    assert engines._safe_add_dirs(settings, repo, None) == []  # type: ignore[arg-type]


def test_safe_add_dirs_compares_case_insensitively_on_macos(settings, repo, monkeypatch, tmp_path):
    other = tmp_path / "scratch"
    other.mkdir()
    common = repo / ".git"
    shouted = [repo / ".GIT", repo / ".Git" / "hooks", repo / ".GIT" / "worktrees" / "X",
               repo.parent / repo.name.upper()]
    monkeypatch.setattr(engines, "_case_insensitive", lambda: True)
    assert engines._safe_add_dirs(settings, repo, [*shouted, common, other]) == [other]
    monkeypatch.setattr(engines, "_case_insensitive", lambda: False)  # a case-sensitive file system: other names
    assert engines._safe_add_dirs(settings, repo, [repo / ".GIT", common, other]) == [repo / ".GIT", other]


def test_case_insensitive_only_on_macos(monkeypatch):
    for platform, expected in (("darwin", True), ("linux", False)):
        monkeypatch.setattr(engines.sys, "platform", platform)
        assert engines._case_insensitive() is expected


@pytest.mark.parametrize("tools,available,offered", [
    ("code", True, True), ("edit", True, False), (["exec"], True, True), ("code", False, False),
])
def test_api_role_exec_grant(settings, tmp_path, monkeypatch, tools, available, offered):
    settings.data["roles"]["api_role"] = {
        "engine": "api", "model": "m", "provider": "anthropic", "tools": tools,
    }
    calls = []

    class Shell:
        def unavailable(self):
            return "" if available else "no sandbox"

        def execute(self, command, timeout):
            calls.append((command, timeout))
            return "exit code 2", False

        def check_handover(self):
            if len(calls) == 2:
                raise engines.WorkerBlocked("changed")

    class Provider:
        kind = name = "anthropic"

        def complete(self, *, messages, tools, **kwargs):
            assert ("exec" in [spec.name for spec in tools]) == offered
            if offered and messages[-1].role == "user":
                call = providers.ToolCall("x", "exec", {"command": "check"})
                return providers.Reply("", [call], providers.Usage(), "tool_use", "m",
                                       reported_usage={"input": 7, "output": 3, "cached": 0, "total": None})
            if offered:
                assert messages[-1].content == "exit code 2" and not messages[-1].is_error
            return providers.Reply("done", [], providers.Usage(), "end", "m")

    monkeypatch.setattr(engines, "api_provider", lambda *args: Provider())
    result = engines.run_role(settings, "api_role", "check", log_dir=tmp_path, shell=Shell())
    assert result.ok and calls == ([("check", 120)] if offered else [])
    if offered:
        with pytest.raises(engines.WorkerBlocked) as stop:  # before the model sees the result
            engines.run_role(settings, "api_role", "check", log_dir=tmp_path, shell=Shell())
        assert len(calls) == 2 and engines.quota_tokens(stop.value.usage) == 10
