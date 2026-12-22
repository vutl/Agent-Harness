from pathlib import Path

import pytest

from agent_harness import engines
from agent_harness.config import ConfigError
from agent_harness.core import providers, usage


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


def test_run_cli_returns_output_and_code():
    out, err, code = engines.run_cli(["sh", "-c", "cat; echo oops >&2; exit 3"], "hello", timeout=10)
    assert (out, err.strip(), code) == ("hello", "oops", 3)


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
