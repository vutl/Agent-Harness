import datetime as dt
import json

import pytest

from agent_harness import cli, config, engines
from agent_harness.core import usage

PRICES = {"claude-*": {"input": 3.0, "output": 15.0, "cache_read": 0.3, "cache_write": 3.75},
          "claude-opus-*": {"input": 15.0, "output": 75.0, "cache_read": 1.5}}


def test_cost_kinds_and_totals(tmp_path):
    book = usage.Ledger(tmp_path / "u.db")
    api = book.record(prices=PRICES, engine="claude", model="claude-sonnet-x", billing="api",
                      input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=2_000_000, outcome="ok")
    assert api["total_tokens"] == 3_100_000 and api["cost_kind"] == "estimated"
    assert api["cost_usd"] == pytest.approx(3.0 + 1.5 + 0.6)
    # The longest matching glob wins; cache writes fall back to the input price.
    opus = book.record(prices=PRICES, model="claude-opus-9", billing="api", input_tokens=0, output_tokens=0,
                       cache_write_tokens=1_000_000)
    assert opus["cost_usd"] == pytest.approx(15.0)
    sub = book.record(prices=PRICES, model="claude-sonnet-x", billing="subscription", input_tokens=10,
                      output_tokens=10, reported_cost_usd=0.5)
    assert (sub["cost_usd"], sub["cost_kind"], sub["list_cost_usd"]) == (0.0, "subscription", 0.5)
    reported = book.record(model="m", billing="api", reported_cost_usd=0.25, input_tokens=1, output_tokens=1)
    assert reported["cost_kind"] == "reported"
    # Codex-style totals without a breakdown and no price: unknown, never zero.
    unknown = book.record(model="gpt-x", billing="api", total_tokens=5000)
    assert unknown["cost_usd"] is None and unknown["cost_kind"] == "unknown"
    with pytest.raises(TypeError):
        book.record(model="m", input_tokns=1)


def test_summary_groups_filters_and_cache_hit_rate(tmp_path):
    book = usage.Ledger(tmp_path / "u.db")
    book.record(role="planner", engine="claude", model="claude-a", route="r1", input_tokens=100,
                cache_read_tokens=900, output_tokens=10, outcome="ok")
    book.record(role="planner", engine="claude", model="claude-a", route="r1", input_tokens=500,
                cache_write_tokens=500, output_tokens=10, outcome="error")
    book.record(role="executor", engine="codex", model="gpt-x", route="acct", total_tokens=7000, outcome="ok",
                billing="subscription")
    rows = {row["role"]: row for row in book.summary(by=["role"])}
    assert rows["planner"]["calls"] == 2 and rows["planner"]["failed_calls"] == 1
    assert rows["planner"]["cache_hit_rate"] == pytest.approx(900 / 2000)
    # Totals-only rows do not dilute the hit rate; they have none.
    assert rows["executor"]["cache_hit_rate"] is None and rows["executor"]["total_tokens"] == 7000
    assert [r["role"] for r in book.summary(by=["role"], model="claude-*")] == ["planner"]
    assert book.spent(since=0, engine="codex") == (7000, 0.0)
    with pytest.raises(ValueError):
        book.summary(by=["prompt"])


def test_v01_call_log_is_imported_once(tmp_path):
    log = tmp_path / "calls.jsonl"
    log.write_text(json.dumps({"ts": "2026-11-14T10:00:00", "project": "p", "role": "planner", "engine": "claude",
                               "model": "m", "account": "claude", "seconds": 3, "ok": True,
                               "rate_limited": False, "input_tokens": 5, "cache_read_input_tokens": 95,
                               "output_tokens": 1, "cost_usd": 0.2}) + "\nnot json\n"
                   + json.dumps({"ts": "2026-11-14T11:00:00", "role": "executor", "engine": "codex", "model": "g",
                                 "account": "a", "seconds": 9, "ok": False, "rate_limited": True,
                                 "tokens": 1234}) + "\n")
    book = usage.Ledger(tmp_path / "u.db")
    assert book.import_jsonl(log, billing_for=lambda old: "subscription") == 2
    assert book.import_jsonl(log) == 0
    # An older harness still appending: only the new complete line is read.
    with open(log, "a") as handle:
        handle.write(json.dumps({"ts": "2026-11-14T12:00:00", "role": "r", "engine": "codex", "model": "g",
                                 "account": "a", "ok": True, "tokens": 1}) + "\n" + '{"ts": "2026-11-14T1')
    assert book.import_jsonl(log) == 1 and book.import_jsonl(log) == 0
    rows = book.rows()
    assert [r["outcome"] for r in rows] == ["ok", "rate_limited", "ok"]
    assert rows[0]["cache_read_tokens"] == 95 and rows[0]["total_tokens"] == 101
    assert rows[0]["cost_usd"] == 0.0 and rows[0]["list_cost_usd"] == 0.2
    assert rows[1]["total_tokens"] == 1234


def test_periods():
    noon = dt.datetime(2026, 12, 31, 12).timestamp()
    assert usage.period_start("day", noon) == dt.datetime(2026, 12, 31).timestamp()
    assert usage.period_start("week", noon) == dt.datetime(2026, 12, 28).timestamp()   # Monday
    assert usage.period_end("month", noon) == dt.datetime(2027, 1, 1).timestamp()
    assert usage.since_timestamp("7d", noon) == dt.datetime(2026, 12, 25).timestamp()
    assert usage.since_timestamp("all") is None
    with pytest.raises(ValueError):
        usage.period_start("year")


def _write_user_config(home, text):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(text)


def test_exhausted_budget_stops_a_claude_role_before_the_call(repo, isolated_home, monkeypatch, capsys):
    _write_user_config(isolated_home, '[[budgets]]\nengine = "claude"\nperiod = "day"\ntokens = 1000\n')
    settings = config.load(repo)
    monkeypatch.setattr(engines, "_warned", set())
    book = engines.ledger(settings)
    book.record(engine="claude", role="x", total_tokens=850)
    assert engines.over_budget(settings, {"engine": "claude", "route": "claude"}) is None
    assert "budget warning: 85%" in capsys.readouterr().err
    book.record(engine="claude", role="x", total_tokens=200)
    monkeypatch.setattr(engines, "run_cli", lambda *a, **k: pytest.fail("called past the budget"))
    with pytest.raises(engines.BudgetExhausted, match="budget reached"):
        engines.run_claude(settings, "reviewer_claude", "p", cwd=repo, log_dir=repo / "logs")
    # Other engines are not covered by this budget.
    assert engines.over_budget(settings, {"engine": "codex", "route": "a"}) is None


@pytest.mark.parametrize("existing", [False, True])
def test_budget_hit_leaves_account_state_untouched(settings, monkeypatch, tmp_path, existing):
    now = 1800000000.0
    monkeypatch.setattr(engines.time, "time", lambda: now)
    settings.data["budgets"] = [{"role": "reviewer", "tokens": 1}]
    engines.ledger(settings).record(role="reviewer", engine="codex", route="a", ts=now, total_tokens=1)
    state = settings.user_state_dir / "accounts.json"
    original = b'{ "a": { "last_used": 12 } }\n'
    if existing:
        state.write_bytes(original)
    monkeypatch.setattr(engines, "accounts", lambda *args: pytest.fail("selected an account"))
    monkeypatch.setattr(engines, "run_cli", lambda *args, **kwargs: pytest.fail("dispatched past budget"))
    with pytest.raises(engines.BudgetExhausted) as stop:
        engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path)
    assert stop.value.scope == "role=reviewer" and stop.value.period_end == usage.period_end("day", now)
    if existing:
        assert state.read_bytes() == original
    else:
        assert not state.exists()


@pytest.mark.parametrize("reversed_order", [False, True])
@pytest.mark.parametrize(("role_opt_in", "route_opt_in"), [(True, False), (False, True), (True, True), (None, True)])
def test_budget_fallback_requires_opt_in(settings, monkeypatch, tmp_path, reversed_order, role_opt_in, route_opt_in):
    budgets = [{"role": "reviewer", "tokens": 1}, {"route": "a", "tokens": 1, "fallback": route_opt_in}]
    if role_opt_in is not None:
        budgets[0]["fallback"] = role_opt_in
    settings.data["budgets"] = budgets[::-1] if reversed_order else budgets
    engines.ledger(settings).record(role="reviewer", engine="codex", route="a", total_tokens=1)
    monkeypatch.setattr(engines, "accounts", lambda *args: [{"name": "a", "codex_home": "/example/a"}])
    monkeypatch.setattr(engines, "binary", lambda settings, name: f"/bin/{name}")
    calls = []

    def run_cli(command, prompt, **kwargs):
        calls.append(command[0])
        return "fallback reply", "", 0

    monkeypatch.setattr(engines, "run_cli", run_cli)
    if role_opt_in and route_opt_in:
        assert engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path).role == "reviewer_claude"
        assert calls == ["/bin/claude"]
    else:
        with pytest.raises(engines.BudgetExhausted) as stop:
            engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path)
        assert {"role=reviewer", "route=a"} == set(stop.value.scope.split("; "))
        assert not calls
    assert not (settings.user_state_dir / "accounts.json").exists()


def test_codex_selects_least_recent_budget_eligible_route(settings, monkeypatch, tmp_path):
    settings.data["budgets"] = [{"route": "a", "tokens": 1}]
    engines.ledger(settings).record(role="reviewer", engine="codex", route="a", total_tokens=1)
    state = settings.user_state_dir / "accounts.json"
    state.write_text('{"a":{"last_used":1},"b":{"last_used":3},"c":{"last_used":2}}')
    monkeypatch.setattr(engines, "accounts", lambda *args: [
        {"name": name, "codex_home": f"/example/{name}"} for name in ("a", "b", "c")])
    monkeypatch.setattr(engines, "binary", lambda settings, name: f"/bin/{name}")
    calls = []

    def run_cli(command, prompt, *, env, **kwargs):
        calls.append(env["CODEX_HOME"])
        from pathlib import Path
        Path(command[command.index("-o") + 1]).write_text("done")
        return "", "", 0

    monkeypatch.setattr(engines, "run_cli", run_cli)
    result = engines.run_role(settings, "reviewer", "prompt", log_dir=tmp_path)
    assert result.ok and result.account == "c" and calls == ["/example/c"]
    assert json.loads(state.read_text())["a"] == {"last_used": 1}


def test_api_budget_stops_dispatch(settings, monkeypatch, tmp_path):
    from agent_harness.core import providers

    settings.data["roles"]["model_gm"] = {"engine": "api", "provider": "gemini", "model": "model"}
    settings.data["budgets"] = [{"model": "model", "tokens": 1}]
    engines.ledger(settings).record(model="model", route="gemini", total_tokens=1)

    def no_transport(*args):
        pytest.fail("called provider past the budget")

    provider = providers.GeminiProvider("gemini", base_url="https://example.invalid", transport=no_transport)
    monkeypatch.setattr(engines, "api_provider", lambda *args: provider)
    with pytest.raises(engines.BudgetExhausted, match="model=model"):
        engines.run_role(settings, "model_gm", "prompt", log_dir=tmp_path)


def test_claude_call_is_recorded_with_billing(repo, isolated_home, monkeypatch):
    _write_user_config(isolated_home, '[gateways.router]\nbase_url = "http://127.0.0.1:1"\nbilling = "subscription"\n'
                                      '[roles.gw]\nengine = "claude"\ngateway = "router"\nmodel = "claude-x"\n')
    settings = config.load(repo)
    raw = json.dumps({"result": "fine " * 100, "is_error": False, "total_cost_usd": 0.3,
                      "usage": {"input_tokens": 20, "cache_read_input_tokens": 80, "output_tokens": 5}})
    monkeypatch.setattr(engines, "binary", lambda s, name: f"/bin/{name}")   # CI has no claude CLI
    monkeypatch.setattr(engines, "run_cli", lambda *a, **k: (raw, "", 0))
    engines.run_claude(settings, "gw", "p", cwd=repo, log_dir=repo / "runs" / "r1")
    row = engines.ledger(settings).rows()[-1]
    assert (row["route"], row["billing"], row["session"], row["outcome"]) == ("gateway:router", "subscription",
                                                                               "r1", "ok")
    assert (row["cache_read_tokens"], row["cost_usd"], row["list_cost_usd"]) == (80, 0.0, 0.3)


def test_usage_command_prints_totals_and_json(repo, capsys):
    settings = config.load(repo)
    engines.ledger(settings).record(role="planner", engine="claude", model="m", input_tokens=10,
                                    cache_read_tokens=30, output_tokens=2, outcome="ok")
    assert cli.main(["usage", "--by", "role,model"]) == 0
    out = capsys.readouterr().out
    assert "planner" in out and "75%" in out
    assert cli.main(["usage", "--format", "json", "--since", "all"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["calls"] == 1
    assert cli.main(["status"]) == 0
    assert "today:" in capsys.readouterr().out
