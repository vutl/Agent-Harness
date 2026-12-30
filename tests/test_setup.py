import json
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent_harness import cli, config, setup


def fake_home(tmp_path):
    home = tmp_path / "home"
    for name in (".codex", ".codex-work", ".codex-broken"):
        (home / name).mkdir(parents=True)
    (home / ".codex" / "auth.json").write_text("{}")
    (home / ".codex-work" / "auth.json").write_text("{}")
    return home


def detected(tmp_path, *, codex=True, gateway=True, env=None, monkeypatch=None):
    home = fake_home(tmp_path) if codex else tmp_path / "empty"
    if monkeypatch:
        monkeypatch.setattr(setup.Path, "home", classmethod(lambda cls: home))
    return setup.detect(home=home, env=env or {}, which=lambda name: name == "codex",
                        probe=lambda port, path: gateway and port == 20128,
                        models=lambda provider, key: {"9router": ["cx/gpt-6-luna", "cx/gpt-6.1-sol", "text-embed-3"],
                                                      "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5"]}
                        .get(provider.name, []))


def test_detect_logins_gateways_and_keys(tmp_path):
    found = detected(tmp_path, env={"ANTHROPIC_API_KEY": "k", "GOOGLE_API_KEY": ""})
    assert [name for name, _ in found.codex_homes] == ["default", "work"]       # no auth.json: not a login
    assert [p.name for p in found.providers] == ["9router", "anthropic"]
    assert found.providers[0].base_url == "http://127.0.0.1:20128/v1" and found.providers[0].billing == "subscription"
    assert found.codex_cli and not found.claude_cli


def test_preferred_model_skips_non_chat_models():
    assert setup.preferred_model("openai", ["text-embed-3", "cx/gpt-6-luna", "cx/gpt-6.1-sol"]) == "cx/gpt-6.1-sol"
    assert setup.preferred_model("anthropic", ["claude-haiku-5-5", "claude-sonnet-5-5"]) == "claude-sonnet-5-5"
    assert setup.preferred_model("gemini", []) == ""


def test_proposal_with_codex_adds_api_fallbacks(tmp_path, monkeypatch):
    found = detected(tmp_path, monkeypatch=monkeypatch)
    blocks = dict(setup.propose(found, lambda question, default: default if "key" not in question else "ROUTER_KEY"))
    text = "\n\n".join(blocks.values())
    data = tomllib.loads(text)
    assert [a["codex_home"] for a in data["accounts"]] == ["~/.codex", "~/.codex-work"]
    assert data["providers"]["9router"] == {"kind": "openai", "base_url": "http://127.0.0.1:20128/v1",
                                            "billing": "subscription", "api_key_env": "ROUTER_KEY"}
    assert data["chat"] == {"provider": "9router", "model": "cx/gpt-6.1-sol"}
    assert data["roles"]["executor"] == {"fallback": "executor_api"}
    assert data["roles"]["executor_api"]["engine"] == "api" and data["roles"]["executor_api"]["tools"] == "edit"


def test_proposal_without_codex_runs_every_role_on_the_api(tmp_path):
    found = detected(tmp_path, codex=False, gateway=False, env={"ANTHROPIC_API_KEY": "k"})
    data = tomllib.loads("\n\n".join(text for _key, text in setup.propose(found, lambda q, d: d)))
    assert "accounts" not in data and data["chat"]["model"] == "claude-sonnet-5-5"
    assert data["providers"]["anthropic"]["api_key_env"] == "ANTHROPIC_API_KEY"
    assert all(role["engine"] == "api" and role["provider"] == "anthropic" for role in data["roles"].values())
    assert data["roles"]["planner"]["tools"] == "read"


def test_nothing_found_explains_what_to_do(tmp_path):
    found = setup.Detected([], False, False, [])
    assert "No model access found" in setup.propose(found, lambda q, d: d)[0][1]


def test_existing_config_is_appended_to_never_rewritten(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    original = ('[[accounts]]\nname = "mine"\ncodex_home = "~/.codex-mine"\n\n'
                '[roles.executor]\nfallback = "my_role"\n')
    path.write_text(original)
    blocks = setup.propose(detected(tmp_path, monkeypatch=monkeypatch), lambda q, d: d)
    written = setup.write_user_config(path, blocks, lambda body: True)
    text = path.read_text()
    assert text.startswith(original) and "added by `ah init`" in text
    data = tomllib.loads(text)
    assert [a["name"] for a in data["accounts"]] == ["mine"]           # accounts left alone
    assert data["roles"]["executor"] == {"fallback": "my_role"}         # the user's role wins
    assert "roles.executor" not in written and "providers.9router" in written
    assert "roles.executor_api" not in written          # executor already has the user's fallback
    assert "roles.planner_api" in written and data["roles"]["planner"] == {"fallback": "planner_api"}
    assert setup.write_user_config(path, blocks, lambda body: True) == []   # idempotent
    declined = tmp_path / "new.toml"
    assert setup.write_user_config(declined, blocks, lambda body: False) == [] and not declined.exists()


@pytest.mark.outside_sandbox("a server on localhost")
def test_list_models_reads_an_openai_compatible_endpoint():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"data": [{"id": "m1"}, {"id": "m2"}]}).encode()
            self.send_response(200 if self.path == "/v1/models" else 404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        provider = setup.Provider("x", "openai", f"http://127.0.0.1:{port}/v1", "local")
        assert setup.list_models(provider) == ["m1", "m2"]
        assert setup.gateway_reachable(port, "/v1") and setup.gateway_reachable(port, "/nope")   # 404 still answers
    finally:
        server.shutdown()
    assert not setup.gateway_reachable(port, "/v1")


def test_init_machine_writes_user_config_and_doctor_accepts_api_only(repo, isolated_home, monkeypatch, capsys):
    found = detected(repo.parent, codex=False, gateway=False, env={"ANTHROPIC_API_KEY": "k"})
    monkeypatch.setattr(setup, "detect", lambda **kwargs: found)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(cli, "_has_cli", lambda name: False)
    assert cli.main(["init", "--machine", "--yes"]) == 0
    data = tomllib.loads((isolated_home / "config.toml").read_text())
    assert data["chat"] == {"provider": "anthropic", "model": "claude-sonnet-5-5"}
    capsys.readouterr()
    monkeypatch.setattr(cli, "binary", lambda s, name: (_ for _ in ()).throw(FileNotFoundError(f"no {name}")))
    cli.cmd_doctor(None, config.load(repo))
    out = capsys.readouterr().out
    assert "– codex CLI not installed (optional" in out and "✓ provider anthropic (anthropic): key found" in out


@pytest.mark.parametrize("flags", [["--machine", "--project"]])
def test_init_scopes_are_exclusive(flags):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["init", *flags])


def test_subscription_gateways_come_before_api_keys_and_local_models(tmp_path):
    found = setup.detect(home=tmp_path, env={"OPENAI_API_KEY": "k"}, which=lambda name: False,
                         probe=lambda port, path: port in (20128, 11434), models=lambda provider, key: [])
    assert [p.name for p in found.providers] == ["9router", "openai", "ollama"]


def test_key_from_a_dotenv_file(tmp_path, monkeypatch):
    found = detected(tmp_path, monkeypatch=monkeypatch)
    answers = lambda question, default: "~/app/.env:ROUTER_KEY" if "key" in question else default  # noqa: E731
    data = tomllib.loads("\n\n".join(text for _key, text in setup.propose(found, answers)))
    assert data["providers"]["9router"]["token_file"] == "~/app/.env"
    assert data["providers"]["9router"]["token_key"] == "ROUTER_KEY"
