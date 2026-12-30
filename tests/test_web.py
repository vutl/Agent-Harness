"""The web chat over HTTP: a real server on a free port, the service driven tick by tick.

Phase 3 is done when a user with only an API key sets it up, chats, approves and ships a PR from
the browser; these tests walk that path through the API the page uses (tests/test_web_page.py is
not needed: the page only renders what this API returns).
"""

import json
import stat
import urllib.error
import urllib.request

import pytest
from test_serve import Editor, FakeGh, remote  # noqa: F401  (fixtures used by name)

from agent_harness import serve, web
from conftest import git


def call(base, path, *, token="", body=None, host=None, content_type="application/json"):
    request = urllib.request.Request(base + path, method="POST" if body is not None else "GET",
                                     data=None if body is None else json.dumps(body).encode())
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    if body is not None:
        request.add_header("Content-Type", content_type)
    if host:
        request.add_header("Host", host)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            raw = response.read()
            is_json = response.headers.get_content_type() == "application/json"
            return response.status, (json.loads(raw) if is_json else raw)
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


@pytest.fixture
def site(settings, remote, monkeypatch):  # noqa: F811
    from agent_harness import ship

    fake = FakeGh(remote)
    created = []

    def gh(*args, cwd=None, check=True, timeout=600):
        if args[:2] == ("pr", "create"):
            created.append(args)
            return serve.subprocess.CompletedProcess(args, 0, "https://github.com/o/r/pull/12\n", "")
        if args[:2] == ("pr", "list"):
            return serve.subprocess.CompletedProcess(args, 0, "[]", "")
        return fake(*args, cwd=cwd, check=check, timeout=timeout)
    monkeypatch.setattr(ship, "gh", gh)
    settings.data["chat"] = {"provider": "anthropic", "model": "claude-test", "permissions": {"write": "allow"}}
    provider = Editor()
    svc = serve.Service(settings, provider_factory=lambda: (provider, "m"), desktop=None, log=lambda _: None,
                        gh=lambda *a, **k: serve.subprocess.CompletedProcess(a, 0, "[]", ""))
    svc.reload = lambda: None                      # keep the test settings
    app = web.WebApp(svc, list_models=lambda provider, key: ["claude-test", "claude-other"] if key == "sk-good" else [])
    server, url = web.start(app, port=0)
    base = url.split("/#")[0]
    yield base, app.token, svc, created
    server.shutdown()


def drain(svc):
    while svc.tick():
        pass


@pytest.mark.outside_sandbox("a server on localhost")
def test_the_api_needs_the_token_and_this_host(site):
    base, token, _svc, _ = site
    assert call(base, "/api/state")[0] == 401
    assert call(base, "/api/state", token="wrong")[0] == 401
    assert call(base, "/api/state", token=token, host="evil.example:80")[0] == 403      # DNS rebinding
    status, page = call(base, "/")
    assert status == 200 and b"Agent Harness" in page                                    # the page itself is public
    assert call(base, "/../web.py")[0] == 404 and call(base, "/%2e%2e/web.py")[0] == 404
    assert call(base, "/api/sessions", token=token, body={"text": "hi"}, content_type="text/plain")[0] == 415
    assert call(base, "/api/sessions/..%2f..%2fetc", token=token)[0] in (400, 404)


@pytest.mark.outside_sandbox("a server on localhost")
def test_chat_approve_and_ship_a_pr_from_the_page(site, remote):  # noqa: F811
    base, token, svc, created = site
    status, sent = call(base, "/api/sessions", token=token, body={"text": "add the new behaviour"})
    assert status == 200 and svc.wake.is_set()
    session = sent["session"]
    assert call(base, "/api/state", token=token)[1]["sessions"][0]["busy"] is True
    drain(svc)
    _, shown = call(base, f"/api/sessions/{session}", token=token)
    assert [m["role"] for m in shown["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert shown["messages"][1]["tool_calls"][0]["name"] == "write" and shown["shippable"] is True
    assert "+new behaviour" in call(base, f"/api/sessions/{session}/diff", token=token)[1]["diff"]

    assert call(base, f"/api/sessions/{session}/ship", token=token, body={"title": "Add the behaviour"})[0] == 200
    drain(svc)
    [approval] = call(base, "/api/state", token=token)[1]["approvals"]
    assert approval["action"] == "ship" and "feature.txt" in approval["summary"]
    assert "+new behaviour" in call(base, f"/api/approvals/{approval['id']}/diff", token=token)[1]["diff"]
    assert not created                                                       # nothing before the approval
    assert call(base, f"/api/approvals/{approval['id']}", token=token, body={"approve": True})[0] == 200
    assert call(base, f"/api/approvals/{approval['id']}", token=token, body={"approve": True})[0] == 409
    drain(svc)
    state = call(base, "/api/state", token=token)[1]
    assert not state["approvals"] and created
    assert any(n["title"] == "PR opened: Add the behaviour" and "pull/12" in n["body"] for n in state["notifications"])
    branch = call(base, f"/api/sessions/{session}", token=token)[1]["branch"]
    assert git(remote, "show", f"{branch}:feature.txt") == "new behaviour"


@pytest.mark.outside_sandbox("a server on localhost")
def test_the_http_endpoint_cannot_approve_host_tests_or_a_chat_shell_command(site):
    """A script or a browser tab that has the token still cannot approve code that runs on the host: 403 with the
    command that does it, nothing changes, and the approval can still be declined."""
    base, token, svc, _ = site
    host_tests = svc.store.request_approval("run:http", "host_tests", "Run host tests",
                                            {"command": "c", "summary": "s"})
    bash = svc.store.request_approval("chat-http", "tool", "bash: touch x", {"call_id": "c1", "tool": "bash"})
    for approval in (host_tests, bash):
        for body in ({"approve": True}, {"approve": True, "confirm": approval}):
            status, refused = call(base, f"/api/approvals/{approval}", token=token, body=body)
            assert status == 403 and f"approve from a terminal: ah approve {approval}" in refused["error"]
        assert svc.store.approval(approval)["status"] == "pending"
    state = call(base, "/api/state", token=token)[1]
    assert {a["id"]: a["terminal_only"] for a in state["approvals"]} == {host_tests: True, bash: True}
    assert call(base, f"/api/approvals/{bash}", token=token, body={"approve": False})[0] == 200
    assert svc.store.approval(bash)["status"] == "denied"


@pytest.mark.outside_sandbox("a server on localhost")
def test_setup_checks_the_key_stores_it_privately_and_never_returns_it(site, isolated_home):
    base, token, svc, _ = site
    status, error = call(base, "/api/setup", token=token, body={"provider": "anthropic", "api_key": "sk-bad"})
    assert status == 400 and "did not accept" in error["error"]
    status, result = call(base, "/api/setup", token=token, body={"provider": "anthropic", "api_key": "sk-good"})
    assert status == 200 and result["models"] == ["claude-test", "claude-other"]
    keys = isolated_home / "keys.env"
    assert keys.read_text() == "ANTHROPIC_API_KEY=sk-good\n"
    assert stat.S_IMODE(keys.stat().st_mode) == 0o600
    config = (isolated_home / "config.toml").read_text()
    assert 'token_file = "' + str(keys) + '"' in config and "sk-good" not in config
    for path in ("/api/setup", "/api/state"):
        assert "sk-good" not in json.dumps(call(base, path, token=token)[1])
    web.save_key("ANTHROPIC_API_KEY", "sk-newer", isolated_home)
    assert keys.read_text() == "ANTHROPIC_API_KEY=sk-newer\n"                 # replaced, not appended


@pytest.mark.outside_sandbox("a server on localhost")
def test_a_message_waits_for_setup(site):
    base, token, svc, _ = site
    svc.settings.data["chat"] = {}
    status, error = call(base, "/api/sessions", token=token, body={"text": "hello"})
    assert status == 409 and "Setup" in error["error"]
