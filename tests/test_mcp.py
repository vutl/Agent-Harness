import io
import json
import sys
import time

from agent_harness import config, jobs, mcp


def rpc(method, params=None, msg_id=1):
    return {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}


def call(name, **arguments):
    return mcp.handle(rpc("tools/call", {"name": name, "arguments": arguments}))["result"]


def test_handshake_and_tool_list():
    init = mcp.handle(rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "t", "version": "1"}}))["result"]
    assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"]
    assert mcp.handle(rpc("initialize", {"protocolVersion": "1999-01-01"}))["result"]["protocolVersion"] \
        == mcp.PROTOCOL_VERSIONS[0]
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = {tool["name"] for tool in mcp.handle(rpc("tools/list"))["result"]["tools"]}
    assert {"harness_do", "harness_run", "harness_usage"} <= names
    assert not names & {"harness_ship", "harness_merge"}
    # The always-on service is reachable, but approvals stay with the user (ah approve), never another agent.
    assert {"harness_notifications", "harness_send"} <= names and not {n for n in names if "approve" in n}
    assert mcp.handle(rpc("nope"))["error"]["code"] == -32601
    assert mcp.handle(rpc("tools/call", {"name": "harness_ship"}))["error"]["code"] == -32602


def test_serve_speaks_line_delimited_json():
    stdin = io.StringIO(json.dumps(rpc("ping", msg_id=7)) + "\n\nnot json\n"
                        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    stdout = io.StringIO()
    mcp.serve(stdin, stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines == [{"jsonrpc": "2.0", "id": 7, "result": {}},
                     {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}]


def test_quick_tools_return_text(repo):
    status = call("harness_status", repo=str(repo))
    assert not status["isError"] and "roles:" in status["content"][0]["text"]
    usage = call("harness_usage", repo=str(repo), since="all")
    assert "no calls recorded" in usage["content"][0]["text"]
    missing = call("harness_run", repo=str(repo), run_id="nothing")
    assert missing["isError"] and "no run or job" in missing["content"][0]["text"]
    assert call("harness_run", repo=str(repo), run_id="../etc")["isError"]
    assert call("harness_status", repo="/no/such/dir")["isError"]


def test_do_starts_one_background_job_at_a_time(repo, monkeypatch):
    started = []

    def fake_start(settings, job_id, kind, argv, *, cwd):
        started.append((job_id, kind, argv))
        return {}
    monkeypatch.setattr(jobs, "start", fake_start)
    result = call("harness_do", repo=str(repo), task="add a feature", plan="1. do it", research=False)
    assert not result["isError"] and "started do run do-" in result["content"][0]["text"]
    job_id, kind, argv = started[0]
    assert kind == "do" and argv[:3] == [sys.executable, "-m", "agent_harness.cli"]
    assert {"--task", "--plan", "--no-research", "--run-id", job_id} <= set(argv)
    settings = config.load(repo)
    assert (settings.state_dir / "tasks" / f"{job_id}.md").read_text() == "add a feature"
    monkeypatch.setattr(jobs, "running", lambda s, kinds=(): [{"id": "do-1", "kind": "do"}])
    busy = call("harness_research", repo=str(repo), question="q")
    assert busy["isError"] and "already running" in busy["content"][0]["text"]


def wait_for(predicate, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_jobs_run_record_exit_codes_and_cancel(repo):
    settings = config.load(repo)
    jobs.start(settings, "j1", "test", [sys.executable, "-c", "print('hello'); raise SystemExit(3)"], cwd=repo)
    assert wait_for(lambda: jobs.status(settings, "j1")["state"] == "finished")
    done = jobs.status(settings, "j1")
    assert done["exit_code"] == 3 and "hello" in done["log_tail"]
    jobs.start(settings, "j2", "test", [sys.executable, "-c", "import time; time.sleep(60)"], cwd=repo)
    assert jobs.status(settings, "j2")["state"] == "running" and [j["id"] for j in jobs.running(settings)] == ["j2"]
    assert jobs.cancel(settings, "j2")
    assert wait_for(lambda: jobs.status(settings, "j2")["state"] != "running")
    assert jobs.running(settings) == [] and not jobs.cancel(settings, "j2")
    report = call("harness_run", repo=str(repo), run_id="j1")["content"][0]["text"]
    assert "job: finished (exit 3)" in report and "hello" in report
