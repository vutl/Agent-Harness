"""Events, memory, sessions and deferred approvals: the core of the always-on service."""


import pytest

from agent_harness.core.agent import Agent
from agent_harness.core.events import MAX_ATTEMPTS, EventStore
from agent_harness.core.memory import Memory, MemoryError
from agent_harness.core.providers import Message, Reply, ToolCall, Usage
from agent_harness.core.session import SUMMARY_PREFIX, SessionStore, compact, split_point
from agent_harness.core.tools import Context, tool_set


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_inbox_dedupes_batches_by_session_and_leases(tmp_path):
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    assert store.put("ci_failed", {"pr": 1}, dedupe="ci:1:abc") is not None
    assert store.put("ci_failed", {"pr": 1}, dedupe="ci:1:abc") is None          # seen by the next poll
    store.put("message", {"text": "a"}, session="chat")
    store.put("message", {"text": "b"}, session="chat")
    first = store.claim("w1")
    assert [e.kind for e in first] == ["ci_failed"]
    batch = store.claim("w1")
    assert [e.payload["text"] for e in batch] == ["a", "b"]                         # one run for the burst
    assert store.claim("w2") == []
    clock.now += 10_000                                                              # worker died: lease expires
    again = store.claim("w2")
    assert {e.kind for e in again} == {"ci_failed"} or {e.kind for e in again} == {"message"}
    store.finish(again)


def test_failed_events_retry_then_give_up(tmp_path):
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    store.put("x")
    for attempt in range(MAX_ATTEMPTS):
        events = store.claim("w")
        assert events and events[0].attempts == attempt + 1
        store.fail(events, "boom", retry_in=60)
        assert store.claim("w") == []                                               # not before retry_in
        clock.now += 61
    assert store.events(status="failed")[0]["result"] == "boom"


def test_timers_fire_once_per_due_time(tmp_path):
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    store.schedule("nightly", "message", {"text": "check deps"}, every=3600, session="chat")
    store.schedule("once", "message", {"text": "follow up"}, at=clock.now + 30)
    with pytest.raises(ValueError):
        store.schedule("spam", "message", every=5)
    assert store.fire_due() == 0
    clock.now += 7300                                                                # two periods missed
    assert store.fire_due() == 2                                                     # nightly once, once once
    assert store.fire_due() == 0
    assert [t["name"] for t in store.timers()] == ["nightly"]
    assert store.timers()[0]["next_due"] > clock.now
    assert store.next_wake() is not None


def test_approval_answer_becomes_one_inbox_event(tmp_path):
    store = EventStore(tmp_path / "e.db")
    approval = store.request_approval("ci:repo:7", "push", "Push the CI fix to PR #7", {"summary": "1 file"})
    note = store.notifications(unseen=True)[0]
    assert note["kind"] == "approval" and approval in note["title"] and "ah approve" in note["body"]
    assert store.decide(approval, True)
    assert not store.decide(approval, False)                                         # answered once
    event = store.claim("w")[0]
    assert event.kind == "approval" and event.session == "ci:repo:7" and event.payload["approved"] is True
    assert store.approvals()[:1] == []


def test_memory_index_is_sorted_and_bounded(tmp_path):
    memory = Memory(tmp_path / "memory")
    memory.write("use-uv", "Run tests with uv", "Use `uv run pytest`, not plain pytest.")
    memory.write("api-limits", "Gemini free tier limits", "15 requests per minute.")
    assert memory.index_text().splitlines()[1:] == ["- api-limits — Gemini free tier limits",
                                                     "- use-uv — Run tests with uv"]
    assert "uv run pytest" in memory.read("use-uv")
    with pytest.raises(MemoryError):
        memory.write("Bad Name", "x", "y")
    with pytest.raises(MemoryError):
        memory.write("huge", "x", "y" * 5000)
    assert memory.forget("use-uv") and "use-uv" not in memory.entries()
    assert (tmp_path / "memory" / ".gitignore").read_text().strip().endswith("*")     # local unless shared
    Memory(tmp_path / "team", shared=True).write("x", "d", "t")
    assert not (tmp_path / "team" / ".gitignore").exists()
    memory.progress("fix ci #7", "tests pass locally")
    assert memory.progress("fix ci #7") == "tests pass locally"


def test_sessions_round_trip_and_compaction_keeps_tool_groups(tmp_path):
    messages = [Message("user", "goal " * 400)]
    for i in range(6):
        call = ToolCall(f"c{i}", "read", {"path": f"f{i}.py"})
        messages += [Message("assistant", "reading", tool_calls=[call]),
                     Message("tool", "x" * 2000, tool_call_id=call.id, tool_name="read")]
    store = SessionStore(tmp_path / "sessions")
    store.save("chat:1", messages, {"step": 2})
    loaded, state = store.load("chat:1")
    assert loaded == messages and state == {"step": 2}
    cut = split_point(messages, 3)
    assert messages[cut].role == "assistant"

    class Summariser:
        def complete(self, **kwargs):
            return Reply("Goal: fix f0-f3.", [], Usage(input_tokens=10, output_tokens=5), "end", "m")

    compacted, used = compact(messages, Summariser(), "m", limit_tokens=500, keep_last=3)
    assert compacted[0].content.startswith(SUMMARY_PREFIX) and compacted[0].role == "user"
    assert compacted[1].role == "assistant" and used.output_tokens == 5
    assert compact(messages, Summariser(), "m", limit_tokens=10**9)[0] is messages


class Scripted:
    """A provider that asks to push, then finishes."""

    def __init__(self):
        self.calls = 0

    def complete(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return Reply("pushing", [ToolCall("p1", "bash", {"command": "git push origin main"}),
                                     ToolCall("s1", "bash", {"command": "git status"})], Usage(), "tool_use", "m")
        return Reply("done", [], Usage(), "end", "m")


def test_deferred_approval_saves_the_turn_and_resumes_it(tmp_path):
    provider = Scripted()
    ctx = Context(root=tmp_path, defer=True)
    agent = Agent(provider, "m", "sys", tool_set("edit"), ctx)
    messages = [Message("user", "push it")]
    result = agent.run(messages)
    assert result.stop == "approval" and result.pending.call.id == "p1" and provider.calls == 1
    assert not any(m.role == "tool" for m in messages)          # nothing ran before the answer
    ctx.denied.add("p1")
    result = agent.run(messages)
    assert result.stop == "done" and provider.calls == 2
    tools = [m for m in messages if m.role == "tool"]
    assert [m.tool_call_id for m in tools] == ["p1", "s1"] and "declined" in tools[0].content


def test_memory_tools_need_a_memory(tmp_path):
    from agent_harness.core.tools import run_tool

    ctx = Context(root=tmp_path, memory=Memory(tmp_path / "m"))
    tools = tool_set("assistant")
    out, err = run_tool(ctx, ToolCall("1", "memory_write", {"name": "x", "description": "d", "text": "t"}), tools)
    assert not err and run_tool(ctx, ToolCall("2", "memory_read", {"name": "x"}), tools) == ("t\n", False)
    out, err = run_tool(Context(root=tmp_path), ToolCall("3", "memory_read", {"name": "x"}), tools)
    assert err and "no project memory" in out
