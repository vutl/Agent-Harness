"""The library surface: the stable names, the worker, and the scheduled-task example an app copies."""

import inspect
import re
import runpy
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

import agent_harness.core as core
from agent_harness.core import MAX_ATTEMPTS, EventStore, Worker

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_the_stable_api_is_exactly_what_the_docs_list():
    # Adding a name is a minor release; removing or renaming one breaks applications (docs/LIBRARY.md).
    documented = (ROOT / "docs" / "LIBRARY.md").read_text()
    for name in core.__all__:
        assert getattr(core, name) is not None
        assert re.search(rf"`{name}[`(]", documented), f"{name} is exported but not documented"
    assert set(inspect.signature(EventStore.schedule).parameters) >= {"name", "event_kind", "payload", "at", "every",
                                                                       "start", "session"}
    assert set(inspect.signature(Worker).parameters) >= {"store", "handlers", "owner", "retry_in", "log"}


def test_a_repeating_timer_can_start_at_a_chosen_time(tmp_path):
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    store.schedule("weekly", "digest", {"topic": "t"}, every=7 * 86400, start=clock.now + 60)
    assert store.timer("weekly")["next_due"] == clock.now + 60 and store.timer("missing") is None
    with pytest.raises(ValueError):
        store.schedule("odd", "digest", at=clock.now + 5, start=clock.now + 60)
    clock.now += 61
    assert store.fire_due() == 1
    assert store.timer("weekly")["next_due"] == 1060 + 7 * 86400


def test_the_worker_routes_events_by_kind_and_gives_up_after_the_last_attempt(tmp_path):
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    seen, handled = [], []
    worker = Worker(store, {"digest": lambda events: seen.append([e.payload for e in events]) or "ok"},
                    retry_in=60, on_handled=handled.append)
    store.schedule("soon", "digest", {"topic": "t"}, at=clock.now + 30)
    assert worker.tick() is False and not seen                                       # nothing due yet
    clock.now += 31
    assert worker.tick() is True and seen == [[{"topic": "t"}]] and len(handled) == 1
    assert store.events(status="done")[0]["result"] == "ok"

    store.put("unknown")
    for _ in range(MAX_ATTEMPTS):
        assert worker.tick() is True
        clock.now += 61
    assert "no handler" in store.events(status="failed")[0]["result"]
    assert store.notifications()[0]["title"] == "unknown gave up"


def test_handlers_may_be_a_function_read_on_every_tick(tmp_path):
    store = EventStore(tmp_path / "e.db")
    table = {}
    worker = Worker(store, lambda: table)
    table["late"] = lambda events: "registered after the worker"
    store.put("late")
    assert worker.tick() and store.events(status="done")[0]["result"] == "registered after the worker"


def test_run_returns_soon_after_stop_and_wakes_for_new_events(tmp_path):
    store = EventStore(tmp_path / "e.db")
    done = threading.Event()
    worker = Worker(store, {"ping": lambda events: done.set()})
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,), kwargs={"max_nap": 30}, daemon=True)
    thread.start()
    time.sleep(0.2)
    store.put("ping")
    worker.wake.set()                                                                # another thread queued work
    assert done.wait(5)
    started = time.time()
    stop.set()
    thread.join(5)
    assert not thread.is_alive() and time.time() - started < 2                       # no 30 s nap at shutdown


def test_the_scheduled_task_example_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["scheduled_task.py", "--db", str(tmp_path / "events.db"), "--demo"])
    runpy.run_path(str(ROOT / "examples" / "scheduled_task.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "digest ran for: graph neural networks" in out and "outbox: Digest ready" in out


@pytest.mark.parametrize("raises", [False, True])
def test_heartbeat_prevents_reclaim_mid_handler(tmp_path, monkeypatch, raises):
    from agent_harness.core import worker as worker_module

    monkeypatch.setattr(worker_module, "HEARTBEAT_SECONDS", 0.01, raising=False)
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    other = EventStore(store.path, clock=clock)
    entered, release, renewed = threading.Event(), threading.Event(), threading.Event()
    handled, threads = [], []
    original = getattr(store, "renew", None)
    def renew(events):
        original(events)
        threads.append(threading.current_thread())
        if store.events()[0]["lease_until"] > 2800:
            renewed.set()
    monkeypatch.setattr(store, "renew", renew, raising=False)
    def handler(events):
        entered.set()
        assert release.wait(5)
        if raises:
            raise ValueError("handler failure")
        return "ok"
    store.put("x")
    worker = Worker(store, {"x": handler}, on_handled=handled.append)
    thread = threading.Thread(target=worker.tick)
    thread.start()
    try:
        assert entered.wait(5)
        clock.now += 1700
        assert renewed.wait(5)
        clock.now += 101
        assert other.claim("second") == []
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and len(handled) == 1
    assert threads and all(not t.is_alive() for t in threads)
    assert store.events()[0]["status"] == ("pending" if raises else "done")


@pytest.mark.parametrize("raises", [False, True])
def test_lost_heartbeat_leaves_completion_to_new_owner(tmp_path, monkeypatch, raises):
    from agent_harness.core import worker as worker_module

    monkeypatch.setattr(worker_module, "HEARTBEAT_SECONDS", 0.01, raising=False)
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    other = EventStore(store.path, clock=clock)
    entered, release, lost = threading.Event(), threading.Event(), threading.Event()
    handled = []
    def renew(events):
        lost.set()
        raise RuntimeError("lost claim")
    monkeypatch.setattr(store, "renew", renew, raising=False)
    def handler(events):
        entered.set()
        assert release.wait(5)
        if raises:
            raise ValueError("old handler failed")
        return "old owner"
    store.put("x")
    for _ in range(MAX_ATTEMPTS - 1):
        store.fail(store.claim("before"), "before", retry_in=0)
    worker = Worker(store, {"x": handler}, on_handled=handled.append)
    thread = threading.Thread(target=worker.tick)
    thread.start()
    try:
        assert entered.wait(5) and lost.wait(5)
        clock.now += 1800
        current = other.claim("new")
        assert current
        other.finish(current, "new owner")
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not handled
    assert store.events()[0]["result"] == "new owner"
    assert store.notifications() == []


def test_documentation_describes_supported_execution():
    design = (ROOT / "docs" / "DESIGN.md").read_text()
    library = (ROOT / "docs" / "LIBRARY.md").read_text()
    assert "`task`, which starts a subagent" not in design
    assert "Search with subagents" not in design
    assert "optional sandbox uses Seatbelt" not in design
    for text in (design, library):
        assert "renew" in text and "stale" in text
        assert "shell" in text and "timeout" in text


def test_heartbeat_continues_during_completion(tmp_path, monkeypatch):
    from agent_harness.core import worker as worker_module

    monkeypatch.setattr(worker_module, "HEARTBEAT_SECONDS", 0.01)
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    other = EventStore(store.path, clock=clock)
    completing, renewed, release = threading.Event(), threading.Event(), threading.Event()
    handled = []
    original_finish, original_renew = store.finish, store.renew
    def finish(events, result):
        completing.set()
        assert release.wait(5)
        original_finish(events, result)
    def renew(events):
        original_renew(events)
        if store.events()[0]["lease_until"] > 2800:
            renewed.set()
    monkeypatch.setattr(store, "finish", finish)
    monkeypatch.setattr(store, "renew", renew)
    store.put("x")
    worker = Worker(store, {"x": lambda events: "completed"}, on_handled=handled.append)
    thread = threading.Thread(target=worker.tick)
    thread.start()
    try:
        assert completing.wait(5)
        clock.now += 1700
        assert renewed.wait(5)
        clock.now += 101
        assert other.claim("second") == []
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and len(handled) == 1
    assert store.events()[0]["result"] == "completed"


def test_transient_completion_failure_retries_and_stops_heartbeat(tmp_path, monkeypatch):
    from agent_harness.core import worker as worker_module

    monkeypatch.setattr(worker_module, "HEARTBEAT_SECONDS", 0.01)
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    renewed = threading.Event()
    threads, handled, logs = [], [], []
    original_finish, original_renew = store.finish, store.renew
    finishes = 0
    def renew(events):
        original_renew(events)
        threads.append(threading.current_thread())
        renewed.set()
    def finish(events, result):
        nonlocal finishes
        finishes += 1
        if finishes == 1:
            assert renewed.wait(5)
            raise sqlite3.OperationalError("temporary completion failure")
        original_finish(events, result)
    monkeypatch.setattr(store, "renew", renew)
    monkeypatch.setattr(store, "finish", finish)
    store.put("x")
    worker = Worker(store, {"x": lambda events: "completed"}, retry_in=60,
                    on_handled=handled.append, log=logs.append)

    assert worker.tick()
    [event] = store.events()
    assert event["status"] == "pending" and event["attempts"] == 1
    assert event["available_at"] == clock.now + 60
    assert "OperationalError: temporary completion failure" in event["result"]
    assert len(handled) == 1 and any("temporary completion failure" in line for line in logs)
    assert not store.notifications()
    assert threads and all(not thread.is_alive() for thread in threads)

    clock.now += 60
    assert worker.tick()
    [event] = store.events()
    assert event["status"] == "done" and event["result"] == "completed" and event["attempts"] == 2
    assert len(handled) == 2 and finishes == 2
    assert all(not thread.is_alive() for thread in threads)


@pytest.mark.parametrize("raises", [False, True])
def test_expired_worker_cannot_complete_or_report_terminal_failure(tmp_path, raises):
    clock = Clock()
    store = EventStore(tmp_path / "e.db", clock=clock)
    other = EventStore(store.path, clock=clock)
    handled = []
    store.put("x")
    for _ in range(MAX_ATTEMPTS - 1):
        store.fail(store.claim("before"), "before", retry_in=0)
    def handler(events):
        clock.now += 1800
        other.finish(other.claim("new"), "new owner")
        if raises:
            raise ValueError("stale failure")
        return "stale success"
    worker = Worker(store, {"x": handler}, on_handled=handled.append)
    assert worker.tick()
    assert store.events()[0]["result"] == "new owner"
    assert not handled and not store.notifications()
