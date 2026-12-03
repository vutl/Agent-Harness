"""The library surface: the stable names, the worker, and the scheduled-task example an app copies."""

import inspect
import re
import runpy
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
