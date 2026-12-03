"""A scheduled task in an application, using only agent_harness.core.

    python examples/scheduled_task.py --db /tmp/events.db --demo    # fire once now, print, exit
    python examples/scheduled_task.py --db /tmp/events.db            # every 7 days until Ctrl-C

The application owns the work (here a stand-in ``run_digest``); the core owns when it runs, the
retries, and the notices. The timer and its events live in one SQLite file, so a restart picks up
where it stopped and a missed run fires once when the process is back.
"""

from __future__ import annotations

import argparse
import threading
import time

from agent_harness.core import Event, EventStore, Worker

WEEK = 7 * 86400


def run_digest(store: EventStore, events: list[Event]) -> str:
    topic = events[-1].payload["topic"]
    # A real application starts its own job here: a research run, a report, a model call.
    print(f"digest ran for: {topic}")
    store.notify("outcome", "Digest ready", f"Weekly digest on {topic}")
    return f"digest: {topic}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--topic", default="graph neural networks")
    parser.add_argument("--demo", action="store_true", help="fire once now and exit")
    args = parser.parse_args()

    store = EventStore(args.db)
    if args.demo:
        store.schedule("digest", "digest", {"topic": args.topic}, at=time.time())
    else:
        store.schedule("digest", "digest", {"topic": args.topic}, every=WEEK)
    worker = Worker(store, {"digest": lambda events: run_digest(store, events)})

    if args.demo:
        while not worker.tick():
            time.sleep(0.05)
    else:
        stop = threading.Event()
        try:
            worker.run(stop)
        except KeyboardInterrupt:
            stop.set()
    for note in store.notifications(unseen=True, mark_seen=True):
        print(f"outbox: {note['title']}: {note['body']}")


if __name__ == "__main__":
    main()
