"""The worker loop over an :class:`EventStore`: due timers become events, events go to handlers.

An application registers one handler per event kind and runs the worker in a thread::

    store = EventStore(path)
    store.schedule("weekly-digest", "digest", {"topic": "..."}, every=7 * 86400)
    worker = Worker(store, {"digest": run_digest})
    threading.Thread(target=worker.run, args=(stop,), daemon=True).start()

A handler gets the claimed batch (every ready event of one session, or a single event without a
session) and returns a short result string, stored with the events. If it raises, the batch is
retried later; after ``MAX_ATTEMPTS`` it is marked failed and an ``error`` notice goes to the
outbox. Between events the worker sleeps until the next timer is due, so an idle worker makes no
calls of any kind.
"""

from __future__ import annotations

import os
import platform
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from typing import Any

from .events import MAX_ATTEMPTS, ClaimLost, Event, EventStore

Handler = Callable[[list[Event]], Any]
HEARTBEAT_SECONDS = 60


class Worker:
    def __init__(self, store: EventStore, handlers: Mapping[str, Handler] | Callable[[], Mapping[str, Handler]], *,
                 owner: str | None = None, retry_in: float = 300, log: Callable[[str], None] | None = None,
                 on_handled: Callable[[list[Event]], Any] | None = None) -> None:
        """``handlers`` maps event kinds to handlers, or is a function returning that map (read on each tick)."""
        self.store = store
        self._handlers = handlers
        self.owner = owner or f"{platform.node()}:{os.getpid()}:{id(self):x}"
        self.retry_in = retry_in
        self.log = log or (lambda _line: None)
        self.on_handled = on_handled
        self.wake = threading.Event()        # set it to make a sleeping worker look at the inbox at once

    def handlers(self) -> Mapping[str, Handler]:
        return self._handlers() if callable(self._handlers) else self._handlers

    def tick(self) -> bool:
        """Fire due timers and handle one batch of events. True if a batch was handled (or failed)."""
        self.store.fire_due()
        events = self.store.claim(self.owner)
        if not events:
            return False
        kind = events[0].kind
        stop = threading.Event()
        lost = threading.Event()
        renewal_errors: list[str] = []

        def heartbeat() -> None:
            while not stop.wait(HEARTBEAT_SECONDS):
                try:
                    self.store.renew(events)
                except Exception as error:  # noqa: BLE001 (ownership cannot be assumed after a failed renewal)
                    renewal_errors.append(str(error))
                    lost.set()
                    return

        thread = threading.Thread(target=heartbeat, name="worker-heartbeat", daemon=True)
        thread.start()
        try:
            try:
                handler = self.handlers().get(kind)
                if handler is None:
                    raise LookupError(f"no handler for event kind {kind!r}")
                result = handler(events) or ""
                if lost.is_set():
                    self.log(f"{kind} claim renewal failed: {renewal_errors[0]}")
                    return True
                # Completion is fenced by the store transaction. Keep renewing until it returns;
                # a renewal racing with a successful completion may observe the released claim.
                self.store.finish(events, result)
                stop.set()
            except ClaimLost:
                raise
            except Exception as error:  # noqa: BLE001 (one bad event must not stop the worker)
                if lost.is_set():
                    self.log(f"{kind} claim renewal failed: {renewal_errors[0]}")
                    return True
                self.store.fail(events, f"{type(error).__name__}: {error}\n{traceback.format_exc()[-2000:]}",
                                retry_in=self.retry_in)
                stop.set()
                self.log(f"{kind} failed: {error}")
                if events[0].attempts >= MAX_ATTEMPTS:
                    self.store.notify("error", f"{kind} gave up", f"{type(error).__name__}: {error}",
                                      session=events[0].session)
        except ClaimLost as error:
            self.log(f"{kind} lost claim: {error}")
            return True
        finally:
            stop.set()
            thread.join()
        if self.on_handled:
            self.on_handled(events)
        return True

    def nap(self, *, max_nap: float = 5.0, until: float | None = None) -> None:
        """Sleep until the next timer or delayed event, ``until``, or ``max_nap`` seconds, whichever is first.

        The short cap lets events written by other processes (a CLI, another app) be picked up soon.
        """
        due = [t for t in (self.store.next_wake(), until) if t is not None]
        wait = min(due) - time.time() if due else max_nap
        self.wake.wait(max(0.05, min(max_nap, wait)))
        self.wake.clear()

    def run(self, stop: threading.Event | None = None, *, max_nap: float = 5.0,
            between: Callable[[], float | None] | None = None) -> None:
        """Handle events until ``stop`` is set.

        ``between`` runs before every tick (to poll an outside source, for example) and may return a
        time to wake up at.
        """
        stop = stop or threading.Event()
        # A nap ends as soon as ``stop`` is set, so shutdown does not wait for it.
        threading.Thread(target=lambda: (stop.wait(), self.wake.set()), name="worker-stop", daemon=True).start()
        while not stop.is_set():
            until = between() if between else None
            if self.tick():
                continue
            if stop.is_set():
                break
            self.nap(max_nap=max_nap, until=until)
