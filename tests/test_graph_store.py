import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from agent_harness.core import graph as g
from agent_harness.core.graph import FenceLost, GraphStore, IllegalTransition, LeaseHeld, LeaseLost


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return GraphStore(tmp_path / "serve.db", clock=clock)


def make_goal(store, goal="g1"):
    store.create_goal(goal, spec="s", graph={}, graph_hash="h", approved_hash="h", approval_mode="cli_flag",
                      base_sha="b" * 40, budget={})
    return goal


def add_node(store, fence, node_id="a", **kwargs):
    with store.transaction(fence) as tx:
        tx.add_node(node_id, kind="code", backend="coding", role="executor", spec={}, params={}, **kwargs)


def test_concurrent_open_migrates_old_goal_and_node_tables(tmp_path, clock):
    path = tmp_path / "serve.db"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE goals (
                id TEXT PRIMARY KEY, spec TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT '',
                phase TEXT NOT NULL, graph TEXT NOT NULL DEFAULT '{}', graph_hash TEXT NOT NULL DEFAULT '',
                graph_version INTEGER NOT NULL DEFAULT 1, approved_hash TEXT, approval_id TEXT, approval_mode TEXT,
                base_sha TEXT, verified_head TEXT, budget TEXT NOT NULL DEFAULT '{}', usage TEXT NOT NULL DEFAULT '{}',
                baseline TEXT NOT NULL DEFAULT '{}', created REAL NOT NULL, updated REAL NOT NULL,
                lease_owner TEXT, lease_token INTEGER NOT NULL DEFAULT 0, lease_until REAL
            );
            CREATE TABLE nodes (
                goal TEXT NOT NULL, id TEXT NOT NULL, idx INTEGER NOT NULL, version INTEGER NOT NULL DEFAULT 1,
                kind TEXT NOT NULL, backend TEXT NOT NULL, role TEXT NOT NULL, spec TEXT NOT NULL DEFAULT '{}',
                params TEXT NOT NULL DEFAULT '{}', replaces TEXT, status TEXT NOT NULL DEFAULT 'pending',
                attempt INTEGER NOT NULL DEFAULT 0, idem_key TEXT, result TEXT NOT NULL DEFAULT '{}',
                pid INTEGER, pgid INTEGER, started REAL, ended REAL, PRIMARY KEY (goal, id)
            );
            INSERT INTO goals (id, phase, created, updated) VALUES ('g1', 'run', 1000, 1000);
            INSERT INTO nodes (goal, id, idx, kind, backend, role, pid, pgid)
            VALUES ('g1', 'a', 0, 'code', 'coding', 'executor', 123, 123);
        """)
    db.close()
    ready = Barrier(2)

    def open_store():
        ready.wait(timeout=5)
        return GraphStore(path, clock=clock)

    with ThreadPoolExecutor(2) as pool:
        opened = [pool.submit(open_store) for _ in range(2)]
        for future in opened:
            store = future.result(timeout=10)
            row = store.goal("g1")
            assert row["idle"] == 0 and row["idle_since"] is None and row["cancel_requested"] is None
            assert row["wake_at"] is None
            node = store.node("g1", "a")
            assert node["pid"] == 123 and node["pid_start"] is None


def test_release_and_reclaim_count_idle_from_release_or_lease_expiry(store, clock):
    goal = make_goal(store)
    clock.now += 10
    first = store.claim(goal, "o1", 100)
    assert store.goal(goal)["idle"] == 10  # until its first runner came
    clock.now += 5
    store.release(first)
    released = store.goal(goal)
    assert released["lease_owner"] is None and released["lease_until"] is None
    assert released["idle_since"] == clock.now
    with pytest.raises(FenceLost):
        store.renew(first, 100)
    clock.now += 20
    store.release(first)
    assert store.goal(goal) == released
    second = store.claim(goal, "o2", 100)
    row = store.goal(goal)
    assert row["idle"] == 30 and row["idle_since"] is None
    store.release(first)
    assert store.goal(goal) == row
    clock.now += 130
    store.release(second)
    assert store.goal(goal) == row
    third = store.claim(goal, "o3", 100)
    assert third.token == second.token + 1
    assert store.goal(goal)["idle"] == 60


def test_cancel_request_keeps_first_timestamp_and_refuses_terminal_goals(store, clock):
    goal = make_goal(store)
    fence = store.claim(goal, "owner", 100)
    assert not store.request_cancel("missing")
    assert store.request_cancel(goal)
    requested = clock.now
    clock.now += 1
    assert store.request_cancel(goal)
    assert store.goal(goal)["cancel_requested"] == requested
    events = store.events(goal)
    with pytest.raises(g.CallCancelled), store.transaction(fence) as tx:
        tx.set_phase(g.HALTED)
    assert store.events(goal) == events
    store.check(fence)
    with store.transaction(fence, after_cancel=True) as tx:
        tx.set_phase(g.GOAL_CANCELLED)
    assert not store.request_cancel(goal)


def test_stale_fence_raises_and_writes_nothing(store, clock):
    goal = make_goal(store)
    old = store.claim(goal, "o1", 100)
    add_node(store, old)
    clock.now += 200
    new = store.claim(goal, "o2", 100)
    nodes, events = store.nodes(goal), store.events(goal)
    with pytest.raises(FenceLost):
        with store.transaction(old) as tx:
            tx.set_node("a", g.RUNNING)
    with pytest.raises(FenceLost):
        store.record_effect(old, "k", "started")
    assert store.nodes(goal) == nodes and store.events(goal) == events and store.effect("k") is None
    with store.transaction(new) as tx:
        tx.set_node("a", g.RUNNING)
    assert store.node(goal, "a")["status"] == "running"


def test_expired_lease_blocks_writes_and_renew(store, clock):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    add_node(store, fence)
    store.renew(fence, 100)
    clock.now += 101
    with pytest.raises(LeaseLost):
        store.renew(fence, 100)
    with pytest.raises(LeaseLost):
        add_node(store, fence, "b")
    assert [node["id"] for node in store.nodes(goal)] == ["a"]
    assert issubclass(LeaseLost, FenceLost)


def test_renew_extends_the_lease(store, clock):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    clock.now += 90
    store.renew(fence, 100)
    clock.now += 90
    add_node(store, fence)  # still valid: 180 s passed but the lease was renewed at 90 s


def test_claim_only_when_expired_and_token_monotonic(store, clock):
    goal = make_goal(store)
    first = store.claim(goal, "o1", 100)
    with pytest.raises(LeaseHeld):
        store.claim(goal, "o2", 100)
    with pytest.raises(LeaseHeld):
        store.claim(goal, "o1", 100)
    clock.now += 100
    second = store.claim(goal, "o2", 100)
    clock.now += 100
    third = store.claim(goal, "o1", 100)
    assert (first.token, second.token, third.token) == (1, 2, 3)
    with pytest.raises(KeyError):
        store.claim("missing", "o1", 1)


def test_effect_idempotent_and_forward_only(store):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    started = store.record_effect(fence, "merge:g1.a", "started", node="a")
    again = store.record_effect(fence, "merge:g1.a", "started", node="a")
    assert again == started and started["kind"] == "merge"
    verified = store.record_effect(fence, "merge:g1.a", "verified", node="a", sha="c" * 40)
    assert verified["state"] == "verified" and verified["sha"] == "c" * 40
    back = store.record_effect(fence, "merge:g1.a", "started", node="a")
    assert back["state"] == "verified" and back["sha"] == "c" * 40
    assert len(store.effects(goal)) == 1
    with pytest.raises(ValueError):
        store.record_effect(fence, "k", "bogus")


def test_begin_attempt_same_key_is_noop(store):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    add_node(store, fence)
    first = store.begin_attempt(fence, "a", 1, base_sha="b" * 40, branch="harness/g1.a.a1")
    events = store.events(goal)
    replay = store.begin_attempt(fence, "a", 1, base_sha="b" * 40, branch="harness/g1.a.a1")
    assert replay == first and store.events(goal)[:len(events)] == events
    assert store.node(goal, "a")["attempt"] == 1 and len(store.attempts(goal)) == 1
    assert store.effect("dispatch:g1.a.a1")["state"] == "started" and first["token"] == fence.token
    with pytest.raises(IllegalTransition):
        store.begin_attempt(fence, "a", 3, base_sha="b" * 40, branch="x")
    second = store.begin_attempt(fence, "a", 2, base_sha="b" * 40, branch="harness/g1.a.a2")
    assert second["n"] == 2 and store.node(goal, "a")["attempt"] == 2


def test_illegal_transition_rejected(store):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    add_node(store, fence)
    with store.transaction(fence) as tx:
        with pytest.raises(IllegalTransition):
            tx.set_node("a", g.DONE)  # pending → done skips the run
        with pytest.raises(IllegalTransition):
            tx.set_node("a", g.RUNNING, expect=g.MERGING)
        with pytest.raises(IllegalTransition):
            tx.set_node("a", "bogus")
        tx.set_node("a", g.RUNNING)
        tx.set_node("a", g.VERIFYING)
        tx.set_node("a", g.MERGING)
        tx.set_node("a", g.DONE)
        with pytest.raises(IllegalTransition):
            tx.set_node("a", g.RUNNING)  # terminal
    assert store.node(goal, "a")["status"] == "done"


def test_failed_transaction_rolls_back_everything(store):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    add_node(store, fence)
    with pytest.raises(IllegalTransition):
        with store.transaction(fence) as tx:
            tx.set_node("a", g.RUNNING)
            tx.record_effect("k", "started")
            tx.set_node("a", g.DONE)
    assert store.node(goal, "a")["status"] == "pending" and store.effect("k") is None


def test_node_events_record_every_transition(store):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    add_node(store, fence)
    with store.transaction(fence) as tx:
        tx.set_node("a", g.RUNNING, pid=12)
        tx.set_phase(g.RUN)
    kinds = [(event["kind"], event["node"]) for event in store.events(goal)]
    assert ("node", "a") in kinds and ("goal", "") in kinds
    assert store.node(goal, "a")["pid"] == 12


def test_replaces_rewrites_dependents(store):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    for node_id in ("a", "b", "c"):
        add_node(store, fence, node_id)
    with store.transaction(fence) as tx:
        tx.add_edge("a", "b", "dep")
        tx.add_edge("a", "c", "overlap")
        tx.add_node("a-fix", kind="fix", backend="coding", role="executor", spec={}, params={}, replaces="a")
        tx.rewrite_deps("a", "a-fix")
    edges = {(edge["src"], edge["dst"], edge["kind"]) for edge in store.edges(goal)}
    assert edges == {("a-fix", "b", "dep"), ("a-fix", "c", "overlap")}
    assert store.node(goal, "a-fix")["replaces"] == "a"


def test_goal_phase_terminal_is_final(store):
    goal = make_goal(store)
    fence = store.claim(goal, "o1", 100)
    with store.transaction(fence) as tx:
        tx.set_phase(g.READY, "done")
        with pytest.raises(IllegalTransition):
            tx.set_phase(g.RUN)
    assert store.goal(goal)["phase"] == "ready" and store.goal(goal)["status"] == "done"


def test_attempt_names():
    assert g.attempt_name("g1", "a", 3) == "g1.a.a3"
    assert g.attempt_branch("harness/", "g1", "a", 3) == "harness/g1.a.a3"
    assert g.new_goal_id(1_700_000_000.0).startswith("g2023")
    assert g.new_goal_id() != g.new_goal_id()


def test_idem_key_is_stable_and_order_independent():
    assert g.idem_key("code", {"b": 1, "a": 2}) == g.idem_key("code", {"a": 2, "b": 1})
    assert g.idem_key("code") != g.idem_key("fix")
    assert len(g.idem_key("x")) == 64


def test_tables_coexist_with_the_event_inbox(tmp_path):
    from agent_harness.core import EventStore

    path = tmp_path / "serve.db"
    events = EventStore(path)
    graph = GraphStore(path)
    events.put("ping")
    make_goal(graph)
    assert events.pending_count() == 1 and graph.goal("g1")["phase"] == "approve"
