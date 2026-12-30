"""Real crashes of the supervisor: a forked child runs the goal and ends with ``os._exit`` at a chosen point, so no
``finally`` runs and no lease is released. The test process then resumes the goal as a new owner."""

import os
import sys
import traceback

import pytest
from test_supervisor import (  # noqa: F401  (sup_settings: a fixture used by name)
    APPROVE,
    approve_hash,
    branch_files,
    graph_of,
    node,
    only_goal,
    sup_settings,
    write_node_file,
)

from agent_harness import engines, gitops, pipeline
from agent_harness.backends.coding import CodingBackend
from agent_harness.core import graph as g
from agent_harness.core.graph import GraphStore
from agent_harness.supervisor import Supervisor
from conftest import git

pytestmark = pytest.mark.usefixtures("stand_in_sandbox")

GRAPH = graph_of(node("a", ["a"]), node("b", ["b"], deps=["a"]))


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """Fake model calls. They are listed in a file, so that those of the dead process count too."""
    log = tmp_path / "calls"
    log.touch()

    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        with log.open("a") as out:
            out.write(f"{role} {cwd.name.split('.', 1)[1]}\n")
        if role != "reviewer":
            write_node_file(cwd)
        return engines.CallResult(ok=True, text=APPROVE if role == "reviewer" else "done", role=role, model="fake",
                                  account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", run_role)
    return lambda: log.read_text().splitlines()


def die(target, name, *, when=lambda *args, **kwargs: True, after=True):
    """Make the process end at the first call of ``target.name`` that ``when`` accepts: after the call, or before it."""
    real = getattr(target, name)

    def dying(*args, **kwargs):
        chosen = when(*args, **kwargs)
        if chosen and not after:
            os._exit(9)
        result = real(*args, **kwargs)
        if chosen:
            os._exit(9)
        return result

    setattr(target, name, dying)


def stop_for_quota():
    def run_role(settings, role, prompt, *, cwd=None, **kwargs):
        write_node_file(cwd)
        raise engines.QuotaExhausted("limit", reset_at=1600.0)

    pipeline.run_role = run_role
    die(CodingBackend, "checkpoint")


A1, A2 = ["executor a.a1", "reviewer a.a1"], ["executor a.a2", "reviewer a.a2"]
B1, B2 = ["executor b.a1", "reviewer b.a1"], ["executor b.a2", "reviewer b.a2"]
# Where the process ends, and every model call that the goal needs in all.
POINTS = {
    "the executor wrote files, nothing is committed":
        (lambda: die(pipeline, "stage_and_commit", after=False), ["executor a.a1", *A2, *B1]),
    "the run ended, its result is not recorded": (lambda: die(pipeline, "execute"), [*A1, *B1]),
    "the merge is started":
        (lambda: die(gitops, "git_process", when=lambda *args, **_: "--no-commit" in args), [*A1, *B1]),
    "the branch moved, the store does not know": (lambda: die(gitops, "update_ref"), [*A1, *B1]),
    "the checkpoint is committed, the store does not know": (stop_for_quota, [*A2, *B1]),
    "between two nodes":
        (lambda: die(Supervisor, "_dispatch", after=False, when=lambda *args: args[-1]["id"] == "b"), [*A1, *B1]),
    "an attempt is recorded, its run did not start":
        (lambda: die(CodingBackend, "run", after=False, when=lambda *args, **_: args[-1]["id"] == "b"), [*A1, *B2]),
}


@pytest.mark.parametrize("point", POINTS)
def test_a_goal_survives_a_crash_and_pays_only_for_what_was_lost(sup_settings, repo, calls, point):  # noqa: F811
    prepare, expected = POINTS[point]
    main = git(repo, "rev-parse", "main")
    child = os.fork()
    if child == 0:  # nothing of the test session may go on in here, whatever happens
        try:
            prepare()
            # Its clock stands still: a goal that waits here would never end.
            Supervisor(sup_settings, clock=lambda: 1000.0, sleep=lambda _: os._exit(8), owner="dead").start(
                GRAPH, approve=approve_hash(GRAPH, sup_settings))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
        finally:
            os._exit(1)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 9
    store = GraphStore(sup_settings.state_dir / "serve.db", clock=lambda: 11_000.0)
    goal = only_goal(store)
    assert store.goal(goal)["lease_owner"] == "dead"

    Supervisor(sup_settings, store=store, clock=lambda: 11_000.0, owner="next").resume(goal)
    row = store.goal(goal)
    assert row["phase"] == g.READY and [item["status"] for item in store.nodes(goal)] == ["done", "done"]
    assert calls() == expected
    assert row["usage"]["executor_calls"] == sum(line.startswith("executor") for line in expected)
    assert row["usage"]["reviewer_calls"] == sum(line.startswith("reviewer") for line in expected)
    branch = f"harness/{goal}"
    assert git(repo, "rev-parse", "main") == main and git(repo, "rev-parse", branch) == row["verified_head"]
    assert git(repo, "rev-list", "--count", "--first-parent", f"main..{branch}") == "2"  # each node merged once
    assert {"a/mod.py", "b/mod.py"} <= set(branch_files(repo, branch))
