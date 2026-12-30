"""Weakened tests are found by comparing two commits, and the reviewer has to give a reason for each."""

import json

import pytest

from agent_harness import config, engines, integrity, pipeline, ship
from conftest import git, make_run

BASE = '''
import pytest

LIMIT = 3


@pytest.mark.parametrize("value,expected", [(1, 1), (2, 4)])
def test_square(value, expected):
    assert square(value) == expected


class TestMore:
    def test_total(self):
        result = total([1, 2])
        assert result == LIMIT
        assert abs(result - 3) < 0.01

    def test_errors(self):
        with pytest.raises(ValueError, match="empty"):
            total([])


def test_loop():
    want = {"a": 1}
    for name in ("a", "b"):
        assert look(name) == want
'''


def findings(before, after, path="tests/test_x.py", moved=None):
    files = {path: (before, after)}
    if moved:
        files["tests/test_y.py"] = ("", moved)
    return [(item["kind"], item["test"]) for item in [*integrity._tests(files), *integrity._configuration(files)]]


@pytest.mark.parametrize("old,new,expected", [
    ("(2, 4)", "(2, 5)", ("assert_changed", "test_square")),
    (", (2, 4)", "", ("assert_removed", "test_square")),
    ("LIMIT = 3", "LIMIT = 4", ("assert_changed", "TestMore::test_total")),
    ("result == LIMIT", "result >= LIMIT", ("assert_changed", "TestMore::test_total")),
    ("result == LIMIT", "result == LIMIT or True", ("assert_changed", "TestMore::test_total")),
    ("< 0.01", "< 10", ("assert_changed", "TestMore::test_total")),
    ("        assert abs(result - 3) < 0.01\n", "", ("assert_removed", "TestMore::test_total")),
    ("        assert result == LIMIT\n", "        if result:\n            assert result == LIMIT\n",
     ("assert_changed", "TestMore::test_total")),
    ("        assert result == LIMIT\n",
     "        try:\n            assert result == LIMIT\n        except Exception:\n            pass\n",
     ("assert_changed", "TestMore::test_total")),
    ("        assert result == LIMIT\n",
     "        with suppress(AssertionError):\n            assert result == LIMIT\n",
     ("assert_changed", "TestMore::test_total")),
    ("ValueError, match=\"empty\"", "Exception", ("assert_changed", "TestMore::test_errors")),
    ('want = {"a": 1}', 'want = {"a": 2}', ("assert_changed", "test_loop")),
    ('("a", "b")', '("a",)', ("assert_removed", "test_loop")),
    ("def test_loop", "@pytest.mark.skip\ndef test_loop", ("skip_added", "test_loop")),
    ("def test_loop", "@pytest.mark.xfail(strict=False)\ndef test_loop", ("skip_added", "test_loop")),
    ('    want = {"a": 1}\n', '    want = {"a": 1}\n    return\n', ("skip_added", "test_loop")),
    ('    want = {"a": 1}\n', '    want = {"a": 1}\n    pytest.skip("later")\n', ("skip_added", "test_loop")),
    ("class TestMore", "@unittest.skipIf(True, 'x')\nclass TestMore", ("skip_added", "TestMore::")),
    ("LIMIT = 3\n", "LIMIT = 3\npytestmark = pytest.mark.skipif(CI, reason='x')\n", ("skip_added", "")),
    ("LIMIT = 3\n", "LIMIT = 3\nif CI:\n    pytest.importorskip('x')\n", ("skip_added", "")),
    ("def test_loop", "def check_loop", ("test_deleted", "test_loop")),
    ("def test_loop():", "def test_loop(:", ("unreadable", "")),
])
def test_a_weaker_python_test_is_found(old, new, expected):
    assert BASE.count(old) == 1
    assert findings(BASE, BASE.replace(old, new)) == [expected]


@pytest.mark.parametrize("old,new", [
    ("result = total([1, 2])", "answer = 1\n        result = total([1, 2])"),
    ("        assert result == LIMIT\n", "        assert result == LIMIT\n        assert result != 5\n"),
    ("(2, 4)]", "(2, 4), (3, 9)]"),
    ('("a", "b")', '("a", "b", "c")'),
    ('want = {"a": 1}\n', "want = {\n        'a': 1,\n    }  # said differently\n"),
    ("def test_loop():", "def test_loop_over_names():"),
    ("def test_loop():", "def test_new():\n    pytest.importorskip('x')\n\n\ndef test_loop():"),
])
def test_a_test_that_checks_as_much_is_no_finding(old, new):
    assert BASE.count(old) == 1
    assert findings(BASE, BASE.replace(old, new)) == []


def test_a_renamed_variable_and_a_moved_test_are_no_finding():
    assert findings(BASE, BASE.replace("result", "outcome").replace("want", "wanted")) == []
    head, tail = BASE[:BASE.index("def test_loop")], BASE[BASE.index("def test_loop"):]
    assert findings(BASE, head, moved=tail) == []
    assert findings(BASE, "", moved=BASE) == []
    assert findings(BASE, head, moved=tail.replace("== want", "!= want")) == [("assert_changed", "test_loop")]
    assert findings(BASE, "") == [("test_deleted", "")]


def test_another_variable_is_not_a_renamed_one():
    old = "def test_a():\n    x = f()\n    y = g()\n    assert x == h()\n"
    assert findings(old, old.replace("assert x", "assert y")) == [("assert_changed", "test_a")]


SCRIPT = """
import { expect, it } from "vitest";
describe("sum", () => {
  it("adds", async () => {
    // expect(nothing)
    expect(sum(1, 2)).toBe(3);
    await expect(
      later(),
    ).resolves.toEqual({ url: "https://example.com" });
  });
  it('fails', () => { expect(() => sum()).toThrow("empty") });
});
"""


@pytest.mark.parametrize("old,new,expected", [
    ("toBe(3)", "toBe(4)", [("assert_changed", "adds")]),
    ("    expect(sum(1, 2)).toBe(3);\n", "", [("assert_removed", "adds")]),
    ("    expect(sum(1, 2)).toBe(3);\n", "    // expect(sum(1, 2)).toBe(3);\n", [("assert_removed", "adds")]),
    ("it('fails'", "it.skip('fails'", [("skip_added", "")]),
    ("it('fails'", "it.only('fails'", [("skip_added", "")]),
    ("it('fails'", "xit('fails'", [("skip_added", "")]),
    ("it('fails'", "it('fails on nothing'", []),
    ("  it('fails', () => { expect(() => sum()).toThrow(\"empty\") });\n", "", [("test_deleted", "fails")]),
    ("expect(\n      later(),\n    ).resolves", "expect(later()).resolves", []),
    ("toThrow(\"empty\")", "toThrow('empty')", []),
    ("    expect(sum(1, 2)).toBe(3);\n", "    expect(sum(1, 2)).toBe(3);\n    expect(sum(2, 2)).toBe(4);\n", []),
])
def test_javascript_is_compared_as_text(old, new, expected):
    assert SCRIPT.count(old) == 1
    assert findings(SCRIPT, SCRIPT.replace(old, new), "web/sum.test.ts") == expected


@pytest.mark.parametrize("path,before,after,found", [
    ("pyproject.toml", '[tool.pytest.ini_options]\naddopts = [\n  "-ra",\n]\n[project]\nname = "x"\n',
     '[tool.pytest.ini_options]\naddopts = [\n  "-ra",\n  "--deselect=tests/test_x.py::test_a",\n]\n[project]\nname = "x"\n',
     True),
    ("pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n', '[tool.pytest.ini_options]\n', True),
    ("pyproject.toml", '[project]\nname = "x"\n[tool.ruff]\nline-length = 1\n',
     '[project]\nname = "y"\n[tool.ruff]\nline-length = 2\n', False),
    ("pyproject.toml", '[project]\nname = "x"\n', '[project]\nname = "x"\n[tool.pytest.ini_options]\nminversion = "8"\n',
     False),
    ("pytest.ini", "", "[pytest]\naddopts = -k fast\n", True),
    (".agent-harness/config.toml", '[tests]\ncommand = "pytest"\n', '[tests]\ncommand = "pytest || true"\n', True),
    ("conftest.py", "import pytest\n", "import pytest\ncollect_ignore = ['test_x.py']\n", True),
    ("conftest.py", "import pytest\n", "import pytest\n\n\n@pytest.fixture\ndef test_data():\n    return 1\n", False),
    ("package.json", '{"scripts": {\n"test": "vitest run"\n}}', '{"scripts": {\n"test": "vitest run || true"\n}}', True),
    ("package.json", '{\n"vitest": "^1.2.0"\n}', '{\n"vitest": "^1.3.0"\n}', False),
    (".github/workflows/ci.yml", "runs-on: ubuntu-latest\n- run: pytest\n",
     "runs-on: ubuntu-22.04\n- run: pytest\n  continue-on-error: true\n", True),
    (".github/workflows/ci.yml", "runs-on: ubuntu-latest\n- run: pytest\n",
     "runs-on: ubuntu-22.04\n- run: pytest\n- run: npm test\n", False),
    ("jest.config.js", "module.exports = {\n};\n", "module.exports = {\n  testPathIgnorePatterns: ['x'],\n};\n", True),
])
def test_configuration_that_runs_fewer_tests_is_found(path, before, after, found):
    assert findings(before, after, path) == [("config_changed", "")] * found


def test_findings_come_from_the_commits_and_are_stable(repo, monkeypatch):
    test = repo / "tests" / "test_x.py"
    test.parent.mkdir()
    test.write_text(BASE)
    git(repo, "add", "-A", "tests")
    git(repo, "commit", "-qm", "base")
    test.write_text(BASE.replace("== LIMIT", ">= LIMIT"))
    git(repo, "commit", "-qam", "weaker")
    test.write_text("not what was committed")
    [found] = integrity.weakened(repo, "HEAD~1")
    assert found["file"] == "tests/test_x.py" and found["test"] == "TestMore::test_total"
    assert found["before"] == "assert _ == 3".replace("_", "result") and found["after"] == "assert result >= 3"
    assert integrity.weakened(repo, "HEAD~1") == [found] and integrity.weakened(repo, "HEAD") == []
    test.write_text(BASE.replace("== LIMIT", ">= 2"))
    git(repo, "commit", "-qam", "weaker still")
    [other] = integrity.weakened(repo, "HEAD~2")
    assert other["id"] != found["id"]
    monkeypatch.setattr(integrity, "MAX_BYTES", 10)
    assert [item["kind"] for item in integrity.weakened(repo, "HEAD~1")] == ["not_compared"]


def test_a_reached_limit_is_a_finding(repo, monkeypatch):
    for name in "abc":
        (repo / f"test_{name}.py").write_text(f"def test_{name}():\n    assert {name} == 1\n")
    git(repo, "add", "-A", "*.py")
    git(repo, "commit", "-qm", "base")
    for name in "abc":
        (repo / f"test_{name}.py").write_text(f"def test_{name}():\n    assert {name}\n")
    git(repo, "commit", "-qam", "weaker")
    monkeypatch.setattr(integrity, "MAX_FINDINGS", 2)
    assert [item["kind"] for item in integrity.weakened(repo, "HEAD~1")] == ["assert_changed", "more"]
    monkeypatch.setattr(integrity, "MAX_FINDINGS", 40)
    monkeypatch.setattr(integrity, "MAX_FILES", 1)
    assert [item["kind"] for item in integrity.weakened(repo, "HEAD~1")] == ["assert_changed", "not_compared"]


# --- what a run does with a finding ------------------------------------------------------------------------------

GOOD = "def test_value():\n    assert VALUE == 1\n"
WEAK = GOOD.replace("== 1", "== 2")


@pytest.fixture
def tested(repo):
    """A repository with one test; its settings."""
    (repo / "test_value.py").write_text(GOOD)
    git(repo, "add", "test_value.py")
    git(repo, "commit", "-qm", "test")
    return config.load(repo)


class Reviewer:
    """Fake ``run_role``. The executor writes ``writes`` one after the other; ``answer(ids)`` is the reviewer's part."""

    def __init__(self, monkeypatch, writes, answer):
        self.writes, self.answer, self.prompts, self.schemas, self.feedback = iter(writes), answer, [], [], []
        monkeypatch.setattr(pipeline, "run_role", self)

    def __call__(self, settings, role, prompt, *, cwd=None, schema=None, **kwargs):
        reply = {"verdict": "approve", "issues": []}
        if role == "reviewer":
            self.prompts.append(prompt)
            self.schemas.append(schema)
            if "found changes to tests" in prompt:
                asked = json.loads(prompt[prompt.index("existed before:") + 15:prompt.rindex("\n]") + 2])
                reply["changed_tests"] = self.answer([item["id"] for item in asked])
        else:
            self.feedback.append(prompt)
            for path, text in next(self.writes).items():
                (cwd / path).write_text(text)
        return engines.CallResult(True, json.dumps(reply), role, "fake", "t", 0, None)


def execute(settings, rounds):
    run = pipeline.Run.new(settings, "changed")
    outcome = pipeline.execute(settings, run=run, task="task", plan="plan", max_rounds=rounds)
    return outcome, pipeline.load_run(settings, "changed")


@pytest.mark.parametrize("answer", [
    lambda ids: [],
    lambda ids: [{"id": "another", "accepted": True, "reason": "fine"}],
    lambda ids: [{"id": each, "accepted": True, "reason": " "} for each in ids],
    lambda ids: [{"id": each, "accepted": False, "reason": "hides a bug"} for each in ids],
])
def test_an_approval_does_not_cover_a_weakened_test(tested, monkeypatch, answer):
    Reviewer(monkeypatch, [{"test_value.py": WEAK}], answer)
    outcome, meta = execute(tested, 0)
    assert outcome.status == "changes"
    [issue] = outcome.open_issues
    assert issue["severity"] == "blocking" and issue["file"] == "test_value.py"
    assert "`assert VALUE == 1` → `assert VALUE == 2`" in issue["problem"]
    [item] = meta["changed_tests"]
    assert item["accepted"] is False and item["kind"] == "assert_changed"


def test_a_refused_change_is_taken_back_in_the_next_round(tested, monkeypatch):
    roles = Reviewer(monkeypatch, [{"test_value.py": WEAK}, {"test_value.py": GOOD, "app.py": "VALUE = 1\n"}],
                     lambda ids: [{"id": each, "accepted": False, "reason": "hides a bug"} for each in ids])
    outcome, meta = execute(tested, 1)
    assert outcome.status == "ready" and meta["changed_tests"] == []
    assert "hides a bug" in roles.feedback[1] and "restore what the test checked" in roles.feedback[1]


def test_a_reason_lets_the_change_through_and_is_kept(tested, monkeypatch):
    writes = [{"test_value.py": WEAK, "app.py": "VALUE = 2\n"}, {"app.py": "VALUE = 2  # done\n"}]
    roles = Reviewer(monkeypatch, writes, lambda ids: [
        {"id": each, "accepted": True, "reason": "the task sets VALUE to 2"} for each in ids])
    monkeypatch.setattr(pipeline, "review_findings", lambda review, real=pipeline.review_findings: (
        real(review) if len(roles.prompts) > 1 else [pipeline.finding("something else", "fix it")]))
    outcome, meta = execute(tested, 1)
    assert outcome.status == "ready"
    assert roles.schemas == [pipeline.CHANGED_TESTS_SCHEMA, pipeline.VERDICT_SCHEMA]  # accepted once, not asked again
    [item] = meta["changed_tests"]
    assert item["accepted"] is True and item["reason"] == "the task sets VALUE to 2"
    body = ship.pr_body({**meta, "id": "changed"})
    assert ("Changed tests:\n\n- `test_value.py::test_value` assert_changed: `assert VALUE == 1` → `assert VALUE == 2`. "
            "Reviewer: the task sets VALUE to 2\n") in body


def test_without_a_finding_the_review_is_what_it_was(tested, monkeypatch):
    def review():
        roles = Reviewer(monkeypatch, [{"app.py": "VALUE = 1\n", "test_more.py": GOOD}], None)
        run = pipeline.Run.new(tested, None)
        assert pipeline.execute(tested, run=run, task="task", plan="plan", max_rounds=0).status == "ready"
        [prompt], [schema] = roles.prompts, roles.schemas
        return prompt.replace(run.id, "run"), schema

    now = review()
    monkeypatch.setattr(integrity, "changed_tests", lambda *args: [])
    assert review() == now and now[1] == pipeline.VERDICT_SCHEMA


def test_only_the_user_can_turn_the_check_off(tested, repo, isolated_home, monkeypatch):
    (repo / ".agent-harness").mkdir(exist_ok=True)
    (repo / ".agent-harness" / "config.toml").write_text("[tests]\nintegrity = false\n")
    assert config.load(repo).section("tests")["integrity"] is True
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text("[tests]\nintegrity = false\n")
    roles = Reviewer(monkeypatch, [{"test_value.py": WEAK}], None)
    outcome, meta = execute(config.load(repo), 0)
    assert outcome.status == "ready" and meta["changed_tests"] == [] and roles.schemas == [pipeline.VERDICT_SCHEMA]


def test_a_ci_fix_that_weakens_a_test_is_not_merged_by_policy(tested, repo, tmp_path, monkeypatch, capsys):
    from test_ship import URL, Github

    git(tmp_path, "init", "--bare", "remote.git")
    git(repo, "remote", "add", "origin", str(tmp_path / "remote.git"))
    git(repo, "push", "-q", "origin", "main")
    worktree, branch = make_run(tested, "fixed", task="Feature")
    (worktree / "app.py").write_text("VALUE = 2\n")
    git(worktree, "commit", "-qam", "change")
    fake = Github(branch)
    fake.ci = "fail"

    def role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "executor":
            (cwd / "test_value.py").write_text(WEAK)
            fake.ci = "pass"
        return engines.CallResult(True, '{"verdict": "approve", "issues": []}', role, "f", "t", 0, None)

    monkeypatch.setattr(ship, "gh", fake)
    monkeypatch.setattr(ship, "run_role", role)
    monkeypatch.setattr(ship, "failed_log", lambda worktree, branch: "FAILED")
    assert ship.ship(tested, pipeline.load_run(tested, "fixed"), merge="auto") == URL
    assert fake.count("pr", "merge") == 0
    assert "changed test without an accepted reason: `test_value.py::test_value`" in capsys.readouterr().out
