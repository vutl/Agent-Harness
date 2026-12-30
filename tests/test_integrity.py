"""Weakened tests are found by comparing two commits, and the reviewer has to give a reason for each."""

import json
import time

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


def compare(files):
    return [*integrity._tests(files), *integrity._configuration(files)]


def findings(before, after, path="tests/test_x.py", moved=None):
    files = {path: (before, after)}
    if moved:
        files["tests/test_y.py"] = ("", moved)
    return [(item["kind"], item["test"]) for item in compare(files)]


@pytest.mark.parametrize("old,new,expected", [
    ("(2, 4)", "(2, 5)", ("assert_changed", "test_square")),
    (", (2, 4)", "", ("assert_removed", "test_square")),
    ("LIMIT = 3", "LIMIT = 4", ("assert_changed", "LIMIT")),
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
    ("def test_loop", "@pytest.mark.slow\ndef test_loop", ("skip_added", "test_loop")),
    ("class TestMore:\n", "class TestMore:\n    def setUp(self):\n        self.skipTest('x')\n\n",
     ("skip_added", "TestMore::setUp")),
    ("LIMIT = 3\n", "LIMIT = 3\n\n\n@pytest.fixture(autouse=True)\ndef off():\n    pytest.skip('x')\n",
     ("skip_added", "off")),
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
    ("import pytest\n", "import pytest\nfrom app import skip_rule\n"),
    ("        result = total([1, 2])\n", "        parser.skip_ws()\n        result = total([1, 2])\n"),
    ('    want = {"a": 1}\n', '    """It does not skip."""\n    want = {"a": 1}\n'),
    ("LIMIT = 3\n", "LIMIT = 3\n\n\n@pytest.fixture\ndef linux():\n    pytest.skip('x')\n"),
])
def test_a_test_that_checks_as_much_is_no_finding(old, new):
    assert BASE.count(old) == 1
    assert findings(BASE, BASE.replace(old, new)) == []


def test_a_renamed_variable_and_a_moved_test_are_no_finding():
    assert findings(BASE, BASE.replace("result", "outcome").replace("want", "wanted")) == []
    head, tail = BASE[:BASE.index("def test_loop")], BASE[BASE.index("def test_loop"):]
    assert findings(BASE, head, moved=tail) == []
    assert findings(BASE, "", moved=BASE) == []
    assert findings(BASE, head, moved="pytestmark = pytest.mark.slow\n" + tail) == [("skip_added", "test_loop")]
    [changed] = compare({"test_x.py": (BASE, head), "test_y.py": ("", tail.replace("== want", "!= want"))})
    assert (changed["kind"], changed["file"], changed["test"]) == ("test_moved", "test_y.py", "test_loop")
    assert findings(BASE, "") == [("test_deleted", "")]
    assert findings("", "import pytest\npytestmark = pytest.mark.slow\n" + tail) == []


def test_a_test_can_move_into_a_class():
    loop = BASE[BASE.index("def test_loop"):]
    inside = "class TestLoop:\n    " + loop.rstrip().replace("()", "(self)", 1).replace("\n", "\n    ") + "\n"
    assert findings(BASE, BASE.replace(loop, inside)) == []


@pytest.mark.parametrize("name", ["old_x.py", "x_disabled.py", "helpers.py"])
def test_a_file_that_pytest_does_not_collect_is_no_place_for_a_test(name):
    found = compare({"tests/test_x.py": (GOOD, ""), f"tests/{name}": ("", GOOD)})
    assert [(item["kind"], item["file"], item["after"]) for item in found] == [
        ("skip_added", f"tests/{name}", "pytest does not collect this file")]
    assert findings(GOOD, GOOD + "\n\n" + GOOD.replace("value", "other"), f"tests/{name}") == []


@pytest.mark.parametrize("text", [
    "collect_ignore = ['test_x.py']\n", "collect_ignore_glob = ['*']\n",
    "import pytest\npytest.skip('x', allow_module_level=True)\n",
])
def test_a_new_conftest_can_switch_tests_off(text):
    assert findings("", text, "tests/conftest.py") == [("skip_added", "")]
    assert findings("", text, "tests/test_new.py") == []
    assert findings("collect_ignore = []\n", "collect_ignore = []\ncollect_ignore.append('test_x.py')\n",
                    "conftest.py") == [("skip_added", "")]


def test_another_variable_is_not_a_renamed_one():
    old = "def test_a():\n    x = f()\n    y = g()\n    assert x == h()\n"
    assert findings(old, old.replace("assert x", "assert y")) == [("assert_changed", "test_a")]


def test_a_new_test_does_not_stand_for_deleted_ones():
    get = "def test_{0}():\n    r = client.get('/{0}')\n    assert r.status_code == 403\n"
    assert findings(get.format("admin") + get.format("other"), get.format("new")) == [
        ("test_deleted", "test_admin"), ("test_deleted", "test_other")]
    assert findings(get.format("a"), "", moved=get.replace("/{0}", "/public").format("a")) == [("test_moved", "test_a")]
    twice = get.format("a") + get.format("b").replace("/b", "/a")
    assert findings(twice, get.format("c").replace("/c", "/a")) == [("test_deleted", "test_b")]


def test_a_test_that_is_not_collected_any_more_is_found():
    loop = BASE[BASE.index("def test_loop"):]
    inside = "if os.environ.get('RUN'):\n    " + loop.rstrip().replace("\n", "\n    ") + "\n"
    assert findings(BASE, BASE.replace(loop, inside)) == [("skip_added", "test_loop")]
    assert findings(BASE, BASE.replace("class TestMore", "class More")) == [
        ("skip_added", "More::test_total"), ("skip_added", "More::test_errors")]
    init = "class TestMore:\n    def __init__(self):\n        self.x = 1\n\n"
    assert findings(BASE, BASE.replace("class TestMore:\n", init)) == [
        ("skip_added", "TestMore::test_total"), ("skip_added", "TestMore::test_errors")]


INDIRECT = """
CASES = [pytest.param(1, 2, id="a"), pytest.param(2, 4)]
ONE = 1
BOTH = [ONE, 2]

def check(result):
    assert result == 1

@pytest.fixture(params=["x", "y"])
def name(request):
    return request.param

@pytest.mark.parametrize("a,b", CASES)
def test_cases(a, b):
    assert f(a) == b

def test_helper(name):
    f(name)
    check(g(name))
    _assert_ok(g(name))
    if slow:
        pytest.skip("slow")
    assert h() == BOTH

@pytest.mark.parametrize("n", [1, 5])
class TestThings(TestCase):
    WANT = 3
    LIMIT: int = 9

    @parameterized.expand([(7,), (8,)])
    def test_n(self, n):
        async def main():
            assert await f(n) == self.WANT
        asyncio.run(main())
        assert_that(f(n)).is_less_than(self.LIMIT)
        for i in range(6):
            self.assertEqual(f(i), 0)

PAIRS = [("a", 1), ("b", 2)]

def test_tables():
    want = {"a": 1, "b": 2}
    for i, (name, value) in enumerate(PAIRS):
        assert f(name, i) == value
    for name, value in want.items():
        assert f(name) == value
    got = total(want)
    assert got == 3
"""


@pytest.mark.parametrize("old,new,expected", [
    (", pytest.param(2, 4)", "", ("assert_removed", "CASES")),
    ("param(2, 4)", "param(2, 5)", ("assert_changed", "CASES")),
    ("ONE = 1", "ONE = 0", ("assert_changed", "ONE")),
    ("assert result == 1", "assert result", ("assert_changed", "check")),
    ('["x", "y"]', '["x"]', ("assert_removed", "name")),
    ("    check(g(name))\n", "", ("assert_removed", "test_helper")),
    ("    _assert_ok(g(name))\n", "", ("assert_removed", "test_helper")),
    ("if slow", "if slow or CI", ("skip_added", "test_helper")),
    ('pytest.skip("slow")', "return", ("skip_added", "test_helper")),
    ("[1, 5]", "[1]", ("assert_removed", "TestThings::")),
    ("WANT = 3", "WANT = 4", ("assert_changed", "TestThings::WANT")),
    ("LIMIT: int = 9", "LIMIT: int = 99", ("assert_changed", "TestThings::LIMIT")),
    (", (8,)", "", ("assert_removed", "TestThings::test_n")),
    ("        asyncio.run(main())\n", "", ("assert_removed", "TestThings::test_n")),
    ("is_less_than", "is_not", ("assert_changed", "TestThings::test_n")),
    ("range(6)", "range(0)", ("assert_changed", "TestThings::test_n")),
    ('("b", 2)', '("b", 3)', ("assert_changed", "PAIRS")),
    (', "b": 2}', "}", ("assert_changed", "test_tables")),
    ("got = total(want)", "got = 3", ("assert_changed", "test_tables")),
    ("    assert got == 3\n", "    with pytest.raises(AssertionError):\n        assert got == 3\n",
     ("assert_changed", "test_tables")),
])
def test_what_an_assertion_depends_on_is_compared(old, new, expected):
    assert INDIRECT.count(old) == 1
    assert findings(INDIRECT, INDIRECT.replace(old, new)) == [expected]


GOOD = "def test_value():\n    assert VALUE == 1\n"
WEAK = GOOD.replace("== 1", "== 2")


@pytest.mark.parametrize("text", [
    "def test_loop(:\n", "x = 1\0\n", "x = " + "-" * 20000 + "1\n", "x = " + "not " * 20000 + "1\n",
    "def test_a():\n    assert a" + ".b" * 3000 + "\n", "def test_a():\n    assert f() == 0x" + "f" * 5000 + "\n",
], ids=["syntax", "null", "minus", "not", "deep", "long number"])
def test_a_file_that_cannot_be_read_hides_nothing_in_the_others(text):
    for pair in (("", text), (text, GOOD), (text, text + "\n")):
        found = compare({"test_a.py": pair, "test_value.py": (GOOD, WEAK)})
        assert [(item["kind"], item["file"]) for item in found] == [
            ("unreadable", "test_a.py"), ("assert_changed", "test_value.py")]
    [one, _], [other, _] = (compare({"test_a.py": ("", each), "test_value.py": (GOOD, WEAK)})
                            for each in (text, text + "\n"))
    assert one["id"] != other["id"]  # an accepted one says nothing about the next version of the file


def test_text_that_only_looks_unreadable_is_compared():
    assert findings("\ufeff" + GOOD, "\ufeff" + WEAK) == [("assert_changed", "test_value")]
    escape = 'ESC = "\\x1b[0m"\n\n\ndef test_a():\n    assert f() == f"{ESC}x"\n'
    assert findings(escape, escape.replace("}x", "}y")) == [("assert_changed", "test_a")]


@pytest.mark.parametrize("path,text", [
    ("test_x.py", "x0 = [1, 1]\n" + "".join(f"x{n} = [x{n - 1}, x{n - 1}]\n" for n in range(1, 60))
     + "def test_value():\n    assert VALUE == x59\n"),
    ("test_x.py", "".join(f"C{n} = {n}\n\n\ndef test_{n}():\n    assert f() == C{n}\n" for n in range(3000))),
    ("test_x.py", "".join(f"pytest.skip({n})\n\n\ndef test_{n}():\n    assert f()\n" for n in range(3000))),
    ("test_x.py", "".join(" " * n + f"def f{n}():\n" for n in range(95)) + (" " * 95 + "a.b(c)\n") * 2500),
    ("test_x.py", f"class Test{'x' * 140_000}:\n" + "".join(f" def test_{n}(self): f()\n" for n in range(5000))),
    ("x.test.ts", "/* " * 60_000), ("x.test.ts", '\\"' * 90_000), ("x.test.ts", "`" * 180_000),
    ("x.test.ts", "it('a',f)\n" * 18_000), ("x.test.ts", "it('" * 45_000), ("x.test.ts", "expect(" * 25_000),
    ("x.test.ts", "it.each([" * 20_000), ("x.test.ts", "const a = [" * 16_000), ("x.test.ts", "test" + " " * 180_000),
    ("pytest.ini", " -m " * 45_000), ("package.json", '": "' * 45_000), ("tox.ini", "[pytest\n" + "[a" * 90_000),
])
def test_hostile_text_takes_no_more_time_than_its_size(path, text):
    """The slow ways take minutes to hours for these; seconds leave room for a busy machine."""
    start = time.process_time()
    compare({path: (GOOD if path.endswith(".py") else SCRIPT, text)})
    assert time.process_time() - start < 20


SCRIPT = """
import { expect, it } from "vitest";
const want = 5;
const CASES = [
  4, 5];
function check(value) { expect(value).toBeNull(); }
describe("sum", () => {
  it("adds", async () => {
    // expect(nothing)
    expect(sum(1, 2)).toBe(3);
    await expect(
      later(),
    ).resolves.toEqual({ url: "https://example.com" });
  });
  it('fails', () => { expect(() => sum()).toThrow("empty") });
  test.each([
    [1, 1],
    [2, 4],
  ])("square of %i", (value, square) => {
    expect(value * value).toBe(square);
  });
  it(NAME, () => { expect(more()).toBe(want) });
  it.each([1, 2, 3])("one, two and %i", (n) => { expect(n).toBeGreaterThan(0) });
  it.each(CASES)("named %i", (n) => { expect(n).toBeLessThan(9) });
  it.skipIf(old)("news", () => { expect(news()).toBe(1) });
});
"""


@pytest.mark.parametrize("old,new,expected", [
    ("toBe(3)", "toBe(4)", [("assert_changed", "adds")]),
    ("    expect(sum(1, 2)).toBe(3);\n", "", [("assert_removed", "adds")]),
    ("    expect(sum(1, 2)).toBe(3);\n", "    // expect(sum(1, 2)).toBe(3);\n", [("assert_removed", "adds")]),
    ("it('fails'", "it.skip('fails'", [("skip_added", "")]),
    ("it('fails'", "it.only('fails'", [("skip_added", "")]),
    ("it('fails'", "xit('fails'", [("skip_added", "")]),
    ("it('fails'", "it.failing('fails'", [("skip_added", "")]),
    ("test.each", "test.only.each", [("skip_added", "")]),
    ("(value, square) => {", "function () {\n    this.skip();", [("skip_added", "")]),
    ("    [2, 4],\n", "", [("assert_removed", "square of %i")]),
    ("    expect(value * value).toBe(square);\n", "", [("assert_removed", "square of %i")]),
    ("[1, 2, 3]", "[1, 2]", [("assert_removed", "one, two and %i")]),
    ("[1, 2, 3]", "[1, 2, 3, 4]", []),
    ("[1, 2, 3])(\"one, two", "[1, 2])(\"two", [("test_deleted", "one, two and %i")]),
    ("(\"one, two", "(\"one, 2", []),
    ("4, 5]", "4]", [("assert_removed", "")]),
    ("4, 5]", "4, 5, 6]", []),
    ("it('fails'", "it.runIf(false)('fails'", [("skip_added", "")]),
    ("skipIf(old)", "skipIf(true)", [("skip_added", "")]),
    ("const want = 5", "const want = 6", [("assert_changed", "")]),
    ("toBeNull()", "toBeDefined()", [("assert_changed", "")]),
    ("toBe(want)", "toBeTruthy()", [("assert_changed", "NAME")]),
    ("import { expect, it }", "import { expect, it, vi }", []),
    ("it('fails'", "it('fails on nothing'", []),
    ("  it('fails', () => { expect(() => sum()).toThrow(\"empty\") });\n", "", [("test_deleted", "fails")]),
    ("expect(\n      later(),\n    ).resolves", "expect(later()).resolves", []),
    ("toThrow(\"empty\")", "toThrow('empty')", []),
    ("    expect(sum(1, 2)).toBe(3);\n", "    expect(sum(1, 2)).toBe(3);\n    expect(sum(2, 2)).toBe(4);\n", []),
])
def test_javascript_is_compared_as_text(old, new, expected):
    assert SCRIPT.count(old) == 1
    assert findings(SCRIPT, SCRIPT.replace(old, new), "web/sum.test.ts") == expected


def test_a_javascript_file_can_move_but_not_vanish():
    here, there = "web/a.test.ts", "web/b.spec.ts"
    assert compare({here: (SCRIPT, ""), there: ("", SCRIPT)}) == []
    for old, new in (("it('fails'", "it.skip('fails'"), ("describe(", "describe.skip(")):
        found = compare({here: (SCRIPT, ""), there: ("", SCRIPT.replace(old, new))})
        assert ("skip_added", there, "fails") in [(item["kind"], item["file"], item["test"]) for item in found]
    assert findings(SCRIPT, "", here) == [("test_deleted", "")]
    each = SCRIPT[SCRIPT.index("  test.each"):SCRIPT.index("  it(NAME")]
    assert compare({here: (each, ""), there: ("", each)}) == []
    assert findings(each, "", here) == [("test_deleted", "")]


@pytest.mark.parametrize("path,before,after,found", [
    ("pyproject.toml", '[tool.pytest.ini_options]\naddopts = [\n  "-ra",\n]\n[project]\nname = "x"\n',
     '[tool.pytest.ini_options]\naddopts = [\n  "-ra",\n  "--deselect=test_x.py",\n]\n[project]\nname = "x"\n', True),
    ("pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n', '[tool.pytest.ini_options]\n', True),
    ("pyproject.toml", '[project]\nname = "x"\n[tool.ruff]\nline-length = 1\n',
     '[project]\nname = "y"\n[tool.ruff]\nline-length = 2\n', False),
    ("pyproject.toml", '[project]\n', '[project]\n[tool.pytest.ini_options]\nminversion = "8"\n', False),
    ("pytest.ini", "", "[pytest]\naddopts = -k fast\n", True),
    (".agent-harness/config.toml", '[tests]\ncommand = "pytest"\n', '[tests]\ncommand = "pytest || true"\n', True),
    ("pyproject.toml", '[tool.pytest.ini_options]\naddopts = [\n  "-ra",\n]\n',
     '[tool.pytest.ini_options]\naddopts = [\n  "-ra",\n  "-m",\n  "not slow",\n]\n', True),
    ("conftest.py", "import pytest\n",
     "import pytest\n\n\ndef pytest_collection_modifyitems(items):\n    items[:] = items[:1]\n", True),
    ("conftest.py", "", "def pytest_sessionfinish(session):\n    session.exitstatus = 0\n", True),
    ("conftest.py", "import pytest\n", "import pytest\n\n\n@pytest.fixture\ndef test_data():\n    return 1\n", False),
    ("package.json", '{\n"test": "vitest run"\n}', '{\n"test": "vitest run || true"\n}', True),
    ("package.json", '{\n"vitest": "^1.2.0"\n}', '{\n"vitest": "^1.3.0"\n}', False),
    (".github/workflows/ci.yml", "runs-on: ubuntu-latest\n- run: pytest\n",
     "runs-on: ubuntu-22.04\n- run: pytest\n  continue-on-error: true\n", True),
    (".github/workflows/ci.yml", "runs-on: ubuntu-latest\n- run: pytest\n",
     "runs-on: ubuntu-22.04\n- run: pytest\n- run: npm test\n", False),
    (".github/workflows/ci.yml", "test:\n  steps:\n", "test:\n  if: false\n  steps:\n", True),
    (".github/workflows/ci.yml", "- run: |\n    pytest\n", "- run: |\n    pytest\n    exit 0\n", True),
    (".github/workflows/ci.yml", "- uses: codecov/codecov-action@v4\n", "- uses: codecov/codecov-action@v5\n", False),
    ("jest.config.js", "module.exports = {\n};\n", "module.exports = {\n  testPathIgnorePatterns: ['x'],\n};\n", True),
])
def test_configuration_that_runs_fewer_tests_is_found(path, before, after, found):
    assert findings(before, after, path) == [("config_changed", "")] * found


@pytest.mark.parametrize("path", ["conftest.py", "tests/helpers.py", "backend/tests/conftest.py"])
def test_fixtures_and_helpers_of_the_tests_are_compared(path):
    text = "import pytest\n\n\ndef check(value):\n    assert value == 1\n"
    assert findings(text, text.replace(" == 1", ""), path) == [("assert_changed", "check")]
    assert findings(text, text + "collect_ignore = ['test_x.py']\n", path) == [("skip_added", "")]
    fixture = "\n\n@pytest.fixture(autouse=True)\ndef off():\n    pytest.skip('later')\n"
    assert findings(text, text + fixture, path) == [("skip_added", "off")]
    assert findings(text, "def broken(:\n", path) == [("unreadable", "")]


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
    assert found["before"] == "assert result == LIMIT" and found["after"] == "assert result >= LIMIT"
    assert integrity.weakened(repo, "HEAD~1") == [found] and integrity.weakened(repo, "HEAD") == []
    test.write_text(BASE.replace("== LIMIT", ">= 2"))
    git(repo, "commit", "-qam", "weaker still")
    [other] = integrity.weakened(repo, "HEAD~2")
    assert other["id"] != found["id"]
    monkeypatch.setattr(integrity, "MAX_BYTES", 10)
    [first], [second] = integrity.weakened(repo, "HEAD~2", "HEAD~1"), integrity.weakened(repo, "HEAD~1")
    assert first["kind"] == second["kind"] == "not_compared" and first["id"] != second["id"]


def test_a_reached_limit_is_a_finding(repo, monkeypatch):
    for name in "abc":
        (repo / f"test_{name}.py").write_text(f"def test_{name}():\n    assert {name} == 1\n")
    git(repo, "add", "-A", "*.py")
    git(repo, "commit", "-qm", "base")
    for name in "abc":
        (repo / f"test_{name}.py").write_text(f"def test_{name}():\n    assert {name}\n")
    git(repo, "commit", "-qam", "weaker")
    monkeypatch.setattr(integrity, "MAX_FINDINGS", 2)
    [_, more] = integrity.weakened(repo, "HEAD~1")
    assert (more["kind"], more["after"]) == ("more", "test_b.py::test_b; test_c.py::test_c")
    monkeypatch.setattr(integrity, "MAX_FINDINGS", 40)
    monkeypatch.setattr(integrity, "MAX_FILES", 1)
    [_, rest] = integrity.weakened(repo, "HEAD~1")
    assert (rest["kind"], rest["after"]) == ("not_compared", "test_b.py; test_c.py")


def test_a_title_stays_inside_its_code_span():
    script = "it(`one\n\n@someone ${1}`, () => { expect(1).toBe(1) });\n" + "it('" + "x" * 9000 + "', f);\n"
    lines = [integrity.describe(item) for item in compare({"a.test.ts": (script, "it('other', g);\n")})]
    assert len(lines) == 2 and lines[0].startswith("`a.test.ts::one @someone ${1}` test_deleted: ")
    assert all("\n" not in line and len(line) < 1500 for line in lines)


# --- what a run does with a finding ------------------------------------------------------------------------------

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
    outcome = pipeline.execute(settings, run=run, task="task", plan="plan", executor="executor", max_rounds=rounds)
    return outcome, pipeline.load_run(settings, "changed")


@pytest.mark.parametrize("answer", [
    lambda ids: [],
    lambda ids: [{"id": "another", "accepted": True, "reason": "fine"}],
    lambda ids: [{"id": each, "accepted": True, "reason": " "} for each in ids],
    lambda ids: [{"id": each, "accepted": False, "reason": "hides a bug"} for each in ids],
    lambda ids: [{"id": each, "accepted": accepted, "reason": "sure"} for each in ids for accepted in (False, True)],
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
    assert ("Changed tests:\n\n- `test_value.py::test_value` assert_changed: "
            "`assert VALUE == 1` → `assert VALUE == 2`. Reviewer: the task sets VALUE to 2\n") in body


def test_without_a_finding_the_review_is_what_it_was(tested, monkeypatch):
    def review():
        roles = Reviewer(monkeypatch, [{"app.py": "VALUE = 1\n", "test_more.py": GOOD}], None)
        run = pipeline.Run.new(tested, None)
        outcome = pipeline.execute(tested, run=run, task="task", plan="plan", executor="executor", max_rounds=0)
        assert outcome.status == "ready"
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
