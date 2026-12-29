"""Failure names from real runner output: a new failure must never pass as one the base already had."""

import time
from types import SimpleNamespace

import pytest

from agent_harness import failed_tests, integrate, pipeline

RULE = "=" * 70
DASHES = "-" * 70


def unittest_output(*failures, total, ran=3):
    blocks = "".join(f"{RULE}\n{failure}\n{DASHES}\nTraceback (most recent call last):\nValueError: x\n\n"
                     for failure in failures)
    return f"F.E\n{blocks}{DASHES}\nRan {ran} tests in 0.001s\n\nFAILED ({total})\n"


def pytest_output(*failures, total, captured=""):
    return (f"F.E  [100%]\n=================================== FAILURES ===================================\n{captured}"
            "=========================== short test summary info ============================\n"
            + "".join(f"{failure}\n" for failure in failures) + f"{total} in 0.02s\n")


def judge(base, output):
    return pipeline.judge_tests(False, "failed", output, failed_tests.known(base))


def test_unittest_swapped_failure_is_new():
    base = unittest_output("ERROR: test_a (t.T.test_a)", total="errors=1")
    swapped = unittest_output("ERROR: test_b (t.T.test_b)", total="errors=1")
    assert judge(base, base)[0] is True
    assert judge(base, swapped) == (False, "failed", {"test_b (t.T.test_b)"})


def test_unittest_names_every_kind_of_failure():
    output = unittest_output(
        "ERROR: test_imp (unittest.loader._FailedTest.test_imp)", "ERROR: setUpClass (test_u.S)",
        "FAIL: test_a (test_u.T.test_a)\nDoc line.", "FAIL: test_s (test_u.T.test_s) [m] (i=0)",
        "FAIL: test_s (test_u.T.test_s) [m] (i=1)",
        total="failures=3, errors=2, skipped=4, expected failures=1, unexpected successes=1")
    output = output.replace(f"{DASHES}\nRan", f"UNEXPECTED SUCCESS: test_u (test_u.T.test_u)\n{DASHES}\nRan")
    found = failed_tests.parse(output)
    assert found.complete and found.names == {
        "test_imp (unittest.loader._FailedTest.test_imp)", "setUpClass (test_u.S)",
        "test_a (test_u.T.test_a)\\nDoc line.",
        "test_s (test_u.T.test_s) [m] (i=0)", "test_s (test_u.T.test_s) [m] (i=1)", "test_u (test_u.T.test_u)"}


def test_unittest_unnamed_failure_excuses_nothing():
    # Before Python 3.11 an unexpected success was only counted, not named.
    base = unittest_output("FAIL: test_a (t.T)", total="failures=1")
    output = unittest_output("FAIL: test_a (t.T)", total="failures=1, unexpected successes=1")
    passed, summary, new = judge(base, output)
    assert not passed and not new and "does not name every failure" in summary


def test_unittest_ignores_log_lines_and_reads_two_runs():
    one = unittest_output("FAIL: test_a (t.T.test_a)", total="failures=1")
    two = unittest_output("FAIL: test_b (t.T.test_b)", total="failures=1")
    found = failed_tests.parse("ERROR: could not connect\nFAIL: not a test\n" + one + two)
    assert found.complete and found.names == {"test_a (t.T.test_a)", "test_b (t.T.test_b)"}


def test_pytest_ids_are_not_cut_at_a_space():
    base = pytest_output("FAILED t.py::test_p[a b] - assert 0", total="1 failed")
    output = pytest_output("FAILED t.py::test_p[a c] - assert 0", total="1 failed")
    assert judge(base, base)[0] is True
    assert judge(base, output)[2] == {"t.py::test_p[a c]"}


@pytest.mark.parametrize("line, name", [
    ("FAILED t.py::a", "t.py::a"),
    ("FAILED t.py::a - assert [1] == [2]", "t.py::a"),
    ("FAILED t.py::a - x::y[0] - z", "t.py::a"),
    ("FAILED t.py::a[x y]", "t.py::a[x y]"),
    ("FAILED t.py::a[x] - assert 0", "t.py::a[x]"),
    # The line ends in "]": perhaps an id that is too long for a message. The whole text stays the name.
    ("FAILED t.py::a[x] - assert 1 in [2]", "t.py::a[x] - assert 1 in [2]"),
    ("FAILED t.py::a[x] - left]", "t.py::a[x] - left]"),
    ("FAILED t.yml::first - case", "t.yml::first - case"),
    ("FAILED t.py::a[x] - y] - assert 0", "t.py::a[x] - y]"),
    ("FAILED my dir/t.py::C::a - assert 0", "my dir/t.py::C::a"),
    ("FAILED t.py - one.py::a", "t.py - one.py::a"),
    ("ERROR t.py", "t.py"),
    ("ERROR t.py - ImportError: no", "t.py"),
    ("SUBFAILED[case] (i=0) t.py::a - assert 0 == 5", "[case] (i=0) t.py::a - assert 0 == 5"),
])
def test_pytest_names(line, name):
    assert failed_tests.parse(pytest_output(line, total="1 failed")).names == {name}


def test_pytest_ignores_captured_log_lines():
    captured = ("ERROR    lib.mod:mod.py:12 boom\nERROR printed by the app\nFAILED printed by the app\n")
    output = pytest_output("FAILED t.py::a - assert 0", "ERROR t.py::a - RuntimeError: late",
                           total="1 failed, 7 passed, 1 warning, 1 error", captured=captured)
    found = failed_tests.parse(output)
    assert found.complete and found.names == {"t.py::a"}


@pytest.mark.parametrize("output", [
    "F [100%]\n1 failed, 3 passed in 0.02s\n",                                             # --no-summary
    pytest_output("FAILED t.py::a - assert 0", total="1 failed, 2 errors"),                 # -r f
    "=== 1 failed in 0.02s ===\n" + pytest_output("FAILED t.py::a - x", total="1 failed"),  # two runs, one unnamed
    "=== FAILURES ===\nassert 0\n" + pytest_output("FAILED t.py::a - x", total="1 failed"),  # -qq -rN, then a full run
    pytest_output("FAILED t.py::a - x", "!!!!!!!!!! stopping after 1 failures !!!!!!!!!!", total="1 failed"),
    pytest_output("ERROR t.py", "!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!", total="1 error"),
    pytest_output("FAILED t.py::a - x", "!!!!!!!!!!!!!!! KeyboardInterrupt !!!!!!!!!!!!!!!", total="1 failed"),
])
def test_pytest_incomplete_listing_excuses_nothing(output):
    assert not failed_tests.parse(output).complete
    assert pipeline.judge_tests(False, "failed", output, {"t.py", "t.py::a"})[0] is False


def test_pytest_reads_every_run_of_a_command():
    output = (pytest_output("FAILED a.py::a - x", total="1 failed")
              + pytest_output("FAILED b.py::b - x", total="=== 1 failed, 2 passed"))
    found = failed_tests.parse(output)
    assert found.complete and found.names == {"a.py::a", "b.py::b"}


def test_pytest_listing_must_close_with_its_total():
    listed = pytest_output("FAILED t.py::a - x", total="1 failed")
    quiet = listed.replace("1 failed in 0.02s\n", "")  # -qq prints no total
    assert judge(listed, listed)[0] is True
    assert judge(listed, quiet)[0] is False
    assert judge(quiet, listed)[0] is False


def test_pytest_application_output_is_never_a_name():
    output = "ERROR service unavailable\nERROR a::b\nF [100%]\n1 failed in 0.02s\n"
    found = failed_tests.parse(output)
    assert not found.names and not found.complete
    passed, summary, new = pipeline.judge_tests(False, "1 failed", output, {"service unavailable", "a::b"})
    assert not passed and not new and "does not name every failure" in summary


def test_a_new_failure_under_a_repeated_name_is_not_excused():
    one = unittest_output("FAIL: test_s (t.T.test_s) (i=1)", total="failures=1")
    two = unittest_output("FAIL: test_s (t.T.test_s) (i=1)", "FAIL: test_s (t.T.test_s) (i=1)", total="failures=2")
    assert judge(one, one)[0] is True
    assert judge(one, two)[0] is False


def test_unittest_listing_must_close_with_its_total():
    output = unittest_output("FAIL: test_a (t.T.test_a)", total="failures=1")
    assert failed_tests.known(output) == {"test_a (t.T.test_a)"}
    assert not failed_tests.known(output[:output.index("FAILED (")])


def test_unittest_subtest_message_of_two_lines_is_one_name():
    one = unittest_output("FAIL: test_a (t.T.test_a) [case\none]", total="failures=1")
    assert judge(one, one)[0] is True
    assert judge(one, one.replace("\none]", "\ntwo]"))[2] == {"test_a (t.T.test_a) [case\\ntwo]"}
    assert not failed_tests.known(one[:one.index(f"{DASHES}\nTraceback")])


GO = "--- FAIL: TestA (0.00s)\n    --- FAIL: TestA/x (0.00s)\nFAIL\nFAIL\tex/p\t0.1s\nok  \tex/q\t0.1s\n"


def test_go_names_carry_package_and_subtest():
    assert failed_tests.known(GO) == {"ex/p.TestA", "ex/p.TestA/x"}
    assert judge(GO, GO)[0] is True
    assert judge(GO, GO.replace("TestA/x", "TestA/y"))[2] == {"ex/p.TestA/y"}
    assert judge(GO, GO.replace("ex/p", "ex/r"))[2] == {"ex/r.TestA", "ex/r.TestA/x"}


@pytest.mark.parametrize("output", [
    GO + "FAIL\tex/r [build failed]\n",
    GO.replace("FAIL\nFAIL\t", "panic: boom [recovered]\nFAIL\t"),
    "--- FAIL: TestA (0.00s)\npanic: boom\n\ngoroutine 7 [running]:\n",  # a compiled test binary has no package line
    GO + "--- FAIL: TestB (0.00s)\n",
    "--- FAIL: TestA (0.00s)\nFAIL\n",
])
def test_go_incomplete_listing_excuses_nothing(output):
    assert not failed_tests.known(output)


JEST = ("FAIL src/b.test.js\n  ● Test suite failed to run\n\nPASS src/c.test.js\n  ● Console\n\n"
        "FAIL src/a one.test.js (5.2 s, 90 MB heap size)\n  ● Console\n\n  ● suite › adds a\n\n"
        "Test Suites: 2 failed, 1 passed, 3 total\nTests:       1 failed, 4 passed, 5 total\n")


def test_jest_names_the_test_not_only_the_file():
    assert failed_tests.known(JEST) == {"src/b.test.js ● Test suite failed to run",
                                        "src/a one.test.js ● suite › adds a"}
    assert judge(JEST, JEST)[0] is True
    assert judge(JEST, JEST.replace("adds a", "adds b"))[2] == {"src/a one.test.js ● suite › adds b"}
    assert judge(JEST, JEST.replace("a one", "a two"))[2] == {"src/a two.test.js ● suite › adds a"}


def test_jest_title_of_two_lines_is_one_name():
    one = JEST.replace("adds a\n", "adds\n    one\n")
    assert judge(one, one)[0] is True
    assert not judge(one, one.replace("    one\n", "    two\n"))[0]


@pytest.mark.parametrize("old, new", [
    ("Tests:       1 failed", "Tests:       2 failed"), ("Test Suites: 2 failed", "Test Suites: 3 failed"),
    ("3 total", "3 of 9 total"), ("  ● suite › adds a\n", ""), ("Tests:       1 failed, 4 passed, 5 total\n", ""),
])
def test_jest_totals_must_match(old, new):
    assert old in JEST and not failed_tests.known(JEST.replace(old, new))


VITEST = ("⎯⎯⎯⎯⎯⎯ Failed Suites 2 ⎯⎯⎯⎯⎯⎯⎯\n\n FAIL  src/b.test.js [ src/b.test.js ]\n FAIL  src/h.test.js > s\n\n"
          "⎯⎯⎯⎯⎯⎯⎯ Failed Tests 1 ⎯⎯⎯⎯⎯⎯⎯\n\n FAIL  src/a.test.js > suite > adds a\n\n"
          " Test Files  3 failed | 1 passed (4)\n      Tests  1 failed | 1 passed | 1 skipped (3)\n")


def test_vitest_names_the_test_not_only_the_file():
    assert failed_tests.known(VITEST) == {"src/b.test.js [ src/b.test.js ]", "src/h.test.js > s",
                                          "src/a.test.js > suite > adds a"}
    assert judge(VITEST, VITEST)[0] is True
    assert judge(VITEST, VITEST.replace("adds a", "adds b"))[2] == {"src/a.test.js > suite > adds b"}


def test_vitest_title_of_two_lines_is_one_name():
    one = VITEST.replace("adds a\n", "adds\none\nAssertionError: expected 1 to be 2\n")
    assert "src/a.test.js > suite > adds\\none" in failed_tests.known(one)
    assert judge(one, one.replace("adds\none", "adds\ntwo"))[2] == {"src/a.test.js > suite > adds\\ntwo"}


@pytest.mark.parametrize("old, new", [
    ("Tests  1 failed", "Tests  2 failed"), ("Failed Tests 1", "Failed Tests 2"),
    ("Failed Suites 2", "Failed Suites 3"), ("Test Files  3 failed", "Test Files  4 failed"),
    (" Test Files  3 failed | 1 passed (4)\n", ""), ("1 skipped (3)\n", "1 skipped (3)\n     Errors  1 error\n"),
    (" Test Files", "⎯⎯⎯⎯⎯⎯ Unhandled Errors ⎯⎯⎯⎯⎯⎯\n Test Files"),
])
def test_vitest_totals_must_match(old, new):
    assert old in VITEST and not failed_tests.known(VITEST.replace(old, new))


@pytest.mark.parametrize("unnamed", [
    "⎯⎯⎯ Unhandled Errors ⎯⎯⎯\n\n Test Files  1 passed (1)\n      Tests  1 passed (1)\n     Errors  1 error\n",
    "Test Suites: 1 failed, 1 total\nTests:       1 failed, 1 total\n",
    "FAIL\tex/r [build failed]\n",
])
def test_one_runner_does_not_vouch_for_another(unnamed):
    listed = pytest_output("FAILED t.py::a - x", total="1 failed")
    assert judge(listed, listed)[0] is True
    assert judge(listed, listed + unnamed)[0] is False


def test_integration_excuses_nothing_when_the_run_did_not_end_normally(tmp_path, monkeypatch):
    listed = pytest_output("FAILED t.py::a - x", total="1 failed")
    settings = SimpleNamespace(section=lambda _name: {"command": "run-tests"})
    monkeypatch.setattr(pipeline, "tests_command", lambda _settings: "run-tests")
    monkeypatch.setattr(integrate, "clean_artifacts", lambda *_args: None)
    known = {}
    for complete in (True, False):
        result = pipeline.TestOutcome("failed", "1 failed", complete=complete)

        def run(_settings, _cwd, log, result=result, **_kwargs):
            log.write_text(listed, encoding="utf-8")
            return result

        monkeypatch.setattr(integrate, "run_tests_outcome", run)
        baseline = integrate.goal_baseline(settings, tmp_path, "sha", tmp_path / "logs")
        known[complete] = baseline["failing"], integrate._known({"baseline": {"failing": ["t.py::a"]}}, result)
    assert known == {True: (["t.py::a"], {"t.py::a"}), False: ([], set())}


def test_long_hostile_lines_are_read_in_linear_time():
    lines = ["=" * 400_000, "1 a, " * 80_000, "1" * 400_000 + " a in 1s", "FAILED " + "a::" * 130_000 + "[",
             "FAILED " + "a.py - " * 60_000, "FAILED a[" + "] - " * 100_000, "! " * 200_000, "\u23af" * 400_000,
             "FAIL x" + " (1 s" * 80_000, "Tests: " + "1" * 400_000, "FAILED (a=" + "1" * 400_000 + ")"]
    lines += [start + " " * 400_000 + "x" for start in (
        "", "1 ", "=", "!", "!!! x", "Tests:", "Test Suites: 1", "Tests: 1 of 2", " Tests", " Test Files  1", "FAIL",
        "FAIL x", " FAIL  x", "  ●", "FAILED ", "FAILED a.py", "ERROR: ", "--- FAIL:", "⎯", "⎯ Unhandled")]
    start = time.monotonic()
    for line in lines:
        failed_tests.parse(line)
        failed_tests.parse(f"=== short test summary info ===\n{line}\n1 failed in 0.1s\n")
    assert time.monotonic() - start < 5
