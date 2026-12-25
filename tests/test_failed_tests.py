"""Failure names from real runner output: a new failure must never pass as one the base already had."""

import pytest

from agent_harness import failed_tests, pipeline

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
    return pipeline.judge_tests(False, "failed", output, failed_tests.parse(base).names)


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
        "test_imp (unittest.loader._FailedTest.test_imp)", "setUpClass (test_u.S)", "test_a (test_u.T.test_a)",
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
    ("FAILED t.py::a[x] - assert 1 in [2]", "t.py::a[x]"),
    ("FAILED t.py::a[x] - y] - assert 0", "t.py::a[x] - y]"),
    ("FAILED my dir/t.py::C::a - assert 0", "my dir/t.py::C::a"),
    ("ERROR t.py", "t.py"),
    ("ERROR t.py - ImportError: no", "t.py"),
    ("SUBFAILED[case] (i=0) t.py::a - assert 0 == 5", "[case] (i=0) t.py::a"),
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
    pytest_output("FAILED t.py::a - x", "!!!!!!!!!! stopping after 1 failures !!!!!!!!!!", total="1 failed"),
    pytest_output("ERROR t.py", "!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!", total="1 error"),
])
def test_pytest_incomplete_listing_excuses_nothing(output):
    assert not failed_tests.parse(output).complete
    assert pipeline.judge_tests(False, "failed", output, {"t.py", "t.py::a"})[0] is False


def test_pytest_reads_every_run_of_a_command():
    output = (pytest_output("FAILED a.py::a - x", total="1 failed")
              + pytest_output("FAILED b.py::b - x", total="=== 1 failed, 2 passed"))
    found = failed_tests.parse(output)
    assert found.complete and found.names == {"a.py::a", "b.py::b"}


def test_go_subtests_and_unnamed_package_failures():
    base = "--- FAIL: TestA (0.00s)\n    --- FAIL: TestA/x (0.00s)\nFAIL\nFAIL\tex/p\t0.1s\nok  \tex/q\t0.1s\n"
    subtest = base.replace("ok  \t", "").replace("TestA/x", "TestA/y")
    assert judge(base, base)[0] is True
    assert judge(base, subtest)[2] == {"TestA/y"}
    assert judge(base, base + "FAIL\tex/r [build failed]\n")[0] is False
    assert judge(base, base.replace("FAIL\nFAIL\t", "panic: boom\n\nFAIL\tex/p\t0.1s\nFAIL\t"))[0] is False


def test_jest_and_vitest_name_the_test_not_only_the_file():
    jest = ("FAIL src/b.test.js\n  ● Test suite failed to run\n\nPASS src/c.test.js\n  ● Console\n\n"
            "FAIL src/a.test.js (5.2 s)\n  ● Console\n\n  ● suite › adds a\n\nTests:       1 failed, 1 total\n")
    assert failed_tests.parse(jest).names == {"src/b.test.js ● Test suite failed to run",
                                              "src/a.test.js ● suite › adds a"}
    assert judge(jest, jest)[0] is True
    assert judge(jest, jest.replace("adds a", "adds b"))[2] == {"src/a.test.js ● suite › adds b"}
    vitest = " FAIL  src/b.test.js [ src/b.test.js ]\n FAIL  src/a.test.js > suite > adds a\n"
    assert failed_tests.parse(vitest).names == {"src/b.test.js", "src/a.test.js > suite > adds a"}
    assert judge(vitest, vitest.replace("adds a", "adds b"))[2] == {"src/a.test.js > suite > adds b"}
