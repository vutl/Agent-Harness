"""Which tests failed, read from a test runner's output.

A run may excuse failures that its base already had. The rule: a failure is known only under its full name, and only
in output that is shown to name every failure, which means that the names add up to the runner's own totals. Where a
name is ambiguous it keeps more text, never less: too long a name blocks a run, too short a name lets a failure pass.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_PYTEST_SECTION = re.compile(r"=+ (ERRORS|FAILURES|short test summary info) =+")  # in the order of one run
_PYTEST_FAILURE = re.compile(r"(FAILED|ERROR|SUBFAILED(?=[\[( ])) ?(\S.*)")
_PYTEST_BARE = re.compile(r"(?:FAILED|ERROR) (\S.*::.*)")
_PYTEST_TOTAL = re.compile(r"(?:=+ )?((?:\d{1,9} [a-z ]+, )*\d{1,9} [a-z ]+) in \d+(?:\.\d+)?s\b")
_PYTEST_FAILED = re.compile(r"\b(\d{1,9}) (?:failed|errors?)\b")
_PYTEST_STOPPED = re.compile(r"!+ .+ !+")  # -x, --maxfail, an interrupted collection, Ctrl-C, pytest.exit
_PYTEST_PLAIN_ID = re.compile(r".*\.py(?:::\w+)*|[^\s.:]+(?:::\w+)+")

_UNITTEST_RULE, _UNITTEST_DASHES = "=" * 70, "-" * 70
_UNITTEST_FAILURE = re.compile(r"(ERROR|FAIL): (.+)")
_UNITTEST_SUCCESS = re.compile(r"(UNEXPECTED SUCCESS): (.+)")
_UNITTEST_TOTAL = re.compile(r"FAILED \(([a-z ]+=\d{1,9}(?:, [a-z ]+=\d{1,9})*)\)")
_UNITTEST_FAILED = re.compile(r"(?:^|, )(?:failures|errors|unexpected successes)=(\d{1,9})")

_GO_FAILURE = re.compile(r" *--- FAIL: (\S+)")
_GO_PACKAGE = re.compile(r"(FAIL|ok  |\?   )\t(\S+)")

_VITEST_SECTION = re.compile(r"⎯+ (?:Failed (Suites|Tests) (\d{1,9})|Unhandled .+) ⎯+")
_VITEST_FAILURE = re.compile(r" FAIL  (\S.*)")
_VITEST_ERROR = re.compile(r"[\w. ]*Error\b")  # the line after a name
_VITEST_TOTAL = re.compile(r" +(Test Files|Tests|Errors)  +(?:(\d{1,9}) (?:failed|errors?))?.*")
_JEST_FILE = re.compile(r" ?FAIL (\S.*)")
_JEST_TIME = re.compile(r" \(\d[\d.]* m?s(?:, [^()]*)?\)$")
_JEST_TEST = re.compile(r"  ● (.+)")
_JEST_TOTAL = re.compile(r"(Test Suites|Tests): +(\S.*) total")
_JEST_FAILED = re.compile(r"(\d{1,9}) failed, ")
_JEST_PARTIAL = re.compile(r"\d of \d+$")  # "1 of 5 total": --bail left the others out
_JEST_SUITE_FAILED = "Test suite failed to run"


@dataclass
class Failures:
    names: set[str] = field(default_factory=set)
    complete: bool = False  # ``names`` is shown to hold every failure of the run


def _total(counts: Iterable[str]) -> int:
    return sum(int(count) for count in counts)


def _pytest_name(kind: str, text: str) -> str:
    """The node id without its " - message" where the line shows clearly where the id ends."""
    if kind == "SUBFAILED":
        return text
    plain, dash, _message = text.partition("[")[0].partition(" - ")
    if dash and _PYTEST_PLAIN_ID.fullmatch(plain) and ".py::" not in text[len(plain):]:  # "a - b.py" is a file name too
        return plain
    # The last "] - " is at or after the end of a parametrised id. A line that ends in "]" may be an id without a
    # message (pytest drops it when the id is long), so it stays whole.
    end = -1 if text.endswith("]") else text.rfind("] - ")
    return text[:end + 1] if end >= 0 else text


def _pytest(lines: list[str]) -> Failures | None:
    if not any(pattern.match(line) for line in lines for pattern in (_PYTEST_SECTION, _PYTEST_TOTAL)):
        # Not pytest itself but a script that reports in its format, without totals.
        names = {_pytest_name("", failure[1].strip()) for line in lines if (failure := _PYTEST_BARE.match(line))}
        return Failures(names, complete=True) if names else None
    found = Failures(complete=True)
    named: set[tuple[str, str]] = set()
    section = ""
    for line in lines:
        if header := _PYTEST_SECTION.fullmatch(line):
            if header[1] <= section:  # a new run, and the one before it had no total
                found.complete = False
            section = header[1]
        elif total := _PYTEST_TOTAL.match(line):
            if len(named) != _total(_PYTEST_FAILED.findall(total[1])):
                found.complete = False
            section, named = "", set()
        elif _PYTEST_STOPPED.fullmatch(line):
            found.complete = False
        elif section[:1] == "s" and (failure := _PYTEST_FAILURE.match(line)):  # log lines come before the listing
            name = _pytest_name(failure[1], failure[2].strip())
            named.add((failure[1], name))
            found.names.add(name)
    found.complete = found.complete and not section
    return found


def _unittest(lines: list[str]) -> Failures | None:
    found = Failures(complete=True)
    named: set[tuple[str, str]] = set()
    seen, before = False, ""
    kind, name = "", ""
    for line in lines:
        if kind and line != _UNITTEST_DASHES:  # a docstring, or the message of a subtest
            name += f"\\n{line}"
        elif kind:
            named.add((kind, name))
            found.names.add(name)
            kind = ""
        elif total := _UNITTEST_TOTAL.fullmatch(line):
            seen = True
            if len(named) != _total(_UNITTEST_FAILED.findall(total[1])):
                found.complete = False
            named = set()
        elif before == _UNITTEST_RULE and (failure := _UNITTEST_FAILURE.fullmatch(line)):
            seen, kind, name = True, failure[1], failure[2]
        elif failure := _UNITTEST_SUCCESS.fullmatch(line):
            seen = True
            named.add((failure[1], failure[2]))
            found.names.add(failure[2])
        before = line
    found.complete = found.complete and not named and not kind
    return found if seen else None


def _go(lines: list[str]) -> Failures | None:
    found = Failures(complete=True)
    tests: set[str] = set()
    failed = panicked = False
    for line in lines:
        if failure := _GO_FAILURE.match(line):
            failed = True
            tests.add(failure[1])
        elif package := _GO_PACKAGE.match(line):  # it follows the tests of the package
            if package[1] == "FAIL":
                failed = True
                found.names.update(f"{package[2]}.{test}" for test in tests)
            if bool(tests) != (package[1] == "FAIL"):  # a failed build names no test
                found.complete = False
            tests = set()
        elif line.startswith("panic: "):  # the tests after it never ran
            panicked = True
    found.names |= tests
    found.complete = found.complete and not panicked and not tests  # a test without its package could be any package's
    return found if failed else None


def _vitest(lines: list[str]) -> Failures | None:
    names: dict[str, set[str]] = {"Suites": set(), "Tests": set(), "": set()}
    listed, totals = {"Suites": 0, "Tests": 0}, {"Test Files": 0, "Tests": 0, "Errors": 0}
    section, finished, unhandled = "", False, False
    title = ""
    for line in lines:
        if title and line.strip() and not _VITEST_FAILURE.fullmatch(line) and not _VITEST_ERROR.match(line):
            title += f"\\n{line}"  # a title may have more than one line
            continue
        if title:
            names[section].add(title)
        title = ""
        if header := _VITEST_SECTION.fullmatch(line):
            section = header[1] or ""
            if section:
                listed[section] += int(header[2])
            else:
                unhandled = True
        elif failure := _VITEST_FAILURE.fullmatch(line):
            title = failure[1]
        elif total := _VITEST_TOTAL.fullmatch(line):
            finished = finished or total[1] == "Test Files"
            totals[total[1]] += int(total[2] or 0)
    found = set().union(*names.values())
    if not found and not unhandled and not any(totals.values()):
        return None
    files = {name.partition(" > ")[0].partition(" [ ")[0] for name in found}
    return Failures(found, complete=finished and not unhandled and not totals["Errors"] and not names[""]
                    and len(files) == totals["Test Files"] and len(names["Suites"]) == listed["Suites"]
                    and len(names["Tests"]) == listed["Tests"] == totals["Tests"])


def _jest(lines: list[str]) -> Failures | None:
    found = Failures(complete=True)
    files: dict[str, set[str]] = {}
    seen, file, suites = False, "", 0
    title = ""
    for line in lines:
        if title and line.strip():  # a title may have more than one line; an empty line follows it
            title += f"\\n{line}"
            continue
        if title and title != "Console":
            files[file].add(title)
        title = ""
        if failure := _JEST_FILE.fullmatch(line):
            seen, file = True, _JEST_TIME.sub("", failure[1])
            files.setdefault(file, set())
        elif line.startswith("PASS "):
            file = ""
        elif file and (test := _JEST_TEST.fullmatch(line)):
            title = test[1]
        elif total := _JEST_TOTAL.fullmatch(line):
            failed = _total(_JEST_FAILED.findall(total[2]))
            seen = seen or failed > 0
            if _JEST_PARTIAL.search(total[2]):
                found.complete = False
            if total[1] == "Test Suites":
                suites, file = failed, ""
                continue
            tests = sum(len(names - {_JEST_SUITE_FAILED}) for names in files.values())
            if tests != failed or len(files) != suites or not all(files.values()):
                found.complete = False
            found.names |= _jest_names(files)
            files = {}
    found.names |= _jest_names(files)
    found.complete = found.complete and not files
    return found if seen else None


def _jest_names(files: dict[str, set[str]]) -> set[str]:
    return {f"{file} ● {test}" if test else file for file, tests in files.items() for test in tests or {""}}


def parse(output: str) -> Failures:
    lines = [line.rstrip("\r") for line in output.split("\n")]
    found = [result for reader in (_pytest, _unittest, _go, _vitest, _jest) if (result := reader(lines)) is not None]
    return Failures(set().union(*(result.names for result in found)),
                    complete=bool(found) and all(result.complete for result in found))


def known(output: str) -> set[str]:
    """The failures of a base run that a later run may repeat: none when the listing is not complete."""
    found = parse(output)
    return found.names if found.complete else set()
