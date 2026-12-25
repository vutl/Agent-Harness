"""Which tests failed, read from a test runner's output.

A run may excuse failures that its base already had, so the rule is: a failure counts as known only under its full
name, and only when the output names every failure it reports. Anything else must block.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# pytest: one line per failure under this header, then "2 failed, 1 error in 0.10s". Log lines that start with
# "ERROR" can come before it (captured output), never as names.
_PYTEST_HEADER = re.compile(r"=+ short test summary info =+")
_PYTEST_FAILURE = re.compile(r"(?:FAILED|ERROR) (?=[^\s(])|SUBFAILED(?=[\[( ])")
_PYTEST_TOTAL = re.compile(r"(?:=+ )?((?:\d+ [a-z ]+, )*\d+ [a-z ]+) in \d+(?:\.\d+)?s\b")
_PYTEST_FAILED = re.compile(r"(\d+) (?:failed|errors?)\b")
_PYTEST_STOPPED = re.compile(r"!+ (?:stopping after |Interrupted: )")
# unittest: a line of 70 "=", then the name; the totals come last.
_UNITTEST_RULE = "=" * 70
_UNITTEST_FAILURE = re.compile(r"(?:ERROR|FAIL|UNEXPECTED SUCCESS): (.+)")
_UNITTEST_TOTAL = re.compile(r"FAILED \(([a-z ]+=\d+(?:, [a-z ]+=\d+)*)\)")
_UNITTEST_FAILED = re.compile(r"(?:^|, )(?:failures|errors|unexpected successes)=(\d+)")
# go: subtests are indented; a package that failed without naming a test did not build, or a panic ended it.
_GO_FAILURE = re.compile(r" *--- FAIL: (\S+)")
_GO_PACKAGE = re.compile(r"(FAIL|ok  |\?   )\t\S")
_GO_PANIC = re.compile(r"panic: ")
# jest: "FAIL file", then "  ● suite › test" for each failure. vitest: " FAIL  file > suite > test".
_JS_FAILURE = re.compile(r" *FAIL +((?:\|[^|]+\| )?(\S+).*)")
_JEST_TEST = re.compile(r"  ● (?!Console$)(.+)")


@dataclass
class Failures:
    names: set[str] = field(default_factory=set)
    complete: bool = True  # every failure the output reports is in ``names``


def _pytest_name(text: str) -> str:
    """The node id without its " - message". A parameter may hold spaces and dashes, so look behind its bracket."""
    start = max(text.find("::"), 0)
    dash, bracket = text.find(" - ", start), text.find("[", start)
    if bracket >= 0 and (dash < 0 or bracket < dash):
        end = text.rfind("] - ")
        return text[:end + 1] if end >= bracket else text
    return text if dash < 0 else text[:dash]


def _pytest(lines: list[str], found: Failures) -> None:
    headers = any(_PYTEST_HEADER.fullmatch(line) for line in lines)
    listing, named = not headers, 0
    for line in lines:
        if _PYTEST_HEADER.fullmatch(line):
            listing = True
        elif total := _PYTEST_TOTAL.match(line):
            if named < sum(int(count) for count in _PYTEST_FAILED.findall(total[1])):
                found.complete = False
            listing, named = not headers, 0
        elif _PYTEST_STOPPED.match(line):
            found.complete = False  # the tests after this point never ran
        elif listing and (failure := _PYTEST_FAILURE.match(line)):
            found.names.add(_pytest_name(line[failure.end():].strip()))
            named += 1


def _unittest(lines: list[str], found: Failures) -> None:
    named, before = 0, ""
    for line in lines:
        if total := _UNITTEST_TOTAL.fullmatch(line):
            if named < sum(int(count) for count in _UNITTEST_FAILED.findall(total[1])):
                found.complete = False
            named = 0
        elif (failure := _UNITTEST_FAILURE.fullmatch(line)) and (before == _UNITTEST_RULE or line.startswith("UNEXP")):
            found.names.add(failure[1])
            named += 1
        before = line


def _go(lines: list[str], found: Failures) -> None:
    named, panicked = 0, False
    for line in lines:
        if failure := _GO_FAILURE.match(line):
            found.names.add(failure[1])
            named += 1
        elif package := _GO_PACKAGE.match(line):
            if package[1] == "FAIL" and (panicked or not named):
                found.complete = False
            named, panicked = 0, False
        elif _GO_PANIC.match(line):
            panicked = True


def _javascript(lines: list[str], found: Failures) -> None:
    file, tests = "", {}
    for line in lines:
        if failure := _JS_FAILURE.fullmatch(line):
            if " > " in failure[1]:
                found.names.add(failure[1])
                file = ""
            else:
                file = failure[2]
                tests.setdefault(file, set())
        elif file and (test := _JEST_TEST.fullmatch(line)):
            tests[file].add(f"{file} ● {test[1]}")
        elif line.startswith("PASS "):
            file = ""
    for name, failed in tests.items():
        found.names.update(failed or {name})


def parse(output: str) -> Failures:
    lines = [line.rstrip("\r") for line in output.split("\n")]
    found = Failures()
    for reader in (_pytest, _unittest, _go, _javascript):
        reader(lines, found)
    return found
