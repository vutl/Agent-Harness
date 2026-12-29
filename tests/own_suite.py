"""Run this repository's own test suite in the macOS sandbox, as ``ah do`` would for any project (macOS CI only).

    AH_TESTBOX_BUNDLE=<bundle with pytest> python tests/own_suite.py <results of the normal run>

Every test of the normal run must have the same outcome in the sandbox. Only a test with the marker ``outside_sandbox``
may be missing there, and it must have passed in the normal run.
"""

import json
import os
import sys
from pathlib import Path

from agent_harness import config, gitops, testbox

ROOT = Path(__file__).resolve().parent.parent
RESULTS = "own-suite.jsonl"
COMMAND = (f"AH_TEST_IN_SANDBOX=1 AH_TEST_RESULTS={RESULTS} python -m pytest -q -rfE -p no:cacheprovider "
           "-m 'not seatbelt and not outside_sandbox'")


def read(path: Path) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """The last outcome of each test, the errors of the failed ones, and the tests marked ``outside_sandbox``."""
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return ({name: outcome for name, outcome, _ in lines}, {name: str(detail) for name, _, detail in lines},
            {name for name, _, detail in lines if detail is True})


def main() -> int:
    expected, _errors, marked = read(Path(sys.argv[1]))
    settings = config.load(ROOT)
    settings.data["tests"].update(dependency_dir=os.environ["AH_TESTBOX_BUNDLE"], timeout=1500)
    worktree, _base, _branch = gitops.create_worktree(settings, "own-suite")
    result = testbox.run(settings, worktree, COMMAND, log=print)
    print(result.output.decode("utf-8", errors="replace"))
    print(f"sandbox: {result.status}, exit code {result.exit_code}, {result.duration:.0f} s. {result.reason}")
    inside, errors, _marked = read(worktree / RESULTS) if (worktree / RESULTS).is_file() else ({}, {}, set())
    problems = [f"{name}: {outcome} outside, {inside.get(name, 'not run')} inside: {errors.get(name, '')}"
                for name, outcome in expected.items()
                if outcome == "collected"  # never ran
                or inside.get(name) != outcome and not (name in marked and outcome == "passed")]
    print(f"{len(expected)} tests, {len(inside)} of them in the sandbox, {len(marked)} marked, "
          f"{len(problems)} different", *problems, sep="\n")
    return 0 if inside and not problems and result.status == "completed" and result.exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
