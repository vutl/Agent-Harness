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
COMMAND = (f"AH_TEST_RESULTS={RESULTS} python -m pytest -q -rfE -p no:cacheprovider "
           "-m 'not seatbelt and not outside_sandbox'")


def read(path: Path) -> tuple[dict[str, str], set[str]]:
    """The last outcome of each test, and the tests that are marked ``outside_sandbox``."""
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {line[0]: line[1] for line in lines}, {line[0] for line in lines if line[2:] == [True]}


def main() -> int:
    expected, marked = read(Path(sys.argv[1]))
    settings = config.load(ROOT)
    settings.data["tests"].update(dependency_dir=os.environ["AH_TESTBOX_BUNDLE"], timeout=1500)
    worktree, _base, _branch = gitops.create_worktree(settings, "own-suite")
    result = testbox.run(settings, worktree, COMMAND, log=print)
    print(result.output.decode("utf-8", errors="replace"))
    print(f"sandbox: {result.status}, exit code {result.exit_code}, {result.duration:.0f} s. {result.reason}")
    inside = read(worktree / RESULTS)[0] if (worktree / RESULTS).is_file() else {}
    problems = [f"{name}: {outcome} outside, {inside.get(name, 'not run')} inside" for name, outcome in expected.items()
                if inside.get(name) != outcome and not (name in marked and outcome == "passed")]
    print(f"{len(expected)} tests, {len(inside)} of them in the sandbox, {len(marked)} marked, "
          f"{len(problems)} different", *problems, sep="\n")
    return 0 if inside and not problems and result.status == "completed" and result.exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
