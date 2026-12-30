The harness compared the test files with the base and found changes to tests that
existed before:
{findings}

Answer for every id in `changed_tests`: `accepted` and `reason`. Accept a change only
if the task requires exactly this new expectation, or if the old one was wrong, and
give the reason in one sentence that a person can check against the task. A change
that only makes a failing test pass, drops a case or skips a test is not accepted.
The reason is shown to the person who merges the change.
