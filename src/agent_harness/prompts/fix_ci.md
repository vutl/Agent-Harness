CI failed on branch {branch} of {project}. {rules}
Fix the cause in this worktree; do not weaken or skip tests to make CI pass
unless the test itself is wrong (then say why).

Failed checks:
{checks}

Failure log (tail):
{log}

The branch's changes so far (the harness computed this diff):
{diff}

Read and edit files in the working directory. If you have the exec command tool, you may
run tests in the sandbox. Without it, you cannot run commands. Do not try.
The harness stages and commits your changes. In ah serve the harness runs the tests
({tests}) itself. In ah ship it pushes the fix and waits for CI to run the checks.
Finish with the cause and the fix.
