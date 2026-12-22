CI failed on branch {branch} of {project}. {rules}
Fix the cause in this worktree; do not weaken or skip tests to make CI pass
unless the test itself is wrong (then say why).

Failed checks:
{checks}

Failure log (tail):
{log}

The branch's changes so far (the harness computed this diff; you cannot run commands, and
files you edit are the only thing you change):
{diff}

Read and edit files in the working directory. Do not try to run commands: the harness runs
the tests ({tests}) itself after you finish, and stages and commits your changes. Final
message: the cause and the fix.
