---
description: Push a finished harness run, open its PR, follow CI with fix rounds and run the agent PR review.
argument-hint: "<run id>"
disable-model-invocation: true
allowed-tools: Bash(ah ship:*), Bash(~/.local/bin/ah ship:*)
---

Ship harness run `$ARGUMENTS`:

1. Call `harness_run` with this run id. Stop and report if its status is not `ready`, or if it has
   open blocking review findings.
2. Read the diff (`git -C <worktree> diff --no-ext-diff --no-textconv <base>...HEAD`; this command is not
   pre-approved, so the terminal asks the user first). Tell the user in two or three lines what will be pushed.
3. Run `ah ship $ARGUMENTS` with the Bash tool (`~/.local/bin/ah` if `ah` is not on PATH) and report the PR link, the CI result and the review
   verdict. The user's `[git] merge` policy (their own config; a repository cannot set it) decides whether it merges. Never merge by any other
   means.
