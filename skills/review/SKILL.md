---
description: Get an independent multi-model code review of a PR or of the current branch.
argument-hint: "[PR number]"
---

Start a harness review with the `harness_review` tool: pass `pr` = `$ARGUMENTS` if a PR number was
given; otherwise it reviews the current branch against its base. Tell the user the run id. When it
finishes (`harness_run`), report the blocking findings first with file:line. Check each finding
against the code before you repeat it; the reviewer is another model and can be wrong.
