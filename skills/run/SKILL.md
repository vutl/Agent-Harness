---
description: Check a harness run or job (status, report, review findings, progress).
argument-hint: "[run id]"
---

If a run id was given (`$ARGUMENTS`), call `harness_run` with it. Otherwise call `harness_runs` and
check the newest running or most recent run. Summarise the state in a few lines: planning, executing
round N, ready or failed. Give the blocking review findings and the next step (`/ah:ship <run>`
when it is ready and the diff looks right).
