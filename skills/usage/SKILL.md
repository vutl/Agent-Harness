---
description: Show model calls, tokens, cache hit rate and cost recorded by the agent harness.
argument-hint: "[today|week|month|all] [by: role|model|route|project|day]"
---

Call the `harness_usage` tool. `$ARGUMENTS` may name a period (default today) and a grouping (default
role). Show the table, then one or two lines on what stands out: the biggest spender, failed calls,
or a low cache hit rate.
