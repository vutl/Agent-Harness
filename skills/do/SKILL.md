---
description: Start an agent-harness run (plan, plan review, execute in a worktree, tests, review) for a task.
argument-hint: "<task description>"
disable-model-invocation: true
---

Start a harness run for this task:

$ARGUMENTS

1. If the task is vague, read the relevant code first. Then write it as a short ticket: the goal, the
   observable behaviour, constraints, files that matter, and how to test it. Don't ask the user to do
   this; do it yourself.
2. Call the `harness_do` tool (agent-harness MCP server) with that ticket as `task`. Pass
   `research: true` only if the task depends on an external library or API you are unsure about.
3. Tell the user the run id and that the run continues in the background. Runs spend model quota and
   can take a long time. A run started through MCP never runs the project's test command on the user's
   machine: if the project has one, the run ends `blocked` at once, with no model call and no approval
   request. Tell the user to run `ah do` in their own terminal instead (it asks them to `ah approve <id>`
   there); you cannot approve it for them.
4. Do not wait in a loop. When the user asks, or when you return to it, check it with `harness_run`.
   Read the report and the diff (`git -C <worktree> diff --no-ext-diff --no-textconv <base>...HEAD`) before suggesting
   `/ah:ship`.
