---
name: agent-harness
description: Delegate coding work through the `ah` agent harness — web research, planning by one model, plan review by another, execution in an isolated git worktree, tests, code review, then push/PR/CI and merge per policy. Use when a change spans several files or needs a plan, when the user asks to split work between Codex and Claude, to review a PR, to research a library or API on the web before coding, or to ship a branch.
---

# Agent harness (`ah`)

You are the head agent. The harness runs other models through the `codex` and
`claude` CLIs; you decide what to delegate, read every result, and own the merge.

## Commands

```bash
ah doctor                             # setup check (CLIs, logins, gh, project config)
ah research "question" [--out f.md]   # web research brief with sources (primary docs first)
ah do --task task.md [--research]     # plan → plan review → execute in worktree → tests → review → fix
ah do --task task.md --plan plan.md   # skip planning with an approved plan
ah do "small task text" --executor coder
ah runs                               # runs and their status
ah ship <run>                         # push branch, open PR, wait for CI (auto-fix rounds), agent PR review
ah review --pr 12 [--post]            # review a PR; --post comments on it
ah review                             # review the current branch/working tree against base
ah merge <run>                        # guarded local merge (no remote, or the user asked)
ah clean <run> | --all [--force]      # remove finished worktrees (logs kept); skips uncommitted or unmerged/unpushed work unless --force
ah run <role> "prompt"                # one call: scout, coder, reviewer, researcher, ...
ah chat "task"                        # the harness's own agent on an API key or gateway (no CLI needed)
ah status                             # account cooldowns, roles, budgets, recent calls
ah usage --since week --by model      # calls, tokens, cache hit rate, cost
```

With the MCP server (`ah mcp`; the Claude Code plugin adds it), call tools instead of the shell:
`harness_do`, `harness_review` and `harness_research` start background runs and return a run id at
once. `harness_run` checks a run (poll every few minutes, not seconds). `harness_runs`,
`harness_status`, `harness_usage` and `harness_cancel` are also available. Only one run per project
runs at a time. Shipping and merging stay on the CLI, after the user agrees.

Work too large for one reviewable change: `harness_goal` (or `ah orchestrate "<goal>"`) plans it as a graph
of tasks, each coded, tested and reviewed on the goal's own branch. The user approves the graph with
`ah approve <id>`; never approve it yourself. `harness_goal_status` shows how far it is.

On macOS 15.4 or later, `ah do` and `harness_do` run the project's tests in the sandbox. A configured test
command blocks the run if the sandbox is unavailable. The user can run `ah do --host-tests` in their own
terminal and approve with `ah approve <id>` if asked. You cannot approve it. The terminal check is same-user trust, not
proof that a human approved: never try to approve anything yourself, by the store, the config or a shell. The
boundary is your own permission prompts. Never release a quarantined worktree yourself either
(`ah quarantine release`): that is for the user. Tests in `ah orchestrate`
and `ah serve` still end `blocked`. `ah serve` chat denies interpreters, script runners and test runners.

Run artifacts: `.agent-harness/state/runs/<run>/` (task, research, plan, plan
reviews, execute notes, test logs, reviews, report.md). The branch lives in
`.agent-harness/state/wt/<run>`.

## Choosing

| Work | Do |
|---|---|
| One-line fix, a lookup | do it yourself |
| Unknown library/API, version questions | `ah research` first, then plan |
| Multi-file change with tests | `ah do --task` |
| Bounded edit, script, tests for a behaviour | `ah do "…" --executor coder` |
| Second opinion on a diff or PR | `ah review` |

Write task files like a ticket: goal, observable behaviour, constraints, files
you already know matter, how to test.

## Rules

- Read the run's report, plan and diff (`git -C <worktree> diff --no-ext-diff --no-textconv <base>...HEAD`)
  before shipping or merging. Nothing merges itself unless the project's
  `[git] merge = "auto"` in the user's own config says so (a repository's config cannot set it).
- Ask the user before `ah ship` or `ah merge` unless they already told you to
  ship this work.
- Never `git add -A` / `git add .` in a harness worktree; the harness stages
  path by path and refuses symlinks, protected paths and large files. If a run
  reports "unsafe branch", fix it, do not override it.
- `ah merge` refuses a branch that would overwrite untracked or ignored local
  files (e.g. a data directory). Do not work around that refusal.
- Runs spend the user's model quota. Start one only when the work needs it, never speculatively,
  and don't start a second while one is running.
- Report results faithfully: failing tests, skipped steps, open review issues.
