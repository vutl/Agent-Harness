# Agent-Harness

`ah` runs a software change through several AI coding agents, the way a small
team would: one model researches and plans, a different model reviews the plan,
another writes the code in an isolated git worktree, the tests run, a reviewer
checks the diff, and the branch is pushed, opened as a PR, tested by CI and
merged only when your policy allows.

It drives the official CLIs (`codex exec`, `claude -p`), so it uses your
existing ChatGPT/Codex and Claude subscriptions. Several Codex accounts rotate
automatically on usage limits, and every role falls back to the other vendor
when its engine is out of quota or not installed.

```
research (web) → plan → plan review → execute (worktree) → tests → review → fix
                                                                          ↓
                    merge (manual or auto) ← agent PR review ← CI (+ fix rounds) ← PR ← push
```

## Install

```bash
uv tool install git+https://github.com/vutl/Agent-Harness     # or: pipx install git+…
ah skills install          # teach Claude Code and Codex (the head agent) to use it
```

Requirements: Python 3.11+, git, and at least one of the
[Codex CLI](https://github.com/openai/codex) (`codex login`) or
[Claude Code](https://docs.anthropic.com/en/docs/claude-code) (`claude` logged in).
For PRs and CI: the GitHub CLI (`brew install gh && gh auth login`).

## Use it from Claude Code, Codex or any MCP client

**Claude Code plugin** (VS Code or terminal):

```
/plugin marketplace add vutl/Agent-Harness
/plugin install ah@agent-harness
```

The plugin adds:
- the `agent-harness` MCP server;
- the head-agent skill;
- slash commands:
  - `/ah:do <task>` starts a run;
  - `/ah:run [id]` checks a run;
  - `/ah:review [PR]` reviews a PR or the current branch;
  - `/ah:ship <id>` pushes, opens the PR, watches CI and runs the agent review;
  - `/ah:usage [week]` shows tokens and cost.

The server uses your installed `ah`. Without one, it runs from GitHub with `uvx`.

**Codex:** `ah skills install`, then `codex mcp add agent-harness -- ah mcp`.

**Any MCP client:** run `ah mcp` (stdio). Its tools:
- `harness_do`, `harness_review` and `harness_research` start background runs and return a run id;
- `harness_run`, `harness_runs`, `harness_status` and `harness_usage` report on them;
- `harness_cancel` stops a run;
- `harness_notifications` and `harness_send` talk to the always-on service (approvals stay with you).

Only one run per project at a time (`[mcp] max_jobs`). Shipping and merging stay on the CLI.

## Use in a project

```bash
cd your-repo
ah init --ci       # this machine: detects Codex logins, the claude CLI, local gateways
                   # (9router, CLIProxyAPI, LiteLLM, Ollama) and API keys, and proposes your
                   # user config (an existing one is only appended to, after asking).
                   # This repository: .agent-harness/config.toml, .gitignore entry, AGENTS.md, CI
ah doctor          # check everything is wired

ah research "How do I stream responses with FastAPI and SSE in 2026?"
ah do --task task.md --research    # plan → … → reviewed branch in a worktree
ah runs
ah ship <run>                      # push, PR, CI with auto-fix rounds, agent review
ah review --pr 42 --post           # review any PR and comment on it
```

Inside Claude Code or Codex you can simply ask: *"use the harness to add rate
limiting to the API"*; the installed skill tells the head agent how.

## Orchestrate a task graph

`ah orchestrate` runs a task graph you wrote and approved, one node at a time, on its own branch
`<branch_prefix><goal>`. Your base branch is never written. Governance (the model allowlist
`[models] allowed`, `[supervisor]` and its `budget`) lives in your user config.

```bash
ah orchestrate --graph g.json --dry-run          # validate; print nodes, added edges, budget and graph_hash
ah orchestrate --graph g.json --approve <hash>   # run it (without the right hash: exit 2, nothing runs)
ah goal status <goal> [--json]
ah goal resume <goal>                            # after a crash: reclaims an expired lease and continues
```

```json
{"goal_summary": "add rate limiting", "contract": "no new dependencies",
 "nodes": [
   {"id": "limiter", "kind": "code", "task": "add a token bucket", "params": {"write_set": ["src/limiter"]}},
   {"id": "wire", "kind": "code", "task": "use it in the API", "deps": ["limiter"],
    "params": {"write_set": ["src/api"]}}]}
```

- **Write sets** list the paths a node may change. `*`, `**` and any glob that could reach `.git`,
  a protected path (`.github/workflows`, `.claude`, `.env`, keys, credential stores), a secret-shaped
  file name or a linked runtime input are rejected: name explicit directories (`src/api`,
  `src/**/*.py`). Within one component `*`, `?` and `[]` match; a whole `**` component spans
  directories. Nodes whose write sets overlap are serialised automatically.
- **Each node** runs on an attempt branch based on the verified branch head. Its merge is tested
  uncommitted on the merged tree and committed only when the tests pass. A failure aborts the merge
  and creates one `fix` node whose base already contains the failed child.
- **Test outcomes** are `passed|failed|blocked|not_configured|skipped`. A command that cannot run
  (exit 126/127) is `blocked`: the node ends `env_blocked`, with no retry, and the goal is never
  `ready`. A goal is `ready` only if its final tests passed; otherwise `partial`.
- **Budget** (`[supervisor.budget]`): nodes, executor and review rounds, model calls, wall time and
  `max_tokens`. Token use is counted as uncached input + output + 0.1 x cached input where the CLI
  reports it; calls without usage are listed as `unmeasured`, so the token total is then a lower
  bound. A limit stops the goal in `needs_human` with status `budget:<limit>`.
- **Approving** means reading what `--dry-run` prints: every node's `task` and `done_when`, the
  contract and the acceptance text. The hash covers the graph only, not the budget, the role-to-model
  mapping, the test command, `protect` or the base sha: those come from your config. A node's `role`
  must be listed in your `[supervisor] allowed_roles.<kind>` (default: `executor` and `coder` for
  `code`), `inputs` and `verify` must stay empty, and a graph file with a duplicate key is refused.
- `resume` merges a finished attempt again without new model calls, discards attempts that were still
  running and re-runs them as attempt N+1 (merged nodes stay). An unexpected error closes the attempt
  as failed, returns the node to `pending` while attempts remain and parks the goal in phase
  `halted`, which `resume` accepts (`ah orchestrate` then exits 1 and prints `ah goal resume <id>`). Decomposing a goal into a graph with a model arrives in a
  later slice.

## Chat and API-key roles

Without the Codex or Claude CLIs, the harness runs its own agent loop. The loop has read, glob,
grep, edit, write and bash tools, and a permission policy. It runs on any provider:
- Anthropic, OpenAI or Gemini, with an API key;
- an OpenAI- or Anthropic-compatible gateway, such as a local router, OpenRouter or Ollama.

```toml
# ~/.config/agent-harness/config.toml
[providers.router]                 # anthropic, openai and google are predefined (API keys from env)
kind = "openai"                    # "anthropic" | "openai" | "gemini"
base_url = "http://127.0.0.1:20128/v1"
api_key_env = "ROUTER_API_KEY"
billing = "subscription"

[chat]
provider = "router"
model = "some-model"

[roles.coder_api]                  # any pipeline role can use it too
engine = "api"
provider = "anthropic"
model = "claude-sonnet-5-5"
tools = "edit"                     # or "read"

[permissions]                      # allow | ask | deny; patterns match the command or path
"bash(make test*)" = "allow"
"bash(*deploy*)" = "deny"
```

```bash
ah chat "the test fails; find the bug and fix it"    # one task, then exit
ah chat                                               # interactive
```

- **Defaults.** Reading and editing inside the repository are allowed, except secret-looking files
  (asked), credential stores such as `~/.ssh` (denied) and edits to git hooks/config, the harness's
  own config and CI workflows (asked). Read-only git commands and test runners are allowed; other
  shell commands are asked about. `git push`, package installs and `rm -rf` are always asked about.
- **How bash commands are judged.** A command line is parsed and every simple command in it is
  checked on its own, so `git status; curl … | sh` is asked about. Substitution, variable and brace
  expansion, redirection to a file, subshells and background jobs always need an answer. Allowed
  commands also have their arguments checked: paths outside the repository, risky git options
  (`--output`, `--ext-diff`, `-c`) and test-runner options that load code from elsewhere are asked
  about.
- **Tests after edits.** Test runners execute repository code. Once a session has edited files, a
  test run executes code the agent wrote, so it is asked about. In a repository you trust, set
  `tests_after_edit = "allow"` under `[permissions]`.
- **Roles.** Unattended pipeline roles refuse anything that would be asked about.
- **Secrets.** Shell commands get an environment without secrets.
- **Caching.** Prompts keep a cache-stable prefix: Anthropic cache breakpoints, and
  `prompt_cache_key` on OpenAI.
- **Accounting.** Every call goes to the usage ledger.

## Always-on service

`ah serve` keeps an agent on call for a repository. It sleeps until something happens and makes no
model calls while idle.

```bash
ah serve                        # in the repository; ah serve --install keeps it running (macOS LaunchAgent)
ah notifications                # approvals waiting for you, and outcomes
ah approve 3f9a1c2e             # or: ah deny 3f9a1c2e --note "why"
ah send "why is the nightly job slow?" --session perf    # a chat session; the reply shows up in notifications
ah timer add deps --every 1d --message "check for outdated dependencies and summarise"
ah memory list                  # what the agent keeps between sessions (.agent-harness/memory)
```

- **CI fixes.** It polls GitHub with `gh` (no public endpoint). When checks fail on one of your PRs,
  it checks out the PR head in a worktree, lets the fixer role (`[serve] fixer`, default `executor`)
  fix it, runs the tests and commits safely. Then it asks once: approve, and the fix is pushed on
  top of the PR (never forced; if someone pushed meanwhile, it stops).
- **Chat sessions.** `ah send` runs the harness's own agent with project memory. Each session works
  in its own worktree on a `harness/chat-…` branch, so your checkout is never touched
  (`[chat] workspace = "checkout"` works in the repository instead). A tool call that needs approval
  pauses the session; your answer resumes it. Long sessions are compacted. `ah ship-session <id>`
  commits a session's changes, runs the tests and asks once before it pushes and opens a PR.
- **Quiet by default.** The outbox holds outcomes and questions, not progress. On macOS they also
  appear in the notification centre (`[serve] notify = "none"` turns that off).

Settings: `[serve] poll_seconds` (180), `pr_authors` (`["@me"]`), `fixer`, `tools` (`assistant`),
`max_turns`, `compact_at_tokens`.

### Web chat

```bash
ah serve --web --open           # the service plus a local web page (127.0.0.1:8765)
ah web                          # print the page's URL again (it carries an access token)
```

The page is part of the package (plain HTML and JavaScript, no Node needed). From it you can:

- **set up**: paste an API key (Anthropic, OpenAI or Google). It is checked with the provider, stored
  in `keys.env` in your user config directory (readable by you only) and never shown again; the
  provider's current model is chosen unless you name one;
- **chat**: each chat works in its own worktree; tool calls appear as they run;
- **review and ship**: view a chat's diff, press *Ship as PR*, then approve the PR under
  *Approvals* (with its diff and test result). CI fixes found by the service wait there too;
- **follow**: outcomes and replies under *Activity*, and today's calls, tokens and cost.

It listens on 127.0.0.1 only, every API request needs the token, and requests for another host
name are refused.

## Use as a library

Applications import `agent_harness.core`: providers with usage accounting, the agent loop with
permissioned tools, sessions, memory, and the always-on pieces (inbox, timers, outbox, approvals,
and a `Worker` that runs handlers for due events). No dependencies beyond the standard library.

```python
from agent_harness.core import EventStore, Worker

store = EventStore("data/events.db")
store.schedule("weekly-digest", "digest", {"topic": "graph neural networks"}, every=7 * 86400)
Worker(store, {"digest": lambda events: start_digest(events[-1].payload["topic"])}).run(stop)
```

The stable API, with examples and the compatibility promise, is in
[docs/LIBRARY.md](docs/LIBRARY.md); a runnable example is
[examples/scheduled_task.py](examples/scheduled_task.py).

## Configuration

Three layers, later wins (tables merge key by key, lists replace):

| Layer | File | Holds |
|---|---|---|
| package | `agent_harness/defaults.toml` | roles, safety defaults |
| you | `~/.config/agent-harness/config.toml` | Codex accounts, gateways, model choices |
| project | `.agent-harness/config.toml` (committed) | rules, test command, protected paths, git policy |

Example user config:

```toml
[[accounts]]
name = "personal"
codex_home = "~/.codex-personal"     # CODEX_HOME=~/.codex-personal codex login

[[accounts]]
name = "work"
codex_home = "~/.codex-work"

[roles.executor]
model = "gpt-6.1-sol"

# Optional: an Anthropic-compatible gateway for extra Claude capacity.
[gateways.router]
base_url = "http://127.0.0.1:20128"
token_env = "ROUTER_API_KEY"

[roles.coder_gw]
engine = "claude"
gateway = "router"
model = "claude-sonnet-5-5"
permission_mode = "dontAsk"
tool_set = "edit"
fallback = "coder"
```

Roles: `researcher` (web), `planner` (web), `plan_review`, `executor`, `coder`,
`reviewer`, `scout`, each with a fallback. `ah status` lists them.

## Safety

Agents never stage files themselves. After each round the harness stages the
changed files path by path and refuses:

- symlinks, protected paths (`.env`, keys, `node_modules`, your extra list) and
  files over `max_file_mb`;
- branches that commit a symlink, a submodule or a protected path (no push, no merge);
- local merges that would overwrite untracked or **ignored** files in your
  checkout. Git silently deletes an ignored directory when a merged branch adds
  a file at that path; the harness checks for this before merging.

Merging is `manual` by default: the harness opens the PR and stops. Set
`[git] merge = "auto"` per project to merge after CI passes and the agent review
has no blocking issues.

### Host tests need your approval

`[tests] command` comes from the repository, and the harness runs it on your machine with your
privileges, in a worktree and with secret-looking variables (`*KEY*`, `*TOKEN*`, ...) removed from
its environment, but **not in a sandbox**. So it only runs when you allow it:

- **Per run (`ah do`).** Before any model call, `ah do` prints `host tests need approval: ah approve <id>`
  and waits (`[tests] approval_timeout`, default 1800 s). `ah approve <id>` needs an interactive terminal:
  it shows the repository, project id, run, base commit and the exact command, and you type
  `approve <id>`. Scripts, agents and MCP cannot approve (`ah deny <id>` works anywhere). The approval is
  bound to that run, base commit and command. On denial or timeout the run ends `blocked` with zero model
  calls. The report says `host tests ran unsandboxed, approved for this run (approval <id>)`. The web page
  asks for the id too.
- **Always, for a project (user config only).** `[projects."<absolute path of the checkout>".tests]
  unsandboxed = true`. A repository cannot set it.
- **Everything else stays blocked.** `ah orchestrate`, goal resume, `ah serve` jobs (CI fixes, shipping),
  threads and MCP background jobs never hold an approval: their test outcome is `blocked`, never
  `passed` (coding nodes end `env_blocked` with no model call) until you opt in or run a sandbox.
  A job started through MCP (`harness_do`) waits for your `ah approve`, and holds the single job slot
  meanwhile.

This is a stop-gap. Worktrees, allowlists and a typed confirmation are not a sandbox, and an agent that
runs as you could still edit the approval store. The real fix is running tests in a sandbox (S3).
Codex workers are also no longer given write access to the repository's common `.git` directory
(`--add-dir`), which let a worker redirect the harness's own git calls.

### What a repository's config can change

A repository's `.agent-harness/config.toml` is code someone else wrote. It may tune the project, never widen
what agents or the harness may do. Everything below is dropped with a warning (`ah do` and `ah doctor`
print them): configure it in your user config.

| Repository layer | Rule |
|---|---|
| `[permissions]`, `[binaries]`, `[serve]`, `[accounts]`, `[gateways]`, `[providers]`, `[budgets]` | ignored |
| `[chat] permissions, tools, workspace`; `[claude] lean`; `[codex] ignore_user_config` | ignored |
| `[tests] approval_timeout, approval_poll`; `[projects."<id>".tests] unsandboxed, network`; `[supervisor]` | ignored |
| `[claude_tool_sets]` | only removing entries from your sets; new sets and added entries are dropped |
| `roles.<existing>`: `model`, `effort`, `max_turns` | accepted |
| `roles.<existing>`: `sandbox`, `tools`, `web`, `mcp`, `tool_set`, `permission_mode`, `permissions` | only stricter than your role (`permission_mode`: your value or `plan`; `mcp`: a subset; `permissions`: stricter values or new `deny` rules) |
| `roles.<existing>`: `engine`, `gateway`, `provider`, `fallback`, anything else | ignored |
| `roles.<new>` | only `engine = "codex"` or `"claude"`, forced to `read-only` / `plan` / `read`; `model`, `effort`, `max_turns` |

Migration: if a project relied on one of these, move the setting to your user config. A project that needs
MCP servers for a role must configure them in the user layer.
Not yet covered, recommended for a follow-up: a repository can still replace `[safety] protect`, point
`[worktree] link` at absolute or `..` paths, set `[memory]` options and `[git] merge = "auto"`; review a
repository's config before running `ah do` on it.

## Token cost

Agent sessions re-send their context every turn, so the harness keeps it small:

- `claude -p` roles run without MCP servers and with per-machine prompt sections moved out of
  the cacheable system prompt; gateway (API-key) roles also run `--bare` (no hooks, plugins,
  auto-memory or CLAUDE.md discovery). Turn off with `[claude] lean = false`.
- Plans are short (under ~150 lines) and revised at most once (`[pipeline] plan_rounds`).
- Fix rounds are reviewed on the new diff and the open findings only, not the whole branch.
- Tests run once on the base branch first; failures already there do not block the run, so agents
  don't spend rounds rewriting unrelated tests (`[tests] baseline = false` turns this off).
- Point `[project] rules` at short files; long history documents cost tokens in every session.
- Every call goes to a usage ledger (`usage.db` in the user state directory). Each row has
  tokens, cache reads and writes, cost and outcome, from every engine and project.
  `ah usage --since week --by project,model` shows totals, failures, cache hit rate and cost.
  Rows can also be exported with `--format csv|json` or listed one by one with `--calls`.
- Costs:
  - Subscription and OAuth routes count tokens at zero cost. Set
    `billing = "subscription"` on a gateway or account.
  - API routes use the cost the engine reports, or a `[prices]` table in USD per million tokens.
  - Unpriced calls show as unknown, never as zero.
- Budgets stop a route before it overspends; at 80% the harness warns:

  ```toml
  [prices]
  "claude-sonnet-*" = { input = 3.0, output = 15.0, cache_read = 0.3, cache_write = 3.75 }

  [[budgets]]
  route = "gateway:router"   # also: engine, model, role, project, surface (globs)
  period = "day"             # day | week | month
  tokens = 5_000_000         # and/or usd = 10.0
  fallback = true            # optional; every exhausted budget must opt in
  ```

  An exhausted budget leaves account state alone. Codex can still select an eligible account on
  another route. The configured role fallback requires explicit opt-in from every exhausted budget.
- Other applications can record into the same ledger: `agent_harness.core.usage.Ledger().record(...)`.

Set `[models] allowed` in the user config to restrict model dispatch, including fallback roles.
An empty or absent user list leaves dispatch unrestricted. When the user list is active, a
repository list narrows it by intersection. An empty intersection blocks all models.
`ah doctor` warns about ignored repository governance settings.

The user config owns `[supervisor]`, including `approve_plan = "always"`,
`interactive_reserve = 0.3`, `[supervisor.fallback] read = "route", code = "route"`
(or `"park"` to opt in to parking), and future goal caps.
It also owns the `unsandboxed` and `network` options under `[projects."<id>".tests]`, where `<id>`
is the absolute path of the main checkout (`ah doctor` prints it). `unsandboxed = true` is the opt-in
that lets the project's test command run on this machine without asking (see Safety). The supervisor
and `network` policies are stored for later slices.

## Development

```bash
uv run --with pytest --with ruff python -m pytest -q
uv run --with ruff ruff check src tests
```

MIT licensed.
