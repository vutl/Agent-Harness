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
- `harness_goal` plans a larger goal as a graph of tasks and asks you to approve it; `harness_goal_status` shows it;
- `harness_run`, `harness_runs`, `harness_status` and `harness_usage` report on them;
- `harness_cancel` stops a run or a goal;
- `harness_notifications` and `harness_send` talk to the always-on service (approvals stay with you, from a
  terminal with `ah approve`).

`harness_do` runs project tests in the sandbox on macOS 15.4 or later.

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
ah ship <run>                      # push, PR, CI with auto-fix rounds, agent review; the PR text names no
                                   # account and no path of this machine (runs/<run>/report.md stays here)
ah review --pr 42 --post           # review any PR and comment on it
ah review                          # review the checkout or worktree you are in against the base branch
```

Inside Claude Code or Codex you can simply ask: *"use the harness to add rate
limiting to the API"*; the installed skill tells the head agent how.

**Changed tests need a reason.** After every round the harness compares the tests with the base: a removed or
changed assertion, a deleted test, a new skip, a relaxed test configuration (Python by syntax tree, JavaScript
and TypeScript as text). It lists each one in the review prompt, and the reviewer has to accept it with a reason.
Without one the change is a blocking issue, whatever the verdict says. Accepted changes and their reasons are in
the pull request. `[tests] integrity = false` in your user config turns this off.

## Orchestrate a task graph

`ah orchestrate` plans a goal as a graph of tasks and, once you approved it, runs it one node at a time on its own
branch `<branch_prefix><goal>`. Your base branch is never written. Governance (the model allowlist
`[models] allowed`, `[supervisor]` and its `budget`) lives in your user config.

```bash
ah orchestrate "add rate limiting to the API"    # plan, validate, review, ask you, run (--dry-run: only plan)
ah orchestrate --detach --task goal.md           # the same in the background; asks through `ah notifications`
ah approve <id>                                  # read the plan, then start it in the background (ah deny <id>: drop it)
ah orchestrate --graph g.json --dry-run          # your own graph: print nodes, added edges, budget and graph_hash
ah orchestrate --graph g.json --approve <hash>   # run it (without the right hash: exit 2, nothing runs)
ah goal status [<goal>] [--json]                 # one goal, or every unfinished one
ah goal report <goal>                            # what its reading tasks found, each fact with its quote
ah goal resume <goal>                            # continue after a halt, a crash or an empty quota
ah goal cancel <goal>                            # record a request and wait up to 30 seconds for the runner
ah ship <goal>                                   # pull request, CI and review for a ready or partial goal
ah merge <goal>                                  # or merge a ready goal into the local base branch
ah clean <goal>                                  # remove its worktree
```

With a goal, the planner splits it into as few tasks as do the job, the harness validates the answer, and another
model reviews it. Without a valid graph that the reviewer approved, the command says why and exits 2. The estimate
gives executor and reviewer calls, and quota tokens from your own measured calls of the last 60 days ("unknown" with
fewer than 3 per role).

At a terminal the command then asks whether to start. Elsewhere the goal waits for `ah approve <id>`. To let goals
start without asking, name the directories they may write in your user config; anything outside still asks:

```toml
[supervisor]
approve_plan = "risk_based"
auto_approve = { write = ["src", "tests"], max_nodes = 3 }   # write = ["."]: the whole repository
```

`ah serve` goes on by itself with goals that were approved on the web page, whose quota is back, or whose process
died, also after a restart of the machine. A goal that you stopped waits for `ah goal resume`. The end of a goal, and a stop that needs you, is in `ah notifications`.

You can also write the graph yourself:

```json
{"goal_summary": "add rate limiting", "contract": "no new dependencies",
 "nodes": [
   {"id": "limiter", "kind": "code", "task": "add a token bucket", "params": {"write_set": ["src/limiter"]}},
   {"id": "wire", "kind": "code", "task": "use it in the API", "deps": ["limiter"],
    "params": {"write_set": ["src/api"]}}]}
```

- **Reading nodes** (`"kind": "read"`) answer a question about the repository and change nothing, so they have no
  write set. Each fact they report needs a quote; the harness checks that the quote is in the file and that every
  number of the fact is in the quote, and drops the rest. Nodes that depend on one get the checked facts. A
  `synthesize` node draws conclusions from the reports of its `deps`. A goal may consist of reading nodes only: then
  nothing is tested or shipped, and `ah goal report` prints the answer.
- **Write sets** list the paths a node may change; work that changes anything else is not merged. `*`, `**` and any
  glob that could reach `.git`, a protected path (`.github/workflows`, `.claude`, `.env`, keys, credential stores), a
  secret-shaped file name or a linked runtime input are rejected: name explicit directories (`src/api`,
  `src/**/*.py`). Within one component `*`, `?` and `[]` match; a whole `**` component spans
  directories. Nodes whose write sets overlap are serialised automatically.
- **Each node** runs on an attempt branch based on the verified branch head. Its merge is tested
  uncommitted on the merged tree and committed only when the tests pass. A failure aborts the merge
  and creates one `fix` node whose base already contains the failed child.
- **Test outcomes** are `passed|failed|blocked|not_configured|skipped`. A command that cannot run
  (exit 126/127) is `blocked`: the node ends `env_blocked`, with no retry, and the goal is never
  `ready`. A goal is `ready` only if its final tests passed; otherwise `partial`.
- **Shipping** takes the branch only where the final tests left it, plus CI fixes that `ah ship` made
  itself. A `partial` goal gets a pull request that says what is missing, and `ah ship` never merges it.
- **Budget** (`[supervisor.budget]`): nodes, executor and review rounds, model calls, wall time and
  `max_tokens`. Token use is counted as uncached input + output + 0.1 x cached input where the CLI
  reports it; calls without usage are listed as `unmeasured`, so the token total is then a lower
  bound. Wall time skips gaps between runners. A limit stops the goal in `needs_human` with status `budget:<limit>`.
- **Approving** means reading what `--dry-run` prints: every node's `task` and `done_when`, the
  contract and the acceptance text. The hash covers the graph only, not the budget, the role-to-model
  mapping, the test command, `protect` or the base sha: those come from your config. A node's `role`
  must be listed in your `[supervisor] allowed_roles.<kind>` (default: `executor` and `coder` for
  `code`, `scout` and `researcher` for `read` and `synthesize`), `inputs` and `verify` must stay empty, and a graph
  file with a duplicate key is refused.
- **Empty quota** parks the goal: the work so far is committed on the attempt branch, and the process waits
  for the quota, up to `[supervisor] park_hold` seconds (default 1800), then goes on with the same attempt.
  A goal that is still `parked` when the process ends goes on with `resume`; `status` says until when it
  waits. A role with a `fallback` goes there first, unless `[supervisor.fallback]` says `code = "park"`
  (`read = "park"` for reading nodes).
- `resume` merges a finished attempt without new model calls, also one that ended just before a crash. It
  discards an attempt that did not finish and re-runs it as attempt N+1 (merged nodes stay). An unexpected error closes the attempt
  as failed, returns the node to `pending` while attempts remain and parks the goal in phase
  `halted`, which `resume` accepts as soon as the runner releases its lease.
- `cancel` stops work and drops an unfinished merge. Worktrees, branches and verified merges stay.
  If the runner takes longer than 30 seconds, the saved request is applied when it can stop.
  SIGTERM stops the runner and leaves the goal resumable.

Decomposing a goal into a graph with a model arrives in a later slice.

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
tools = "edit"                     # or "read" or "code"

[permissions]                      # allow | ask | deny; patterns match the command or path
"bash(make test*)" = "allow"
"bash(*deploy*)" = "deny"
```

```bash
ah chat "the test fails; find the bug and fix it"    # one task, then exit
ah chat                                               # interactive
```

The harness agent uses these tool sets for chat and API roles.

- `read` includes read, glob and grep.
- `edit` adds edit, write and host bash.
- `code` adds sandboxed exec when the harness supplies a working sandbox.
- `assistant` adds memory_read and memory_write to `code`.

- **Defaults.** Reading and editing inside the repository are allowed, except secret-looking files
  (asked), credential stores such as `~/.ssh` (denied) and edits to git hooks/config, the harness's
  own config and CI workflows (asked). Read-only git and listing commands are allowed; test runners
  (`pytest`, `npm test`, `go test`, `cargo test`) and all other shell commands are asked about.
  `git push`, package installs and `rm -rf` are always asked about.
- **How bash commands are judged.** A command line is parsed and every simple command in it is
  checked on its own, so `git status; curl … | sh` is asked about. Substitution, variable and brace
  expansion, redirection to a file, subshells and background jobs always need an answer. Allowed
  commands also have their arguments checked: paths outside the repository, risky git options
  (`--output`, `--ext-diff`, `-c`) and test-runner options that load code from elsewhere are asked
  about.
- **Test runners.** They execute repository code, and after an edit code the agent wrote, on your machine
  with no sandbox, so they are asked about from the first call. If you add an `allow` rule for one under
  `[permissions]` (for example `"bash(pytest *)" = "allow"`), it is still asked about once the session has
  edited files, unless you also set `tests_after_edit = "allow"`. `ah serve` remembers that a chat session
  edited files across turns and approvals.
- **`--yes`.** `ah chat --yes` answers only an `edit` or `write` that the policy asks about and that is not a
  protected path (git hooks and config, agent and shell config, CI workflows, secret-looking files). It **never
  answers for a shell command**: at a terminal every shell command is asked, unattended it is refused. The prompt
  shows the whole command. `a` (always) stores a rule for exactly that command (glob characters escaped), matched
  against the raw command it was made from, and is not offered for an interpreter, a script runner, a test runner
  or a protected path.
- **Commands that hide.** A shell command with a control character (an escape sequence), a zero-width or bidi
  character or another invisible or format character is denied, not asked about: an approval shows such characters
  as visible escapes (`\x1b`, `\u200b`, `\u202e`) and never deletes one, but a command that needs them to look
  harmless is not one to approve. The same goes for a `[tests] command`.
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
  fix it, runs the tests and commits safely. The fixer can use the sandbox with Claude `Exec`
  or API `exec` when its role grants the tool and the sandbox is available. Then it asks once: approve,
  and the fix is pushed on top of the PR (never forced; if someone pushed meanwhile, it stops).
- **Chat sessions.** `ah send` runs the harness's own agent with project memory. Each session works
  in its own worktree on a `harness/chat-…` branch, so your checkout is never touched
  (`[chat] workspace = "checkout"` works in the repository instead). A tool call that needs approval
  pauses the session; your answer resumes it. Long sessions are compacted. `ah ship-session <id>`
  commits a session's changes, runs the tests and asks once before it pushes and opens a PR.
  With a working macOS sandbox, the session can use `exec` for tests and builds in its worktree.
  The first command starts a session log in `runs/<id>/sandbox.jsonl`. Set `exec = "ask"` under
  `[permissions]` for terminal approval or `"deny"` to block it. The default is `"allow"`. (`[permissions]` is for
  chat and API roles. A Claude role gets the tool from `Exec` in its tool set, and only from there.)
  If a command changes agent or shell settings, restore the paths in the notice before continuing.
  A quarantine also stops the session until release. Checkout sessions, `ah chat` and systems
  without a working sandbox have no `exec`. The service still denies runners in host `bash`.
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

- symlinks, protected paths (`.env`, keys, `node_modules`, agent and tool configuration (`.claude`,
  `.codex`, `.mcp.json`, `.envrc`), `.gitmodules`, your extra list) and files over `max_file_mb`;
- branches that commit a symlink, a submodule or a protected path (no push, no merge);
- local merges that would overwrite untracked or **ignored** files in your
  checkout. Git silently deletes an ignored directory when a merged branch adds
  a file at that path; the harness checks for this before merging.

Merging is `manual` by default: the harness opens the PR and stops. Set
`[git] merge = "auto"` in **your user config** to merge after CI passes and the agent review
has no blocking issues. A repository's own config cannot set it (it is ignored with a warning).

### Trust model

- **Your user config sets the maximum.** Permissions, sandboxes, tool sets, binaries, accounts, gateways,
  merge policy and limits come from the package defaults and your `~/.config/agent-harness/config.toml`.
- **A repository's config can only narrow.** `.agent-harness/config.toml` is an allowlist of project facts
  (tests, rules, protected paths, linked files, base branch, round counts); everything else is ignored with a
  warning, and limits and permissions can only get stricter (see "What a repository's config can change").
- **There is not yet one central execution gate.** Today every place that starts a process is listed in an
  inventory (`docs/DESIGN.md`, "Host execution entry points", enforced by a test), each with the gate that covers
  its path: the macOS sandbox for tests in `ah do`, MCP jobs, `ah orchestrate`, `ah goal resume` and `ah serve`,
  the host-test gate (`core/hostexec.py`) for explicit host tests,
  the agent's permission
  policy (`core/shell_policy.py`) for an agent's shell tool, the vendor CLI's own sandbox and flags for Codex and
  Claude workers. Some rows have gate **none**: `git`,
  `gh`, `osascript` and `launchctl` run with a fixed argument vector and nothing else in front of them, and the
  table says so. S3 will put one central execution gate (and a sandbox) in front of all of them.
- **Workers are not the coordinator.** The Claude Code session you talk to may use your plugins, MCP servers
  and personal tools. A worker the harness starts inherits none of them and gets only what the harness passes
  for its task (see "Claude workers" below).

### Tests in the macOS sandbox

The sandbox needs macOS 15.4 or later and denies network access. It runs `[tests] command` in a worktree
for `ah do` by default and for MCP jobs. `ah orchestrate` and `ah goal resume` use it for the goal baseline,
node tests, integration and final verification. `ah serve` uses it for CI fixes and shipping chat changes.
On Linux these tests report `blocked`. Only a foreground `ah do --host-tests` can run approved host tests.
Projects without a test command can run on either platform.

Install test dependencies ahead of time in a bundle outside the checkout. Set `dependency_dir` in your user
config, under `[tests]` or `[projects."<absolute checkout path>".tests]`. The sandbox reads the bundle.
Goals and the service need the same `dependency_dir` as `ah do` for that project.

- **Python.** Create a virtual environment in `~/test-deps/my-python-project` and install pytest and your
  test dependencies there. Set `dependency_dir = "~/test-deps/my-python-project"` and use
  `command = "python -m pytest -q"`. With pytest in the bundle, CI also runs
  `uv run -q --with pytest python -m pytest -q` offline.
- **Node.** Install the project's dependencies with npm in `~/test-deps/my-node-project` so that it has a
  `node_modules` directory. Set `dependency_dir = "~/test-deps/my-node-project"` and use
  `command = "node --test"` for a project using Node's test runner.

If processes survive 30 seconds of cleanup, the worktree stays quarantined. Use `ah quarantine` to list
records, `ah quarantine stop <id>` to stop the listed processes, and `ah quarantine release <id> --note "checked"`
to release a record after checking it. Release warns when a record has no process markers. Scratch removal
is limited to 60 seconds in a run. `ah clean` continues with the rest of its cleanup.

A quarantine halts the goal. Inspect and release the record with `ah quarantine`, then run
`ah goal resume <id>`. The service finishes the event, reports the quarantine and asks for no approval.
Otherwise it asks for approval to push a CI fix or open a PR even when tests pass.

The sandbox has no compiler or POSIX semaphores. It can read the git object store, including previously
committed secrets. Test output that redaction misses can reach the models.

### Host tests need your approval

With `ah do --host-tests`, the harness runs the repository's `[tests] command` on your machine with your
privileges, in a worktree and with secret-looking variables (`*KEY*`, `*TOKEN*`, `DATABASE_URL`, `*_DSN`,
`*_PASS`, `*_PWD`, `CODEX_HOME`, ...) and `SSH_AUTH_SOCK` (the SSH agent would let it sign with your keys)
removed from its environment, but **not in a sandbox**. Git identity (`GIT_AUTHOR_*`, `GIT_COMMITTER_*`) is
kept. So it only runs when you allow it:

- **Per run (a foreground `ah do`).** Before any model call, `ah do` prints `host tests need approval: ah approve <id>`
  and waits when you pass `--host-tests` (`[tests] approval_timeout`, default 1800 s).
  `ah approve <id>` needs an interactive terminal:
  it shows the repository, project id, run, base commit and the exact command, and you type
  `approve <id>`. Scripts, agents, MCP and the web page cannot approve (the page shows the request and says
  `approve from a terminal: ah approve <id>`; `ah deny <id>` works anywhere). The approval is
  bound to that run, base commit and command. On denial or timeout the run ends `blocked` with zero model
  calls. The report says `host tests ran unsandboxed, approved for this run (approval <id>)`.
- **Always, for a project, in a foreground `ah do` at a terminal (user config only).** `[projects."<absolute path
  of the checkout>".tests] unsandboxed = true` applies with `--host-tests`. You can also set
  `timeout = <seconds>` for that project's test
  runs. A repository cannot set the opt-in, and it counts only for the `ah do` you run yourself with a terminal on
  stdin: not for `ah orchestrate`, goal resume, `ah serve`, threads, background processes or MCP jobs, which
  ignore it. The opt-in is **bound to one command**: with `command = "..."` next to it in the same user-layer
  table, only that exact `[tests] command` runs on its strength; without one, the command in use the first time is
  recorded in your user config directory (`host-tests-optin/`, next to `config.toml`; `ah doctor` shows the path) and a
  different command asks for the per-run approval instead (pin the command in your user config for a guarantee;
  delete the record to accept a new one).
- **MCP jobs use sandboxed tests.** Host tests require a foreground `ah do --host-tests`.
- **Everything else stays blocked.** Host tests are unavailable to `ah orchestrate`, `ah goal resume`,
  `ah serve`, chat turns, other threads and background work. Goals and the service use the sandbox even
  with the host opt-in set. Without a working sandbox, tests report `blocked` even with `[tests] baseline = false`.
  In `ah serve` chat sessions, interpreters, script runners and test runners
  (`python*`, `node`, `uv run`, `npm`/`npx`/`yarn`/`pnpm`, `sh -c`, `go run|test`, `cargo run|test`, `make`, `ruby`,
  `perl`, `php`, `deno`, `bun`, `pytest`...) are denied, and any other shell command that asks can only be
  approved from a terminal with `ah approve <id>`: nobody at a terminal vouches for a chat tool call. That denial is
  **defence in depth, not a guarantee**: it is a list of program names, and no list recognises every program that runs
  code (a binary the repository ships, `find -exec`, a git alias). What stops those is that every other command still
  needs your approval at a terminal. So can an
  edit of a protected path (`.claude`, `.codex`, `.mcp.json`, `.envrc`, `.gitmodules`, `.github/workflows`, `.github/actions`,
  `CODEOWNERS`, `.husky`, `.pre-commit-config.yaml`, `.vscode/settings.json`, `.agent-harness`, `.git`,
  secret-looking files; any letter case). An approval shows the tool and the **whole command** (or the path and a
  preview of the text; `ah approve` shows an `edit` or `write` of a protected path in full), never the model's account
  of it (that is only an "agent's note (untrusted)", one clipped line before the command), and covers exactly that
  call, once: the same call id with other arguments asks again, and an approved call that already started is never
  run a second time, even if the service failed and retried (it is reported to the model as interrupted). Runs of more
  than two blank lines in a command are collapsed as `⟦N blank lines⟧` (a command is shown as typed: only `⟨…⟩` and
  `⟦…⟧` are added by `ah`, and a legend line says so). Rows are at most 64 characters of the command, so with their
  prefix they fit an 80-column terminal (which would otherwise wrap, and hide, a space at its own wrap column); a
  longer line continues on rows marked `+`, and **a space run never ends a row or starts a `+` row as plain spaces**:
  it is shown as one `⟦N space(s)⟧` marker, so a wrap cannot turn `rm -rf ~/ project` into what reads as
  `rm -rf ~/project`. The `Asked because:` line and the agent's note are shown the same way (ASCII as typed, every
  non-ASCII character, tab and run of 3+ spaces a marker, a newline a visible `\n`) and wrapped on rows that start with
  `    » ` (`»` is never raw content), so neither can pose as a numbered row of the command. A footer comes right before
  the question: the tool, the line and character counts and a hash prefix (several rows, none wider than 80 columns),
  a `  path:` line for an `edit` or `write`, and last `  first line:` (at most 64 characters, shown with the same
  markers as the command block, hard-wrapped like the note, so a space is never hidden at a row edge; a space at the
  cut is a marker, and `…(+N chars)` says how much was left out).

**What the confirmation proves.** The terminal check (`ah approve` needs a tty and a typed `approve <id>`)
is **same-user trust**, not proof that a human approved. A process running as you can always reach the approval
store, and a tty check cannot tell a person from a program that owns your terminal. The check stops a script, a
chat tool, the web page or an MCP client from approving by accident. It does not stop an agent that has a shell
as you: it can edit the approval store (`serve.db`) or your user config directly. The boundary against that is
the **coordinator's own permission prompts** (the Claude Code or Codex session that holds your shell). Deny rules
in that session help, but are defence in depth: a deny rule is a pattern, not a sandbox. The command shown in the prompt has control characters, ANSI escapes, bidi
overrides, zero-width characters and line/paragraph separators removed, so it cannot redraw the screen or hide
part of itself; `ah approve` also prints it on `/dev/tty`, so redirecting its output cannot hide it. The
summary reminds you that the command **runs code the agents wrote in that worktree**: look at the changes, not
only the command line.

This is a stop-gap. Worktrees, allowlists and a typed confirmation are not a sandbox.
Codex workers are also no longer given write access to the repository's common `.git` directory
(`--add-dir`), which let a worker redirect the harness's own git calls; that includes a linked
worktree's own git directory.

#### Claude workers

Every `claude -p` worker, for every role (OAuth or gateway, lean or not), runs with `--restricted`,
`--strict-mcp-config` and `--tools <the built-ins the role may use>`.
That means no project or local hook (a hook in a worktree's `.claude/settings.json` would run on your machine
as soon as the worker started), no project `.mcp.json` server, none of your plugins, MCP servers or claude.ai
connectors, and writes outside the working directory or into `.git` are refused. Managed (organisation)
plugins still load; they are outside the harness's control.

Set `tool_set = "code"` on your Claude executor role in your user config to grant `Exec`. A custom tool set can
grant it with the exact entry `"Exec"` and either `Edit` or `Write`. A repository can only narrow your tool sets
and role permissions. On macOS, when the pipeline uses sandboxed tests, the harness gives that executor one
MCP command tool, `mcp__ah__exec`, for tests and builds. Commands use the test sandbox with network denied,
read-only git, and writes limited to the worktree and fresh scratch space. The call log records any reason
the tool was unavailable.

Claude's built-in allowlist is `Read`, `Glob`, `Grep`, `Edit`, `MultiEdit`, and `Write`, with `WebSearch` and
`WebFetch` for roles with `web = true`. `Bash` and other unsupported entries are dropped with a warning in
the call log and on stderr. The harness gives reviewers the branch diff, computed with
`git diff --no-ext-diff --no-textconv`. For diffs over 200,000 characters, the prompt carries the stat and a
truncated diff. The full diff goes in the run's log directory, readable by a Claude reviewer through
`--add-dir` and by a Codex reviewer in its read-only sandbox.

Codex workers run with `-c notify=[]`, and with every MCP server a `.codex/config.toml` declares (the main checkout's
and the worktree's) disabled unless the role lists it. Before each agent call in a worktree the harness checks that
`.codex/`, `.claude/`, `.mcp.json` and `.envrc` did not appear or change since the run started; if they did, the run
ends `blocked` and no further agent runs. A repository cannot `[worktree] link` those paths or `.github` and
`.vscode`. The same check runs after the last CI-fix round of `ah ship` and `ah serve`'s CI fix, before anything is
committed or pushed, and names are compared without regard to case (`.Claude`, `.ENVRC`, `.MCP.json`).
With `[codex] ignore_user_config = false` (your own user layer) Codex loads your Codex configuration, so a project
`.codex/` is not tolerated at all: the run ends `blocked` before a Codex worker starts when one exists in the main
checkout or the worktree. The default (`true`) keeps your Codex config out and the `.codex/` MCP servers disabled.

A branch or remote name that comes from config (`[git] base`, `remote`, `ah review --base`) must not start with `-`:
git would read it as an option (`--output=x` writes a file), so it is refused with an error. Numbers in config
(limits and timeouts) must be finite: a repository's `nan` or `inf` is ignored with a warning, and one in your own
config is an error.

**A worker cannot redirect the harness's git.** A linked worktree's `.git` is a file the worker may rewrite, so the
harness never follows it: every git call in a worktree runs against the git directory git registered in your main
repository, and stops with the run `blocked` if `.git` is anything but the plain pointer to it (rewritten, replaced by
a directory or a symlink). A crafted `filter.*`, `diff.*`, `core.sshCommand` or `include` in a git directory of the
worker's own is never read. Your main checkout's git config is still yours and is trusted.

**What is still open.** This is a hotfix, not a sandbox. Not closed:

- **Same-user processes.** A program running as you (an agent with a shell, a pty it drives) can edit the approval
  store (`serve.db`) or your user config. The typed confirmation is same-user trust, not proof that a person approved.
- **Approved host tests** run with your privileges. They run code the agents wrote.
- **Merged code is run by your own tooling.** A `Makefile`, `conftest.py`, package script or hook you merge runs the
  next time you or your tools use the checkout.
- **Name lists** (interpreter and runner denial, the `ah chat --yes` carve-outs) are defence in depth.

**Python launch environment.** The MCP job runner, MCP jobs and `ah serve`'s LaunchAgent start
`python -P -E -m agent_harness...`. `-P` keeps the current directory (the repository) off `sys.path`, so a repository
with its own `agent_harness/` package at its root cannot be imported in place of the harness. `-E` makes Python
ignore `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, `PYTHONUSERBASE` and the other `PYTHON*` variables of the
environment; it keeps the user site, so `pip install --user` installs still work. The plugin launcher
(`scripts/mcp.sh`) exports `PYTHONSAFEPATH=1`, unsets every `PYTHON*` variable, prefers `~/.local/bin/ah` (the `uv
tool install` location) over the first `ah` on `PATH`, and pins its `uvx` fallback to a full commit SHA (`AH_REF` at
the top of the script), run with `--no-config --isolated` and no `UV_*` variables. What this does **not** cover: code in the installed environment itself (site-packages, `.pth` files,
`sitecustomize`, the `ah` script), other variables that make programs load code (`LD_PRELOAD`, `BASH_ENV`...), and
anything that already runs as you and can write your files. It is same-user environment hygiene, not a sandbox.

`AH_LIVE_CLAUDE=1 pytest -m live_claude` checks
this against the real binary. `docs/DESIGN.md` ("Host execution entry points") lists every place the
harness starts a process and what gates it, including what stays open.

### What a repository's config can change

A repository's `.agent-harness/config.toml` is code someone else wrote. It is an **allowlist**: it may set
only the keys below, and may never widen what agents or the harness may do. Every other table and key is
dropped with a warning (`ah do` and `ah doctor` print them): configure it in your user config.

| Repository layer | Rule |
|---|---|
| `[project] name, rules, notes` | accepted (`rules` entries must stay inside the repository) |
| `[tests] command, baseline` | accepted |
| `[tests] timeout`; `[safety] max_file_mb`; `[git] fix_ci_rounds`; `[pipeline] max_rounds, plan_rounds`; `roles.<name>.max_turns` | only lower than your value (a role without `max_turns` is capped at 60) |
| `[git] base` | accepted |
| `[pipeline] research` | can only turn it off |
| `[worktree] link` | safe entries only: not secret files (`.env`, `*.pem`, ...), not `.agent-harness`, `.git`, `.claude`, `.codex`, `.github`, `.envrc`, `.vscode` or `.mcp.json`, not absolute or `..` paths; your own links are kept |
| `[safety] protect, protect_extra` | can only add: built-in (including all of `.agent-harness`, `.claude`, `.codex`, `.mcp.json`, `.envrc`; matched without regard to case) and user entries are kept |
| `[projects."<id>".tests] command, baseline`; `timeout` only lower | accepted (inert: it is not the command your opt-in is bound to); `unsandboxed`, `network` ignored |
| `[git] merge, remote, branch_prefix`; `[prices]`; `[mcp]`; `[memory]`; `[permissions]`, `[binaries]`, `[serve]`, `[accounts]`, `[gateways]`, `[providers]`, `[budgets]`, `[claude]`, `[codex]`; `[chat]` (all keys: provider and model would route session content elsewhere); `[tests] approval_timeout, approval_poll`; `[supervisor]`; `[models]` other than `allowed`; any other table or key | ignored |
| `[claude_tool_sets]` | only removing entries from your sets; new sets and added entries are dropped |
| `roles.<existing>`: `effort` | accepted when it is `minimal`, `low`, `medium`, `high`, `xhigh` or `max` (it goes into a command line); anything else is ignored. An unknown value in your own config is an error |
| `roles.<existing>`: `model` | accepted only when it is on your `[models] allowed` list (and the repository's own narrower `allowed`, if any); otherwise ignored with a warning |
| `roles.<existing>`: `sandbox`, `tools`, `web`, `mcp`, `tool_set`, `permission_mode`, `permissions` | only stricter than your role (`permission_mode`: your value or `plan`; `mcp`: a subset; `permissions`: stricter values or new `deny` rules) |
| `roles.<existing>`: `engine`, `gateway`, `provider`, `fallback`, anything else | ignored |
| `roles.<new>` | only `engine = "codex"` or `"claude"`, forced to `read-only` / `plan` / `read`; `model` (from your `[models] allowed` list, else the role is dropped), `effort` (known values), `max_turns` (at most 60) |

Migration: if a project relied on one of these, move the setting to your user config. A project that needs
MCP servers for a role must configure them in the user layer. A test suite that needs longer than the
default `[tests] timeout` needs it raised in your user config.

## Token cost

Agent sessions re-send their context every turn, so the harness keeps it small:

- `claude -p` roles run without MCP servers and with per-machine prompt sections moved out of
  the cacheable system prompt; gateway (API-key) roles also run `--bare` (no hooks, plugins,
  auto-memory or CLAUDE.md discovery). Turn off with `[claude] lean = false`.
- Plans are short (under ~150 lines) and revised at most once (`[pipeline] plan_rounds`).
- Fix rounds are reviewed on the new diff and the open findings only, not the whole branch.
- Tests run once on the base branch first; failures already there do not block the run, so agents
  don't spend rounds rewriting unrelated tests (`[tests] baseline = false` turns this off).
  pytest, unittest, go, jest and vitest are read. A failure is excused only under its full name, and only when the names
  add up to the runner's own totals: pytest with `--no-summary`, `-qq` or `-x`, or any other runner, excuses nothing.
  Join several tools with `&&`, not `;`: the harness sees one output and one exit code, so after a known failure it cannot
  tell that a later tool failed without naming a test. A script that prints its own `FAILED file::test` lines must print
  all of them.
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

The user config owns `[supervisor]`, including `approve_plan` (`"always"`, or `"risk_based"` with `auto_approve`),
`interactive_reserve = 0.3`, `[supervisor.fallback] read = "route", code = "route"`
(`"park"` waits for the quota of the role's own engine), and future goal caps.
It also owns the `unsandboxed` and `network` options under `[projects."<id>".tests]`, where `<id>`
is the absolute path of the main checkout (`ah doctor` prints it). `unsandboxed = true` is the opt-in
that lets a foreground `ah do --host-tests` run the project's test command without asking. A `command = "..."`
in the same user-layer table binds that opt-in to exactly that command. `interactive_reserve` and
`fallback.read` are stored for a later slice. The sandbox requires `network = "deny"`.

## Development

```bash
uv run --with pytest --with ruff python -m pytest -q
uv run --with ruff ruff check src tests
```

MIT licensed.
