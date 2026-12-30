# Agent-Harness design: from pipeline runner to a complete agent system

Status: proposal (2026-12-01). It describes where the project goes after v0.1 (`ah do`/`ah ship`
driving the Codex and Claude CLIs). Every phase ends with something usable on its own.

## 1. What it should be

A small, complete agent system for software work that people can install in a minute:

- **Use it from anywhere.** The `ah` CLI, a local web chat, Claude Code (VS Code or terminal),
  Codex, or any MCP client.
- **Use any model access.** Supported routes:
  - subscription CLIs (Codex, Claude Code);
  - OpenAI- or Anthropic-compatible gateways (a local router in front of OAuth accounts,
    OpenRouter, Ollama);
  - paid API keys for Anthropic, OpenAI and Google.
- **Do the whole job.** Research, plan, review the plan, code in an isolated worktree, test,
  review, push, PR, CI fix rounds, and merge by policy. Also chat and small edits.
- **Run unattended when asked.** React to CI failures, review comments and schedules, ask for
  approval when needed, and spend nothing while idle.
- **Be a library.** The core (providers, agent loop, events, memory, approvals) is importable.
  Larger applications build on it; the reference user is a personal research assistant that
  adds document RAG on top of the same core.

Non-goals:
- **Re-implementing Claude Code or Codex.** When a subscription CLI is available, the harness
  delegates whole agent sessions to it, as it does today.
- **Shipping OAuth token handling for third-party accounts.** Gateways are supported only as
  generic OpenAI- or Anthropic-compatible endpoints the user runs themselves.

## 2. Architecture

```
 surfaces   ah CLI · ah chat (TUI) · web chat · MCP server · Claude Code plugin · Codex skill · other apps
               │            all talk to one local service (or import the library)
 service    ah serve: HTTP + SSE API, inbox worker, timers, outbox, approvals
               │
 code       roles & pipeline · gitops (worktrees, safe staging, guarded merge) · ship (PR, CI, review)
 product    code tools (repo map, edit, test runner) · prompts · CI templates
               │
 core       providers · agent loop · tools & permissions · sessions & compaction · memory
 library    events (inbox / timers / outbox) · cost & cache accounting · config
```

The layout is one repository and one package, with optional extras so the library stays light:

| Module | Contents | Extra |
|---|---|---|
| `agent_harness.core` | providers, loop, tools, permissions, memory, events, accounting | — |
| `agent_harness.code` | the current pipeline, gitops, ship, code tools | — |
| `agent_harness.server` | `ah serve`, API, worker, MCP server | `[server]` |
| `agent_harness.ui` | built web chat assets | `[ui]` |
| provider SDKs | `anthropic`, `openai`, `google-genai` | `[anthropic]`, `[openai]`, `[google]`, `[all]` |

## 3. Providers: two kinds of engine

**Agent engines** run a whole agent session themselves. They exist today:
- `codex exec`, with account rotation and cooldowns;
- `claude -p`, optionally through a gateway.

They are the cheapest route for subscription users. The harness only gives them a prompt, a
worktree and a schema.

**Model providers** are called by the harness's own agent loop (§4). Each is a thin adapter:

| Provider | Transport | Caching the adapter must do |
|---|---|---|
| Anthropic | Messages API | explicit `cache_control` breakpoints: after tools+system, after the memory index, rolling on the last turn; report cache read/write tokens |
| OpenAI | Responses API | automatic prefix caching: keep the prefix byte-stable, send `prompt_cache_key` per session |
| Google | Gemini API | implicit caching on stable prefixes; explicit cached content for long fixed context |
| OpenAI-compatible | `/v1/chat/completions` (routers, OpenRouter, Ollama) | stable prefix; read `cached_tokens` when returned |
| Anthropic-compatible | `/v1/messages` (routers) | as Anthropic |

The adapters are hand-written over the official SDKs (plus `httpx` for compatible endpoints)
rather than a general proxy library. Tool-call formats, streaming and cache controls differ in
details that matter for cost and correctness, and three adapters are small.

The adapters share one internal format: messages, tool calls and results, usage (input, output,
cache read, cache write and cost).

Roles name a provider and a model in config. Fallback chains work across both kinds of engine.

## 4. The agent loop

- **Turn.** Send the stable prefix (tools, then system prompt, then memory index), then the
  history and the new input. Stream the reply and run the tool calls. Repeat until done, out of
  budget or cancelled.
- **Built-in tools:**
  - read, glob, grep;
  - edit (exact replace), write;
  - bash (permission-checked, scrubbed environment, timeout);
  - memory_read and memory_write.
- **Budgets.** Each session has caps on turns, tokens and money. Hitting one ends the session
  cleanly with a summary, not an error.
- **Compaction.** Near the context limit, older turns are summarised. The loop writes durable
  facts to memory first, because compaction loses detail.

Prefix rules, enforced by tests:
- nothing volatile (time, run id, random order) before the history;
- tools sorted;
- the memory index loaded whole, with notes fetched by a tool.

## 5. Always-on service (`ah serve`)

This follows the pattern in Anthropic's *Building always-on agents*. Agents sleep and wake for
runs on events.

- **Inbox**, a SQLite table:
  - Every source writes events here instead of calling the agent: chat messages, GitHub webhooks
    (PR opened, review comment, CI finished), timers and approval answers.
  - Each event has a dedupe key and a status.
  - One worker per inbox holds a lease.
  - Pending events for the same session are batched into one run.
  - An event that arrives mid-run is queued, folded in, or interrupts the run, by event type.
- **Leases.** Workers renew the claimed batch every 60 seconds while a handler runs.
  Renew, finish and fail reject a stale or expired claim using its owner and attempt generation;
  a batch is checked atomically. Approval decisions and their inbox events commit together.
  Stop old workers during upgrade: older completion code does not enforce these checks.
  Handlers must still make side effects retryable; leases do not guarantee exactly-once execution.
- **Timers**, a table of follow-ups (one-off deadlines) and schedules (cron). Each is due →
  inbox event. Examples: nightly dependency check; "re-run CI on flaky failure in 30 min".
- **Outbox**, for messages to the user: web UI notifications, PR comments, and later chat
  integrations. Default is quiet: report outcomes and approval requests, not progress chatter.
- **Deferred approvals.** A tool call with policy `ask` saves the session and ends the run. An
  approval request goes to the outbox. The answer comes back as an inbox event and resumes the
  session. Other work continues meanwhile.
- **Local GitHub events** come through `gh webhook forward` or polling (`gh run list`,
  `gh pr view`). Polling needs no public endpoint.

## 6. Memory

Per project, under `.agent-harness/memory/` (git-ignored by default; committing it is opt-in):
- `INDEX.md`: one line per note, loaded every run;
- `notes/*.md`: one fact each, read on demand with a tool;
- `progress/<task>.md`: what a long task has done, so a resumed or new session continues.

Memory holds only what cannot be looked up again: decisions, user preferences, gotchas. For
code and history it stores pointers (file, commit, PR), not copies. A periodic "consolidate"
timer merges duplicates and drops stale notes.

## 7. Permissions and credentials

- **Tool policy.** `allow`, `ask` or `deny` per tool, with patterns (for example
  `bash(git push*) = ask`). Defaults: read and edit are allowed; `ask` covers network writes,
  `git push` and package installs. Bash patterns match each simple command of the parsed command
  line (`core/shell_policy.py`), not the raw string; shell features that could change what runs
  force `ask`; allowed commands get argument and path checks. Test runners (`pytest`, `npm test`,
  `go test`, `cargo test`, with or without arguments) are `ask` by default, before and after an edit:
  they run the repository's code, or code the agent just wrote, on the host. A user rule that allows
  one still asks once the session has edited files (`tests_after_edit`); `ah serve` keeps that `edited`
  flag in the session state, so a later turn or a resume cannot forget it. The Claude tool sets
  (`[claude_tool_sets]`) hold no interpreter, test-runner or package-script entries either.
  File tools ask about secrets and protected paths
  (git hooks/config, harness config, CI workflows, case-insensitively) and deny credential stores.
- **Existing safety stays.** Safe staging, protected paths, no symlinks or submodules, and the
  guarded local merge. The default `[safety] protect` list also covers the agent and tool configuration a
  worker must not commit (`.claude`, `.codex`, `.mcp.json`, `.envrc`, at any depth) next to secrets and
  `node_modules`; a repository can add entries but never remove them.
- **Harness Git.** Git subprocesses receive `-c core.hooksPath=/dev/null -c core.fsmonitor=`
  and child-only `GIT_CONFIG_NOSYSTEM=1`. Commit and merge also use `--no-verify`.
  Git 2.35.1 and earlier can interpret `core.fsmonitor=false` as a hook pathname. The empty
  value disables fsmonitor with both the older pathname handling and newer boolean handling.
  The Git fingerprint covers the common config, hooks tree and exact local base ref, including
  packed refs. Symlinked fingerprint inputs are errors. Before-and-after comparisons are part of S1.
- **Credentials.** API keys live only in the service process. Tool subprocesses get a scrubbed
  environment. A later option is a credential-injecting proxy for agents that must call
  authenticated APIs.
- **Host tests.** A foreground `ah do --host-tests` runs repository-supplied code with a scrubbed
  environment and the user's privileges (`core/hostexec.py`). It runs only with (a) the user-layer opt-in
  `[projects."<project id>".tests] unsandboxed = true`, where the project id is the resolved absolute
  path of the main checkout (not `[project] name`, which a repository sets), **honoured only inside a
  foreground `ah do` run** (`hostexec.foreground_run`, entered by `pipeline.pipeline` on the thread
  that runs it, with a tty on stdin and an openable `/dev/tty`; never in a job the MCP server started and
  never in a background process), or (b) a per-run
  approval. Only a foreground `ah do` asks: before any model call it records a `host_tests` approval bound to the
  run, the base commit and the exact command, prints `ah approve <id>` and polls (`[tests]
  approval_timeout`, `approval_poll`, user/package layers only; the wait is capped at 24 hours). The
  grant is a `ContextVar` set by `pipeline.pipeline` and tied to the asking thread. Neither the grant nor
  the opt-in applies to other threads, `ah serve`, `ah orchestrate`, `ah goal resume` or MCP jobs.
  Their configured tests use H12 and report `blocked` when the sandbox is unavailable.
  `request_run_approval` refuses on the MCP surface. A pending approval is expired when its run ends for any
  reason (a `finally` in `pipeline.pipeline`) and when `ah do` gets SIGTERM while waiting: the handler sets
  SIGTERM to `SIG_IGN` first and the wait becomes a refusal, so a second SIGTERM cannot cut the cleanup
  short; the previous handler comes back (`hostexec.restore_sigterm`) only after the blocked status and the
  report are written. `EventStore.decide` refuses to approve a
  terminal-only approval (`events.human_only`: `host_tests`, a `tool` approval for `bash` or `exec` in an `ah serve`
  chat, and one for an `edit`/`write` of a protected path) unless `human=True`; `ah approve` passes it only with a tty, an openable `/dev/tty`, a surface other
  than MCP and a typed `approve <id>`; the web page never does (it answers 403 `approve from a terminal: ah
  approve <id>` and shows the request; declining stays possible). No other code calls `decide`. A grant also
  has to match the run's pinned base commit (the approval's `base` and `run.json`'s `base`); when `run.json`
  cannot be read, or holds no base, the grant is refused (`_grant_valid` fails closed). The test timeout
  is `[projects."<id>".tests] timeout` from the user layer when set, else `[tests] timeout`. In `ah serve`
  chat sessions nobody is at a terminal, so the chat policy *denies* interpreters, script runners and test
  runners (`shell_policy.code_runner`: `python*`, `node`, `uv`, `npm`/`npx`/`yarn`/`pnpm`, `sh`/`bash`/`zsh`,
  `go run|test`, `cargo run|test`, `make`, `ruby`, `perl`, `php`, `deno`, `bun`, `pytest`, ...) whatever the
  user's `[permissions]` say for host `bash`. In a session worktree with a working sandbox, `exec` runs
  tests and builds through H12. The default is `allow`. An `ask` needs terminal approval with the same
  command limits as `bash`. The service saves the start of each command before running it. A retry sees
  the placeholder and skips the call. Before returning output the service checks for quarantine and
  compares the agent and shell settings with their state just before the command. The session stays
  blocked until release or until a person restores the changed paths. **The tty and typed-id confirmation
  is same-user trust,
  not proof that a human approved.** It keeps a script, a chat tool or an MCP client from approving by
  accident; it does not stop an agent that has a shell as the same user from editing `serve.db` or the user
  config. The boundary against that agent is the coordinator's own permission prompts (the session that holds
  the shell); deny rules there help but are defence in depth, since a deny rule is a pattern, not a sandbox.
  The command shown in the prompt (CLI, web, notifications, `ah chat`)
  goes through `hostexec.printable`, which **never deletes a character**: every control character (C0, DEL, C1: the
  ESC of an ANSI/OSC/DCS/APC/PM/SOS sequence, the 8-bit CSI), bidi control, zero-width or other format character
  (U+200B-U+200D, U+2060, U+FEFF, tag characters, ...) and the Unicode line and paragraph separators (U+2028,
  U+2029) is written as a visible escape (`\x1b`, `\u200b`, `\u202e`) and newlines as `\n`, so what is displayed maps
  one-to-one to what runs and nothing can redraw the screen, hide part of a command or pose as another one. A bash
  tool call, or a `[tests] command`, that contains such characters is not shown at all: the call is denied (the test
  run is `blocked` with that reason). `ah approve` prints the summary to `/dev/tty` as well as to stdout, so
  redirecting stdout cannot hide the command, and the summary says that the command runs code the agents wrote
  in that worktree: the command line alone does not say what will execute. The model's note (one logical line,
  clipped to 200 characters, labelled untrusted) comes before the command, runs of more than two blank lines in a
  command become `⟦N blank lines⟧`, an `edit` or `write` of a protected path is shown in full, and a footer of the
  stored call comes right before the question (`hostexec._footer`, several lines, each at most `TERMINAL_COLUMNS`
  columns: one terminal soft-wrap of a long single line would hide a space at its wrap column). It is
  `Check before you answer: tool T · N lines · M characters` and `  hash H` (a fact moves to an indented row when it
  would pass 80 columns), a `  path:` line for an `edit`/`write` (and `  tool:` for a tool name too long for the
  first row), and last `  first line:` (at most `FIRST_LINE_SHOWN` characters), built with
  `labelled_lines(..., tokens=...)`: for `bash` and host tests the tokens are `command_tokens` of the head, the same
  as the command block (`⟨U+XXXX⟩`, `⟨TAB⟩`, `⟦N spaces⟧`), for other tools `_text_tokens`; it wraps on `    » `
  rows with the space-at-row-edge rule, and the `…(+N chars)` tail is one token (so it may sit on its own row).
  **Row width and spaces at a row boundary.** A command row shows at most `hostexec.LINE_SHOWN` (64) command
  characters; with the widest prefix any caller uses (indent + line number up to 4 digits) a row is at most 76
  columns, so an 80-column terminal never soft-wraps it (a space at the terminal's own wrap column would be hidden).
  A longer line continues on `+` rows. `_wrap` never ends a row, and never starts a continuation row, with a plain
  space: a run of one or two spaces with no visible character after it (or before it, on a `+` row) in its row is one
  `⟦N space(s)⟧` marker, counted like any token and never split, because a trailing space is invisible and a `+` row
  reads as directly joined to the row above (`rm -rf ~/` then `+ project` is not `rm -rf ~/project`). Single spaces
  inside a row stay plain; runs of 3+ and spaces at the end of a line are markers as before.
  **The reason and the note.** `Asked because:` (the policy reason, which can embed raw argument text such as
  `outside the working directory: <value>`) and the agent's note go through `command_tokens` too (ASCII verbatim,
  every non-ASCII character and tab a marker, 3+ spaces a marker, a newline a visible `\n`, never a real line
  break) and are hard-wrapped with `_wrap` (`labelled_lines`): the label stays on the first row (so the first row's
  content is at most 80 minus the label's width) and every continuation row starts with the fixed prefix `    » `.
  `»` is non-ASCII, so it can never appear raw in the content: a padded argument cannot add a row that looks like
  `  2| curl e|sh` next to the real command block.
- **The opt-in is bound to one command.** With `[projects."<id>".tests] command` in the **user** layer the effective
  `[tests] command` must equal it (`config` keeps it apart as `user_command`: the merged `command` may come from
  the repository). Without one, `hostexec.opt_in_command_refusal` records the command's sha256 in
  `<user config dir>/host-tests-optin/<project hash>.json` (next to the user config, not in the state directory the
  worktrees sit beside) the first time the opt-in is used and refuses a different command from then on (the
  run asks for its per-run approval instead). The first record trusts whatever command is configured at that moment:
  pin the command in your user config for a guarantee. Delete the record to accept a new command. `ah doctor` says
  which command the opt-in is bound to and where the record is.
- **Serve approvals show the call, not the model's words.** An `ah serve` chat approval stores the tool, its full
  arguments, `call_hash` (sha256 of the tool name and the canonical JSON arguments) and a summary built from the
  call (`hostexec.tool_approval_detail`). `ah approve`, `ah notifications`, `ah chat` and the web page print the tool and
  the whole command (every line, with the line count; `edit`/`write`: the path and a preview), never cut. The title
  marks a cut subject `…(+N chars)`. The model's own text is `detail.agent_note`, shown only as "agent's note
  (untrusted)", once, as one logical line (wrapped on `    » ` rows). The approval is bound to the call: `Context.approved` holds `(call id, call_hash)`
  pairs and the call that uses one consumes it, so the same id with other arguments asks again. **Approve-once survives
  errors and crashes**: the service saves the session, with the pair removed and a placeholder tool result ("interrupted,
  not re-run"), *before* the approved command runs (`Context.on_start`); `_resume_chat` records the approval id in the
  session and applies an answer once, so a provider error after the command ran, and the retry of the event that follows,
  report the call as interrupted and never run it again. An approved row with no `call_hash` is reported to the model as
  expired (ask again), not as declined. An `edit`/`write` that asks because of
  a protected path (`shell_policy.PROTECTED_WRITE`, including `.mcp.json`, all of `.agent-harness`, `.github/actions`,
  `CODEOWNERS`, `.husky`, `.pre-commit-config.yaml`, `.vscode/settings.json`, a `.git` component, a secret-looking
  name; compared without regard to case; the same five are in the default `[safety] protect`) is terminal-only like `bash`
  (`detail.human_only`, `tools.needs_terminal`).
- **Trust model.** The user config (plus the package defaults) sets the maximum: permissions, sandboxes, tool
  sets, binaries, accounts, gateways, the merge policy and every limit. The repository config can only narrow
  it. **There is not yet one central execution gate.** Today there is an inventory of entry points with a gate
  per path (table in 7a): a test command goes through `core/hostexec.py`, an agent's tool call through the
  permission policy (`core/shell_policy.py`, `core/tools.py`), a vendor-CLI worker through the vendor's own
  sandbox or the role's tool set and CLI flags (Codex: its OS sandbox; Claude: no `Bash`, `--restricted`,
  `--strict-mcp-config`, no OS sandbox), and a few fixed-argument-vector launches (`git`, `gh`, `osascript`,
  `launchctl`) have no gate beyond the fixed vector, which the table marks **none**. S3 will put one central
  execution gate and an OS sandbox in front of all of them; until then the table is the honest list of what is
  and is not covered.
- **Repository config narrows only.** `config._sanitize_repo` is an allowlist (README, "What a repository's
  config can change"). The repository may set `[project]` (name, rules, notes), `[tests]` (command, baseline,
  timeout), `[worktree] link`, `[safety]` (protect, protect_extra, max_file_mb), `[git]` (base,
  fix_ci_rounds), `[pipeline]` (max_rounds, plan_rounds, research), `roles`, `claude_tool_sets` and inert
  `[projects."<id>".tests]` options; every other table or key (`[chat]` (it would route session content to
  another provider), `[git] merge`, `remote`, `branch_prefix`, `[prices]`, `[mcp]`, `[memory]`,
  `[permissions]`, `[binaries]`, `[serve]`, credentials, endpoints, budgets, ...) is ignored with a warning.
  Limits (`tests.timeout`, `safety.max_file_mb`, `git.fix_ci_rounds`, `pipeline.max_rounds`,
  `pipeline.plan_rounds`, and a role's `max_turns`) can only be lowered, and every number in every layer must be
  finite (`nan` slips past a "can only lower" comparison and `inf` is a limit that never limits: a repository's
  is ignored with a warning, one in the package or user layer is a config error); a role's `effort` must be one of
  `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (it is interpolated into a command line; every layer is
  checked, and an unknown value in the user layer is an error); a role's `model` is accepted from a
  repository only when it is on the user's `[models] allowed` list (otherwise ignored with a warning, and a
  repository-only role without an allowed model is dropped);
  `protect` and `protect_extra` can only grow (built-in and user entries are kept); `link` entries
  may not match `secret_name` (`.env`, keys, ...), name `.agent-harness` or `.git`, or leave the repository
  (absolute or `..`); rule files must stay inside the repository; tool sets and role permission keys can only
  become stricter; a repository-only role is read-only.
- **Git access of workers.** Codex workers are never given `--add-dir` for the common git dir
  (`engines._safe_add_dirs`): with write access to `<common>/worktrees/<name>/commondir` a worker could
  point the harness's own git calls at a crafted git dir whose `filter.*` config runs on `git add`. That
  includes the worktree's own git dir `<common>/worktrees/<name>`: there is no exception for it. Paths
  compare case-insensitively on macOS, and nothing is checked (no git process starts) when there are no
  extra directories. The worktree's `.git` pointer file inside its cwd remains writable (B2 below); the
  hardened git flags and `validate_resume_worktree` are the mitigation (S3).
- **Claude workers.** Every `claude -p` command line (`engines.claude_command`), for every role, OAuth or
  gateway, lean or not, carries `--restricted`, `--strict-mcp-config` and `--tools <base names>`; lean gateway
  roles also keep `--bare`. `--restricted` supersedes the earlier `--setting-sources user`. Probes run on one
  machine with claude 2.1.353 (`claude -p`, haiku, a scratch directory with a project `.claude/settings.json`
  hook, a project `.mcp.json` server whose command touches a sentinel, `enableAllProjectMcpServers`):

  | flags | project/local hook | project MCP | user plugin MCP, claude.ai connectors | user plugins | writes outside cwd / `.git` |
  | --- | --- | --- | --- | --- | --- |
  | none | ran (directory never trusted) | started | connected | loaded | not checked |
  | `--setting-sources user` | no | no | connected | loaded | not checked |
  | `--strict-mcp-config` | not checked | not checked | none | loaded | not checked |
  | `--restricted --strict-mcp-config --tools ...` | no | no | none | none (managed plugins only) | refused |

  `--tools` carries the built-in tool names derived from the role's allowed tool set (`WebSearch` stays; a role
  with no tool set gets `Read,Glob,Grep`, plus `Edit,Write` when its permission mode is `acceptEdits` or
  `bypassPermissions`, plus the web tools when it has web access), so `--restricted` does not silently drop
  tools a role may use. `--allowedTools` carries the patterns. The harness always drops `Bash` entries:
  `--restricted` confines only the file tools, and under it `Bash(git log:*)` let a worker write a file outside the
  worktree with `git log --output=<path>` (confirmed).
  When the pipeline uses sandboxed tests, a Claude executor with `Exec` and either `Edit` or `Write` may
  get one MCP tool, `mcp__ah__exec`, through a Unix socket in a directory that no worker can
  write. The harness runs each command through
  `testbox.run`, the same macOS Seatbelt sandbox used for tests (H12). It denies network access, gives git
  read-only access, and limits writes to the worktree and per-command scratch space. The harness stages and
  reviews any worktree changes from commands alongside the worker's edits. It cancels any active command
  and waits for cleanup when the Claude call ends.

  Reviewers get the branch diff in their prompt, computed by the harness (`gitops.diff_text`). For diffs
  over 200,000 characters, the prompt carries the stat and a truncated diff. The full diff goes in the run's
  log directory. A plan-mode Claude role reads it through `--add-dir` and a Codex role reads it in its
  read-only sandbox. Before each agent call in a worktree `pipeline.execute` (and the CI fix rounds in `ship`)
  check that `.claude/`, `.codex/`, `.mcp.json` and `.envrc` did not appear or change since the run started,
  and stop the run `blocked` otherwise. Codex workers get `-c notify=[]` and have the MCP servers of the main
  checkout's and the worktree's `.codex/config.toml` disabled, with bare keys (`-c mcp_servers.NAME={...enabled =
  false}`: probed on codex-cli 0.179.0, a quoted key `mcp_servers."NAME"` does not stop the server), so a project
  server whose name is not `[A-Za-z0-9_-]+` makes the worker `blocked`. Probed on the same version: with
  `--ignore-user-config` (the default) Codex prints "Untrusted project-local configuration is disabled" and loads no
  project MCP server, hook or notify, even in a worktree of a trusted repository; without it a project MCP server
  started. The overrides are the second layer. A repository cannot link `.claude`, `.codex`,
  `.github`, `.envrc`, `.vscode` or `.mcp.json` into worktrees.
  No role passes `--mcp-config`; a trusted user-layer option would be the only way to add servers back.
  `tests/test_claude_isolation_live.py` repeats the probes (hook, `.mcp.json`, write outside cwd, write
  `.git`) against the real binary with the exact command `claude_command` builds, and adds: the `system/init`
  event (`--output-format stream-json --verbose`) must list no MCP server, no user plugin (managed ones are
  allowed) and no `Bash` tool; `--strict-mcp-config` alone (project settings enabling the `.mcp.json` server
  through `--settings`) must keep that server off, which isolates that flag; `git log --output=<outside>` must
  not write a file; and, when a `[gateways.*]` is configured, a `--bare --restricted` gateway role passes the
  same probes. Each negative probe has a control that skips when the unisolated command does not show the
  effect (marker `live_claude`; skipped unless `AH_LIVE_CLAUDE=1` and a claude binary exist, so CI skips it).
  **Managed plugins still load** in a worker (the organisation's plugins from managed settings): they are
  outside the harness's control, and a managed plugin that starts an MCP server or a hook is trusted like the
  operating system. Not probed: whether the user's own `~/.claude/settings.json` (hooks, allow rules) still
  applies under `--restricted`; do not rely on either answer.
- **Coordinator and worker.** The coordinator is the session the person talks to (Claude Code, Codex, `ah
  chat`). It may use plugins, MCP servers and personal tools, and its own permission prompts are the boundary
  for what it runs. A worker (every `claude -p` or `codex exec` the harness starts) inherits none of them: it
  gets only what the harness passes for its task, namely the prompt, the worktree, the role's sandbox or tool
  set, and a scrubbed environment.
- **Shell execution.** The bash tool launches an ordinary shell subprocess with its cwd set
  to the context root (the worktree for coding sessions), after tool-policy checks. It scrubs
  environment variables matching secret names, applies the configured timeout (120 seconds
  by default, capped at 600), and kills the process group on timeout. Cwd and policy do not
  provide OS isolation. The separate Codex CLI engine retains its configured Codex sandbox.

## 7a. Host execution entry points

Every place the harness starts a process, what it runs, and what stops it. `tests/test_host_exec_inventory.py`
scans `src/` for process spawning (`subprocess.run`/`Popen`/`check_output`..., `os.system`/`os.exec*`/`os.spawn*`,
`pty`, `webbrowser`) and fails when a module that is not named in its allowlist starts one, so a new entry point
cannot appear without a row here. The scan is a tripwire for the ordinary spellings, not a proof.

Gate words: **hostexec** (`core/hostexec.py`: per-run approval, or the user-layer opt-in in a foreground
`ah do` only), **OS sandbox** (a sandbox the operating system enforces), **allowlist** (a
list of what may run: command policy, tool set or fixed argument vector), **none** (nothing stands between the
caller and the process except the fixed argument vector or the hardening named in the row). Existing callers use
the vendor CLI's OS sandbox where the table says so. H12 is the test sandbox.

| ID | Module | Runs | Gate | Still open |
| --- | --- | --- | --- | --- |
| H1 | `gitops.py` | `git` for every repository operation of the harness: worktrees, staging, commits, local merge, ref updates, history scans, `push` | none (hardened invocation: `-c core.hooksPath=/dev/null -c core.fsmonitor= -c diff.ignoreSubmodules=all -c submodule.recurse=false -c status.submoduleSummary=false -c push.recurseSubmodules=no -c fetch.recurseSubmodules=no`, `GIT_CONFIG_NOSYSTEM`, **`GIT_LITERAL_PATHSPECS=1` on every call (a path argument is a file name, never a pattern: a file a worker names `*`, `s*` or `[s]ub` would otherwise be a pathspec that matches a populated gitlink, and `git add -- '*'` would refresh it and run the planted filter)**, **a call whose cwd is a harness worktree runs with `GIT_DIR`, `GIT_COMMON_DIR` and `GIT_WORK_TREE` pinned to the git directory git registered under `<common>/worktrees/<name>` (read from the main repository, never from the worktree: `gitops.pin_for`), `GIT_CEILING_DIRECTORIES` set, and after a check that the worktree's `.git` is still the regular file `gitdir: <that directory>` (not a link, not a directory) and that `commondir`, `gitdir` and the absence of `config`/`config.worktree` in that directory still hold: otherwise `GitTamperError` before any process starts, which `ah do`, `ah ship`, `ah serve` and the supervisor turn into `blocked` (B2); a path below `state/wt` that git did not register is refused the same way, and so is any path below `<checkout>/.agent-harness/state/wt/<name>` when no trusted repository covers it (`config.load` ignores an `OSError` from `trust_repository`, which also returns when `rev-parse` fails: no pin must never mean an unpinned call), and `create_worktree` without a trusted root creates nothing; **harness git never looks inside a submodule or nested repository (see "Submodules" below): comparisons with the work tree pass `--ignore-submodules=all`, the `=none` form is used only for tree-against-tree and index-against-tree comparisons, and `git add`/`git rm` never get a gitlink or a nested repository (`stage_safely` refuses it as "nested repository or submodule"); a gitlink (index or HEAD) whose directory has a `.git` (file, directory or symlink: "populated", which `git worktree add` never produces) ends the run `blocked` (`nested_repository`): `stage_safely` (so every `stage_and_commit`, the serve and ship paths included), a resumed run, serve's CI-fix path and `integrate` first remove that `.git` without following a link (`gitops.block_populated_gitlinks`), because a `submodule.<name>.ignore` in the worktree's `.gitmodules` beats `diff.ignoreSubmodules` from config or the environment and would make any git without `--ignore-submodules` on its command line look inside; `.gitmodules` is a protected path (never staged)**; inherited `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE`... are dropped from every call**, main-checkout calls also get `GIT_CEILING_DIRECTORIES` and `--end-of-options` before a branch name from config, `GIT_NO_REPLACE_OBJECTS`, `--no-verify`, explicit safe-staging and merge checks; a ref or remote name that comes from config (`[git] base`, `remote`, `--base`) must not start with `-` (`gitops.check_ref`) and goes after `--end-of-options` where git accepts it, so `base = "--output=x"` is an error, not a file written; diff text for prompts is decoded `errors="replace"`, so a non-UTF-8 file cannot crash a run) | B2 is closed for the harness's own git calls in worktrees (see the gate). What stays: the main checkout's configuration (`.git/config`, hooks, the user's global git config) is trusted user configuration and is read as always; `ah` started with its cwd inside a harness worktree resolves the repository through the checkout that owns the directory (`gitops.harness_checkout`), never through the worktree's `.git`; a git directory pinned this way still applies the user's filters and drivers to the worker's files (a `.gitattributes` naming a filter the user configured, e.g. LFS) |
| H2 | `engines.py` (`run_cli`) | `codex exec` and `claude -p` workers: planner, executor, reviewers, research, fixer | OS sandbox for Codex (role `sandbox`: read-only, or workspace-write for executors; `--ignore-user-config`; project MCP servers disabled; no `--add-dir` into the git dir); allowlist for Claude (`--permission-mode`, `--allowedTools` from `[claude_tool_sets]` with no `Bash` at all, `--tools` likewise, `--restricted`, `--strict-mcp-config`; writes outside the cwd and into `.git` refused); an editing Claude executor or CI fixer with `Exec` can call the command tool in H12; `-c notify=[]` for Codex; a Codex worker is not started (`WorkerBlocked`, run status `blocked`) when `[codex] ignore_user_config = false` and a `.codex/` exists in the main checkout or the worktree; project MCP servers are disabled with bare-key `-c mcp_servers.<name>={...enabled = false}` overrides (a quoted key is not honoured by Codex 0.179.0; a project server whose name is not `[A-Za-z0-9_-]+` makes the worker `blocked`); with `--ignore-user-config` Codex 0.179.0 itself loads no project-local config, hooks, MCP servers or notify (probed); the CI fixer gets the log and diff and may run tests with the sandbox tool. PR review uses the supplied diff | Claude itself runs outside Seatbelt. Managed (organisation) plugins still load in a worker. A user config can widen a role (`danger-full-access`, `bypassPermissions`); the repository layer cannot |
| H3 | `engines.py` (`_rev_parse_path`) | `git rev-parse --git-common-dir` for the `--add-dir` guard; skipped when there is nothing to check | none (read-only plumbing; no longer a spawn site of its own: it calls `gitops.git_process` (H1), so in a worktree it is pinned to the registered git directory and refuses a tampered `.git` with `GitTamperError`) | nothing known beyond H1 |
| H4 | `core/tools.py` (`tool_bash`, `tool_grep`, `tool_exec`) | a shell command the model chose (`ah serve` chat sessions, `ah chat`, `engine = "api"` roles); `rg` with a fixed argument vector, or `exec` through H12 | allowlist for host commands (`core/shell_policy.py`: only read-only git and listing commands run unasked; test runners, installs, `git push`, `rm -rf` and anything unparsed ask; in `ah serve` chat sessions interpreters, script runners and test runners are denied (a name list: defence in depth, not a guarantee) and every other `ask` is approvable only from a terminal; `ah chat --yes` answers only an `edit` or `write` the policy asks about that is not a protected path, never a shell command (asked at a terminal, refused unattended), and its "a = always" stores an exact-match rule with glob characters escaped, never for a protected path, an interpreter, script runner or test runner, and matched against the raw command it was made from (never the quote-stripped argument join); a bash command or an exec command that needs approval over 4000 characters or 60 lines, or with control, invisible, format or blank-looking characters, is denied, never asked about; an approval shows every line of the command numbered, with printable ASCII (0x20 to 0x7e) **verbatim** (a backslash, a quote or a `[` is never escaped or doubled, so shell quoting reads as it runs) and the display's own markers made only of characters outside ASCII, which can never appear as themselves because every non-ASCII character of the command is itself a marker: a tab as `⟨TAB⟩`, any other character as `⟨U+034F⟩` (uppercase hex, 4 to 6 digits: combining marks, look-alike letters, right-to-left letters, and even `⟨` or `⟦` are not denied, only marked), runs of 3+ spaces and trailing spaces as `⟦N spaces⟧`, more than two empty lines as `⟦N blank lines⟧`, a line over 100 command characters wrapped onto rows with `+` in the prefix (never cut and never inside a marker, so the terminal never wraps a row itself and a row ending in `\` is not a continuation); a legend line above the command (`⟨…⟩ and ⟦…⟧ are added by ah; everything else is the command exactly`) says so, in `ah approve`, `ah chat` and the host-tests summary; the footer's first line of a bash, exec or host-tests command is marked the same way, and its counts describe the stored call; environment = `gitops.git_environment(root)` (in a session's harness worktree the pinned `GIT_DIR`/`GIT_COMMON_DIR`/`GIT_WORK_TREE` after the `.git` check, `GIT_LITERAL_PATHSPECS=1`; a tampered worktree, a populated gitlink or a missing pin makes `tool_bash` return an error and run nothing, never run unpinned) scrubbed of secrets, plus `GIT_CONFIG_COUNT`/`GIT_CONFIG_KEY_n`/`GIT_CONFIG_VALUE_n` that force `diff.ignoreSubmodules=all`, `submodule.recurse=false`, `status.submoduleSummary=false`, `core.fsmonitor=`, `core.hooksPath=/dev/null`, `push.recurseSubmodules=no`, `fetch.recurseSubmodules=no` and `safe.bareRepository=explicit` (git never discovers a bare repository a worker wrote into a subdirectory) for every `git` the command starts (git then never looks inside a submodule, unless `.gitmodules` says `ignore = none` for it, which is why a populated gitlink blocks the worktree; the list is shared with H1 and H7, `gitsafe.GIT_SAFE_CONFIG`), and the policy asks about any git argument that mentions a submodule or is `-c`, `-C`, `--config-env`, `--git-dir`, `--work-tree`, `--exec-path`, `--ignore-submodules…` or `--recurse…`, **or an abbreviation of such a long option** (git accepts any unambiguous prefix on a parse-options command, so `--ignore-=none` is `--ignore-submodules=none` and would look inside a submodule: a long option whose name, two characters or more after `--`, is a prefix of one of them asks: `--op` is `--open-files-in-pager` in `git grep`, `--ou` is `--output`; a bundled short option with `O` on `git grep`, `-lOsh`, asks too), **and about `git add -u`/`--update` and `git commit -a`/`--all` (they refresh every tracked gitlink)**; timeout and process-group kill). `exec` uses H12 in service worktrees with `code` or `assistant` and API roles with a shell and the tool grant. The sandbox must pass its checks. | Host commands run with the user's privileges, and a program the name list does not know (one the repository ships, `find -exec`, a git alias) is not caught by the denial, only by the terminal approval |
| H5 | `pipeline.py` (`_run_test_command`) | `[tests] command` with `shell=True` in a run worktree for baseline and fix rounds of `ah do --host-tests` | hostexec (per-run approval bound to run, base and command, or the opt-in in a foreground `ah do` only; refused when the run's pinned base cannot be read; scrubbed environment; only under the run's worktrees) | no OS sandbox; an agent running as the same user can still edit the approval store or the user config. Without `--host-tests`, `ah do` runs its tests through H12 |
| H6 | `serve.py` | `osascript` for desktop notifications (a fixed script that takes the text as arguments) | none (fixed argument vector) | nothing known. The service reaches H1, H2 (fixer role), H4 (chat sessions), H7 and H12 (tests) |
| H7 | `ship.py` | `gh` (auth status, `pr` list, create, checks, view, diff, review, merge, and `run` list and view) | none (fixed argument vector; runs only from `ah ship`/`ah review`/`ah merge` or an approved serve action, with the user's own `gh` login; the base and remote names pass `gitops.check_ref` first; `gh` starts git in its cwd and cannot be given `-c`, so it always runs with `gitops.git_environment`: in a worktree the same pinned `GIT_DIR`/`GIT_COMMON_DIR`/`GIT_WORK_TREE` after the same `.git` check, and everywhere the submodule and hook settings of H1 (`gitsafe.GIT_SAFE_CONFIG`: `diff.ignoreSubmodules=all`, `submodule.recurse=false`, `status.submoduleSummary=false`, `core.fsmonitor=`, `core.hooksPath=/dev/null`, `push.recurseSubmodules=no`, `fetch.recurseSubmodules=no`, `safe.bareRepository=explicit`) through `GIT_CONFIG_COUNT`/`GIT_CONFIG_KEY_n`/`GIT_CONFIG_VALUE_n`, any inherited `GIT_CONFIG_*`/`GIT_CONFIG_PARAMETERS` replaced, and `GIT_LITERAL_PATHSPECS=1`; `gh` keeps the worktree as its cwd, because `gh pr merge --delete-branch` also deletes the local branch and must not do that in the main checkout) | nothing known beyond the user's `gh` permissions |
| H8 | `jobs.py` | the MCP job runner `python -P -E -m agent_harness.jobs`, which starts `python -P -E -m agent_harness.cli do`, `review` or `research` (the `ah serve` LaunchAgent and `mcp.py` build the same `-P -E` command line) | allowlist (the MCP tools build the argument vector from fixed words, a run id and task files; `-P` keeps the repository, the job's cwd, off `sys.path` and `-E` ignores `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`...; see "Python launch environment" below; one job slot; `AGENT_HARNESS_SURFACE=mcp`) | a job never runs host tests (`request_run_approval` refuses at once, no approval row) and never takes the opt-in shortcut; `ah approve` refuses an MCP surface |
| H9 | `cli.py` | `<codex or claude> --version` (`ah doctor`), `launchctl load`/`unload` (`ah serve --install`), `webbrowser.open` (`--open`) | none (fixed argument vector; started by the user's own command; binary paths come from the user layer only) | nothing known |
| H10 | `serve.py` (`launch_agent`) | the macOS LaunchAgent that `ah serve --install` (H9) writes: launchd keeps `python -P -E -m agent_harness.cli serve` running, with the repository as its working directory | none (fixed argument vector built by `launch_agent`; `-P` keeps the repository, the service's cwd, off `sys.path` so a planted `agent_harness/` there cannot run, and `-E` ignores the `PYTHON*` variables; installed only by the user's own command) | the service then runs unattended with the user's privileges and reaches H1, H2, H4, H6 and H7 (never host tests); it is as trusted as the user config that configures it |
| H11 | `mcp.py` (`_start`) | the argument vector of an MCP job: `python -P -E -m agent_harness.cli do`, `review` or `research` plus a run id and task/plan files the server wrote; the job itself is started through H8 | allowlist (fixed words, a generated run id and files the server created exclusively under the state directory; `-P -E`; one job slot, `[mcp] max_jobs`; `AGENT_HARNESS_SURFACE=mcp`, which also makes `ah approve` refuse) | the client's task text is a prompt for agents, not a command, but agents it drives reach H1 and H2; a job never runs host tests: its test command runs through H12, or the run ends `blocked` |
| H12 | `core/seatbelt.py` (`_launch`) | the isolated Python launcher, `/usr/bin/sandbox-exec`, the fixed shell trampoline and the requested argv. The backend self-test uses the same path | OS sandbox (default-deny Seatbelt profile, cleared bootstrap port, host-verified per-run markers and a release barrier) | private macOS APIs, hard-link scan and process cleanup race limits. Reached through `testbox.py` by Claude workers with `Exec`, service chat and API roles with `exec`, and by tests in `ah do` by default, MCP jobs, `ah orchestrate`, `ah goal resume` and `ah serve` |

### Sandbox core (S3a-1 slice 1)

**Nothing uses it yet.** A future caller supplies an exact environment, a filesystem policy and a private record
directory outside its worktree and filesystem roots. Darwin availability requires a passing self-test with live
controls and an unconfined caller. A missing backend blocks the request. The network, loopback and Unix sockets are
always denied: there is no setting that opens them. Programs that need a Mach service do not start, `nohup` among
them. The environment passes through the launcher's argument vector, which other local users can list, so it must
never hold a secret.

The core records the run and scans each write root for hard links to entries outside it, including linked special
files. A caller can pass a check that runs once the run has reserved its write scope, when no other run can change it.
The caller trusts read roots, which can contain hard links. Deny rules match by path, so another name for a denied
file inside a read root stays readable. Write roots cannot overlap the invoked or resolved harness interpreter, its
Python prefix or runtime, the harness package, or a symlink on the way to them. The launcher uses the interpreter
resolved at import, with `-I -S`, an empty environment, two control pipes and a capture pipe. It applies resource
limits, lowers its priority, clears the task's Mach bootstrap port and execs `sandbox-exec`. The fixed shell
trampoline hands off to a Python exec shim in the same PID. The host checks both markers with `sandbox_check` before
releasing the shim. The negative marker depends on default deny. The shim closes its control descriptors and execs the
requested argv with the exact environment. A Darwin exec event confirms startup. The profile denies `kern.proc`
sysctls, including the process list.

A run may add 256 processes to those the user has when it starts, unless the policy says otherwise. macOS compares
`RLIMIT_NPROC` with all processes of the user, so the limit is computed for each run. It keeps 128 back for the user
and as many again as the run may use, which cleanup needs. A run gets fewer processes when many are in use, is refused
when fewer than 64 are left for it, and as root, where the limit has no effect. A policy can also reserve disk space:
a run does not start, and ends as blocked, when a volume it writes to has less free space than that. The same happens
when macOS reports critical memory pressure. The files a stopped run wrote to the worktree stay there. Not limited are
threads, open files over all processes together, and memory below the critical level: there a run can slow the machine
down until its time is over. A run that uses up its processes can make a fork in another run fail.

Hidden roots grant nothing. Inside one, a read that no other rule grants fails with ENOENT instead of EPERM, so a tool
that searches parent directories for configuration carries on. Writes still fail with EPERM and deny roots override
hidden roots. The rule leaves out the marker directory: a rule that covered it would deny the negative marker even in
a permissive profile, and the host check would pass without a sandbox.

Cleanup stops the direct child independently of enumeration and reaps it with `waitpid`. It finds the others by
ancestry: the kernel gives each process a number that is never used again, and records that of its parent. An exec
replaces the latter with the current parent, launchd for an orphan, so a parent outside the run proves nothing. That a
process does not belong to the run is shown by the generation of its creator, which never changes. The kernel tells it
since macOS 15.4; if it does not name the harness as the creator of the launched process, the command is not released.
When neither is known, the markers decide, which is slow. It signals through a libproc audit token bound to the
generation of the process that was identified, which an exec or a reused PID invalidates. A killed process makes room
for a new one under the process limit, so killing alone may never end a run that forks in a loop. When cleanup takes
longer than usual, a helper of the harness fills the room with processes that have ended and that it does not reap.
They cost almost nothing but count for the limit, so that no process of the run can fork any more. Stopping processes
with SIGSTOP instead does not work: one that signals its own group wakes itself up again. Tracing must stay denied,
because a stopped process whose tracer does not answer ignores SIGKILL. Cleanup requires two empty scans within a
deadline. A scan in which a process ended before it was identified does not count as empty: its child may be missing
in the list, as in a chain of processes that each fork once and exit. Neither does one in which a process of the run
is still exiting, because its threads can finish system calls that change the worktree. Without two such scans within
30 seconds the run is quarantined. Processes that are left then have no limits any more, neither of time nor of disk
space, until a person stops them. A lost exit status blocks the result. Capture must reach EOF within two seconds
after cleanup, or the result is blocked, marked truncated and quarantined. The private Seatbelt APIs and profile
operations need real macOS probes. A concurrent host writer can race the hard-link scan, and SIGKILL of the harness
can leave descendants. The self-test runs again until it has passed once.

A run can change everything in its write roots but cannot move, replace or remove the roots themselves.

Records store paths and directory inodes for the worktree and all write roots, including scratch outside the worktree.
They name the paths that the policy grants: an admission refuses a path that leads through a symlink, and a check
compares a path both as given and resolved.
All callers must share one record directory: runs that use different ones do not see each other. A check matches
overlapping paths or an inode in the queried directory's ancestry, including after a rename. A copy to another volume
or a query about a parent of the moved tree can escape the inode check. The device is not compared, because its number
can change at a restart: an equal inode on another volume blocks a run needlessly until a person releases the record.
An admission deletes older `clean` records. Records are atomically replaced and synced
under a lock with a five-second acquisition deadline. `running` becomes `clean` after verified cleanup or
`quarantined` when cleanup is doubtful. A failed clean write triggers a quarantine write. A lock timeout during finish
leaves the running record in place. A stale owner blocks its scope. An unreadable or older active record with unknown
scope blocks all queries. The harness checks quarantine before staging and committing, merging, resuming, cleaning,
and removing worktrees. It also checks before shipping. One lock per project, `state/sandbox/.admission.lock`, keeps
admission apart from staging, committing, merging, pruning and removal, so no run starts between a check and its use. The lock
trusts that no other local user can rename directories above the checkout. `ah quarantine` lists records. `ah quarantine stop <id>`
stops processes using their markers. `ah quarantine release <id> --note "checked"` releases a record after inspection.
Release warns when the record has no markers.

### Test policy

`testbox.py` builds one sandbox request for each test command in a harness worktree. A refusal blocks the tests.
On Linux the sandbox is unavailable. The service includes the result in the push or PR approval request.
If cleanup leaves the worktree quarantined, the service finishes the event with a notification and no approval.
When SIGTERM cancels a test, both service loops finish the batch with `tests: blocked — cancelled` and stop.

**Rules.** Each has one function that applies it. New code uses that function instead of a check of its own.

| Rule | Function |
|---|---|
| Before and during a run, the host executes nothing that a worker can write. Its git calls on the worktree use `/usr/bin/git`, never one from PATH, get a constructed environment, fetch nothing, and are limited in time and output. | `gitops.bounded_process` |
| There is one home directory: the account's. A `HOME` that names another one blocks the run. | `_home` |
| A path from the configuration or the environment means what it means to the tool that uses it: `~` is expanded and `link/..` is resolved, not shortened. Of the test options only `deny_roots` may be relative, inside the main checkout. A credential location from a variable is denied both as written and with `~` expanded, because programs differ. | `_location`, `_configured` |
| A refusal compares names and ignores case. A permission, or an exception to a refusal, compares the directories themselves. | `sandbox.within`, `sandbox.overlaps`; `_is`, `_inside` |
| The harness keeps records and scratch in directories that belong to the harness user and that nobody else can open. Nobody else can write to the directories above them, up to the home directory or the state directory, none of them is a symlink, and none lies in a worktree. Access control lists are not checked. | `_private_directory`, `_registered` |
| What a worker can change is checked twice: before the policy is built and again once the run has reserved the worktree. The checks have limits, follow no more symlinks than the kernel does, and never wait for the worker, not even at a FIFO. | `_registered`, `_check_contents`; `sandbox.follow` |

**Access.** The worktree needs an intact git pin and no populated gitlinks. The worktree and fresh per-run scratch are
writable. The worktree's git admin data and the common `HEAD`, `config`, `packed-refs`, `shallow`, `info/exclude`,
`objects` and `refs` are read-only. The policy grants no additional paths for git object alternates. Tool installations
get layout-based read grants from the harness PATH, with the Apple developer bin after the user's tools. A tool symlink
that lies outside every granted directory is recreated in scratch, because the core grants only resolved paths.
Credential paths and extra deny roots override read grants. Credential paths include the locations that the harness's
Codex accounts, the token files of its gateways and providers, and the usual variables (`CODEX_HOME`, `GH_CONFIG_DIR`,
`KUBECONFIG` and others) name. A relative deny path that also exists in the writable worktree blocks the run.

**Trusted input.** The user's configuration, environment and installed tools are trusted. The policy does not detect a
configured tool or credential path that leads through a worker's worktree, or a worktree of another project that was
placed around the records or the scratch of this one.

**Secrets in git.** The whole object store is readable. A secret that was ever committed or even staged stays
readable until git prunes it. The common git config is readable too. A test can print those secrets. Output that
redaction misses can reach the models. Revoke a secret that has been in the repository.

**Records.** Execution records live in `~/.local/state/agent-harness/sandbox/records`, one directory for all projects of
the user, so a run sees every other run's reservation and quarantine. An unreadable record there therefore blocks every
project.

**Audit and redaction.** `sandbox.jsonl` in the run directory records each sandbox execution or refusal with mode
0600. It records the execution id, command hash, redacted command, policy and result. The execution id links
the audit entry to its sandbox record when that record exists. Audit write failures are logged and the test
result still applies.

The harness redacts captured test output before writing the log or deriving summaries. It also redacts test
commands and diagnostics before recording or showing them. This applies to the host test log and summaries too.
It takes the values of secret-named environment variables of the harness and ignores values shorter than
eight characters. It recognises common token shapes, private key blocks and URL passwords. A redacted test
id is treated as a new failure. Redaction is a safety net, not a security boundary. It cannot recognise all
secrets, especially when a test transforms them. One known gap: a long output loses its middle, and when the header of
a private key was in that part, the key has no footer and the rest starts in its last full line, the short line after
it stays readable.

**Job states.** Cancellation moves a background job from `running` to `cancelling` while its runner cleans up.
The slot stays occupied until the runner exits and the job becomes `cancelled`. A policy refusal or an
uncertain cleanup blocks the pipeline run. A job is signalled only while its process number still has the start time
that was stored; a number reused in the instant between that check and the signal is not detected. The execution record can keep its worktree quarantined after exit.

**What a run leaves behind.** Files a run leaves in the worktree stay there, ignored ones included. A bytecode file it
planted under `__pycache__` runs in any Python that does not honour `PYTHONPYCACHEPREFIX`: in a later sandboxed run one
started with `-E` or `-I`, and outside the sandbox any Python a person starts in that worktree. The worker could have
written the same file before the test. Scratch is removed after verified cleanup and retained for quarantined results.
A run spends at most 60 seconds removing scratch. `ah clean` proceeds with its other cleanup. A test can prevent
the removal with a file flag, an access control list or very deep directories. The result names the directory left.

**Limits.** 4096 open files per process, 1 GiB per file, 256 processes, and 5 GiB of free disk space that a run leaves
alone. The free space is checked every few milliseconds, so a run can use a little of it before it is stopped.
An audit line is written when an execution ends, so a harness that is killed leaves none; the execution record remains.
Only the test's own output says which tests failed, so a test can lie about names. Only an exit code below 126 and a
complete log of both runs can excuse a failure as known on the base. An access control list on the home directory that
lets another user write is not detected.

**Hidden files.** Whatever is not granted in the main checkout, or in the home directory when that contains the
checkout, looks absent. pytest, for one, stops with an error when it may not read a `pyproject.toml` above the worktree.
A test that needs an ungranted file there therefore reports it as missing, not as forbidden. Configuration above a
checkout that lies outside the home directory still fails with EPERM.

**Configuration.** The user can set `dependency_dir`, `toolchain_roots` and `deny_roots` in `[tests]` or in the
project's user test table. A dependency bundle can provide a read-only venv, `node_modules`, or both. The user
provisions the bundle and keeps it current. The policy performs no lock-file verification. A bounded, symlink-free walk
blocks mutable dependency environments with untracked or ignored entries. Dependency symlinks must resolve into the
bundle. uv operates offline. CI runs `uv run -q --with pytest python -m pytest -q` with pytest in the bundle.

**Environment and limits.** The child receives a constructed environment with a scratch home, temporary directory,
caches, Python bytecode prefix and neutral git identity. A tool installation or bundle is granted as a whole: another
checkout inside it is readable. The policy uses the configured test timeout, captures up to 4 MiB, and requests a 1 GiB
file limit and 4,096 open files subject to the hard limits. Seatbelt denies network access and POSIX semaphores,
including those needed by `multiprocessing.Queue`. The sandbox has no compiler support.

**Open paths (what the hotfix did not close; B2 is closed by the change that follows it, the rest stays open).**

- **B2** (H1, H3, H7) is **closed for the harness's git calls in worktrees.** A worker that rewrites a worktree's
  `.git` pointer file, replaces it with a directory or a symlink, or adds `core.sshCommand`/`filter.*`/`diff.*`/
  `include` config to a git directory of its own, no longer gets that config read: every call in a harness worktree
  runs against the git directory git registered in the main repository (`gitops.pin_for`) and is refused with
  `GitTamperError` (run status `blocked`) when `.git` is not the plain pointer to it. Tests:
  `tests/test_worktree_git_pin.py` and the `ah do`, ship, serve and supervisor cases. What remains: the main
  checkout's git configuration is trusted user configuration; `ah` run with its cwd inside a harness worktree finds
  the repository from the checkout that owns the directory (`gitops.harness_checkout`), never through the worktree's
  `.git`; `gh` runs git in its cwd with the pin, the submodule settings and literal pathspecs (H7);
  the chat tools of H4 (a read-only `git` the shell policy allows, an approved command) run in a session's worktree
  with the same pinned environment as `gh` (`gitops.git_environment`: `GIT_DIR`, `GIT_COMMON_DIR`, `GIT_WORK_TREE`,
  literal pathspecs, the submodule settings), and `tool_bash` returns an error and runs nothing when that environment
  cannot be built (a tampered `.git`, a populated gitlink, no pin); the file tools' refusal to write a `.git` path
  still protects the pointer (see "Submodules"); a worker's own `git` inside its Codex sandbox is covered by that sandbox
  (H2), not by this pin. A pin that cannot be established fails closed: a git call below
  `<checkout>/.agent-harness/state/wt/<name>` with no trusted repository raises `GitTamperError`, and
  `create_worktree` without one creates nothing.
- **Submodules** (H1, H4). Pinning does not cover them: with a gitlink in the index or in HEAD at `sub/` and a
  `sub/.git` in the work tree, git commands that compare with the work tree (`status`, `diff <rev>`, `add`,
  `rm --cached` on the path) start a child `git status` inside `sub/` with the repository variables stripped, and the
  child follows `sub/.git` (a file a worker wrote) to a git directory the worker wrote and runs its `filter.*`.
  Harness git therefore **never inspects a submodule's work tree**: every call passes `diff.ignoreSubmodules=all`,
  `submodule.recurse=false`, `status.submoduleSummary=false`, `push.recurseSubmodules=no` and
  `fetch.recurseSubmodules=no`, and runs with `GIT_LITERAL_PATHSPECS=1` (a path is never a pattern: a file named `*`,
  `s*`, `[s]ub` or `:(glob)**` next to a populated gitlink `sub` would make `git add -- <name>` match `sub` and
  refresh it; with literal pathspecs it is staged, or refused, as the file it is); `gitops.SUBMODULES_SKIP`
  (`--ignore-submodules=all`) is the only form used where git compares with the work tree, and
  `gitops.SUBMODULES_SEE` (`=none`, which shows a gitlink and runs nothing) only for tree-against-tree and
  index-against-tree comparisons (a source test, `tests/test_submodule_guard.py`, pins every use); `stage_safely`
  refuses, as "nested repository or submodule", any path that is a directory, has a `.git` (itself or in a parent), or
  is a gitlink in the index or HEAD, and gives it to no git command; a base submodule whose directory now has a
  `.git` is not merely refused: see "populated gitlink" below. So a worker's changes inside a submodule are
  never staged, and the run report lists the refusal. A gitlink that reaches the index anyway (the worker's own
  `git add`) is removed with `git update-index --force-remove` (a changed one is reset to HEAD; never
  `git rm --cached`) and the run ends `blocked` (`gitops.NestedRepositoryError`, `blocked_by: nested_repository`):
  the worker is not asked to fix it. In `integrate`, a merge that stages a gitlink is still `fix_created` (an unsafe
  merge), after the gitlink is removed from the index; a merge that conflicts halts the node for a person, and a
  gitlink it staged is removed first there too.
  **A configuration default is not enough, and a populated gitlink blocks.** `submodule.<name>.ignore` in the work
  tree's `.gitmodules` (`ignore = none`) overrides `diff.ignoreSubmodules`, whether it comes from `-c`, from
  `GIT_CONFIG_COUNT` or from a config file, so `git status` and `git diff <rev>` run by `gh`, by the chat tool's shell
  or by you still start the child git. Only `--ignore-submodules=all` on the command line (what the harness's own calls
  pass) wins over it. A gitlink in the index or in HEAD whose work-tree directory has a `.git` can only come from a
  worker (`git worktree add` never populates a submodule), so it is never tolerated: `stage_safely`, a resumed run,
  serve's CI-fix path and `integrate` remove the `.git` (never following a link: a symlinked `.git`, gitlink directory or parent is removed as a link and
  its target is untouched). The removal resolves no path after checking it: the work tree and each component are opened
  with `O_NOFOLLOW` relative to the directory above, a file or link goes with `unlink(dir_fd=)`, and a directory is
  first renamed to `.git.ah-removed-<random>` and then removed with `shutil.rmtree(dir_fd=)`, so a process of the
  worker that swaps a directory for a symlink meanwhile cannot send the removal to another repository's `.git`
  (where `rmtree` cannot avoid symlink attacks nothing is removed and the run stays blocked). A gitlink path is
  data from git, not a safe path (`git mktree` accepts a tree entry named `..`): one that is absolute or has an empty,
  `.`, `..` or `.git` (any case) component, a backslash or a NUL (`gitops._unsafe_gitlink_path`) always counts as
  populated, is never looked up or removed, and goes to no git command, so the run is blocked and the message says
  the `.git` could not be removed; if the quarantined `.git.ah-removed-<random>` cannot be deleted, the message names
  it for deletion by hand. Then end
  the run `blocked` (`gitops.NestedRepositoryError`, `blocked_by: nested_repository`) before any later role, test or
  `gh` call; `gitops.git_environment` (so `gh`) and `tool_bash` refuse to start anything in such a worktree. `.gitmodules`
  is a protected path (`shell_policy.PROTECTED_WRITE` and the default `[safety] protect`): never staged by the
  harness, and a chat edit or write of it needs a terminal approval. `safe.bareRepository=explicit` is part of the
  environment settings (`gitsafe.GIT_SAFE_CONFIG`): git never discovers a bare repository a worker wrote into a
  subdirectory. What remains: your own `git status` in a worker's worktree runs what the worker planted when the
  base has a submodule `.gitmodules` marks `ignore = none` and the directory is populated (a worker made it so): do
  not run git there, use `ah` (it shows the diff), or `git status --ignore-submodules=all`.
- **Same-user processes.** An agent or any program running as you can drive a pty, edit `serve.db` (the approval
  store) or your user config. The tty check on `ah approve` stops scripts, chat tools, the web page and MCP clients
  from approving by accident; it is not proof that a person approved. The boundary is the coordinator's own
  permission prompts, and those are patterns, not a sandbox.
- **Approved host tests.** A test command you approve or opt in to runs with your privileges. It runs code
  the agents wrote.
- **Merged code runs under your own tooling.** What you merge (a hook, a `Makefile`, a `conftest.py`, a package
  script) runs the next time you or your tools use the checkout. The harness refuses protected paths and agent
  or shell configuration in a branch, but it cannot judge every file that something may one day execute.
- **Name lists.** The interpreter/runner denial in `ah serve` chats and the `ah chat --yes` carve-outs are lists of
  names and protected paths: defence in depth. A program they do not know still needs a terminal approval.

**Python launch environment.** Every Python the harness starts (the job runner, an MCP job, the `ah serve`
LaunchAgent) runs `python -P -E -m ...`, and the plugin launcher `scripts/mcp.sh` unsets every `PYTHON*` variable of
its environment and exports `PYTHONSAFEPATH=1` before it starts `ah`; for the `uvx` fallback it also unsets every
`UV_*` variable and passes `--no-config --isolated`.

- `-P` (`PYTHONSAFEPATH`) keeps the current directory, the repository, off `sys.path`: a planted `agent_harness/`
  or `json.py` there is not imported.
- `-E` makes the interpreter ignore every `PYTHON*` variable: `PYTHONPATH` (modules), `PYTHONSTARTUP`,
  `PYTHONHOME` and `PYTHONUSERBASE` (another standard library or user site), `PYTHONBREAKPOINT`... It does
  **not** disable the user site (`-s` would): `pip install --user` installs keep working, and so does a `.pth`
  file in your user or system site-packages.
- It does **not** cover: code in the installed environment itself (site-packages, `sitecustomize`, `usercustomize`,
  a `.pth` file, the `ah` entry-point script, a `uv tool` environment), which is as trusted as your user account
  (a process running as you can edit them); variables other than `PYTHON*` that make a program run code (`LD_PRELOAD`,
  `DYLD_INSERT_LIBRARIES`, `BASH_ENV`, `PATH` order: the launcher prefers `~/.local/bin/ah`, a fixed place, over the
  first `ah` on `PATH`); and a worker that already runs as you and can write those files. This is same-user
  environment hygiene, not a sandbox. The launcher's `uvx` fallback is pinned to a commit SHA (`AH_REF` at the top of
  `scripts/mcp.sh`), never to the moving default branch.

Callers that start no process themselves reach these rows:

- **`ah do` (foreground, at a terminal):** H1, H2, H5, H12. `--host-tests` needs this run's approval or the opt-in.
- **`ah orchestrate`, `ah goal resume`:** H1, H2 (workers through `backends/coding.py` and `pipeline.execute`), H12 for
  the goal baseline, node tests, `integrate.merge_node` and `integrate.final_verify`.
- **`ah serve` (CI fix, `on_ship`, chat):** H1, H2 (fixer), H4 (chat tools), H6, H7, H12 (CI fix and ship tests).
- **MCP (`harness_do`, `harness_review`, `harness_research`):** H11 builds the command, H8 starts it, then the
  rows of the command it starts.
- **`ah serve --install` (LaunchAgent):** H9 writes and loads it; the service it keeps running is H10.
- **`ah chat`, `engine = "api"` roles:** H4.
- **`mcp.py`, `config.py`, `web.py`:** no process of their own. `mcp.py` starts jobs through H8 (H11), `config.py`
  asks git through H1. `supervisor.py`, `integrate.py` and `backends/coding.py` reach H1, H2 and H12 as listed above.

## 8. Surfaces

- **CLI.** Today's commands, plus:
  - `ah chat` (terminal chat on the agent loop);
  - `ah serve`;
  - `ah approve`;
  - `ah timers`.
- **Web chat**, a local SPA served by `ah serve`:
  - sessions;
  - streaming chat with tool-call cards;
  - approval buttons;
  - diff viewer;
  - pipeline runs;
  - cost and cache meter;
  - API-key setup.
  It is plain HTML and JavaScript served by the standard library (`agent_harness/web/`), so it
  ships in the package itself and users need no Node.
- **MCP server** (`ah mcp`). Exposes `harness_do`, `harness_status`, `harness_review`,
  `harness_research` and `harness_approve`, so any MCP client can drive the harness.
- **Claude Code plugin.** A plugin manifest in this repo bundling:
  - the skill;
  - the MCP server;
  - slash commands (`/ah-do`, `/ah-ship`, `/ah-review`).
  Installed from the repo as a marketplace.
- **Codex.** The skill plus `codex mcp add ah -- ah mcp`.
- **Extensions.** MCP servers in config; custom roles and prompts per project; hooks
  (pre/post tool, on event); Python entry points for custom tools and providers.

## 9. Setup

- **Install.** `uv tool install agent-harness`, then `ah init`.
- **Interactive wizard.** Detects:
  - installed `codex` and `claude` CLIs;
  - a local router on common ports;
  - API keys in the environment.
  It writes the user config, sets up the project (rules, test command, CI template) and runs
  `ah doctor`.
- **One-line test.** `ah chat "hello"` works with any single configured route.

## 10. Token cost principles

1. Idle costs nothing: work starts only from inbox events.
2. A stable, cacheable prefix. Measure it in the usage ledger (§11): cache hit rate per role and
   provider.
3. Small fixed context: short rules files, a memory index instead of whole notes, plans under
   about 150 lines.
4. Keep search results focused; conclusions, not file dumps, enter the main context.
5. Delta reviews on fix rounds. Baseline test failures don't trigger work (done in v0.1).
6. Batch events. Budget every session. Pick the model per role.

## 11. Usage tracking

Every model call, from any engine or surface, writes one row to a usage ledger: a SQLite table in
the user state directory, shared by all projects.

- **Each row records:**
  - who made the call: time, surface (CLI, chat, service, MCP, library), project, session or run, role;
  - the route: engine or provider, model, account or route (a name, never a secret);
  - tokens: input, output, cache read, cache write, reasoning;
  - estimated cost, duration and outcome (ok, error, rate-limited, cancelled).
- **Token sources.** API providers and compatible gateways report usage directly. `claude -p`
  usage comes from its JSON output. Codex usage comes from session totals.
- **Cost.**
  - Cost is estimated from a price table in config; the user can override prices.
  - Subscription and OAuth routes are marked as subscription with no cost, and their tokens are
    still counted.
  - Rows whose price is unknown are marked unknown, never counted as zero.
- **Views.** `ah usage` filters by `--today`, `--week`, `--project`, `--role`, `--model` and
  `--route`. It shows calls, tokens, cache hit rate (cache read ÷ input) and cost. There is also
  a CSV/JSON export, and the web chat has a usage page with the same data.
- **Quota state.** Subscription accounts show cooldowns, the last rate-limit message and the
  expected reset time. Router accounts show their last error. `ah status` reads this.
- **Budgets.**
  - Daily or monthly limits per route, provider or project.
  - At 80% the outbox warns. At 100% new runs on that route stop, or fall back if a fallback is
    configured, and running sessions end cleanly at their next turn.
  - Session budgets (§4) sit inside these limits.
- **Library use.** An application that imports the core gets the same ledger with its own
  surface name. It can then see its spending next to the coding agents' spending on the same
  routes.

## 12. How a larger application uses the core

The reference application (a desktop research assistant with document RAG) keeps its own
retrieval and answer pipeline. It takes from the core only what it would otherwise build again:
- providers with caching and accounting;
- the agent loop and tools for its upcoming tool use;
- deferred approvals;
- timers and inbox for scheduled work, such as weekly research on a topic;
- memory.

Its coding work uses the code product as today. Migration is opt-in per feature; working code
is not rewritten for the sake of it.

## 12a. Task graphs: `ah orchestrate`, `ah goal status|resume|cancel`

The serial graph runner is specified in [SUPERVISOR.md](SUPERVISOR.md), which also lists what each slice built, for the
coding backend only.

- `ah orchestrate "<goal>"` plans a graph, has it reviewed and submits it as a goal. A person starts it (at the
  terminal, with `ah approve` or on the web page) unless the user config allows graphs like it. `ah serve` goes on with
  a goal whose quota is back or whose process died.

- `ah orchestrate --graph g.json [--dry-run] [--approve <graph_hash>]` validates a task graph
  (`decompose.validate_graph`), prints its nodes, the overlap edges it added and the budget, and runs
  it only with the exact hash. `core/graph.py` keeps goals, nodes, attempts, receipts and events in
  `state/serve.db`; every write is fenced by a goal lease token.
- Each node is `pipeline.execute` on an attempt branch (`write_git=False`, so the agent has no write
  access to `.git`), merged by `integrate.py` into `<branch_prefix><goal>` only after its tests pass
  on the merged tree. The base branch and `merge_locally` are never touched.
- `ah goal status <id> [--json]`, `ah goal resume <id>` and `ah goal cancel <id>` show, continue or
  cancel a goal.
- The goal baseline, node tests, integration and final verification use the sandbox (H12). With a test
  command and no working sandbox, the coding node ends `env_blocked` before any model call, even when
  `[tests] baseline = false`. A quarantine halts the goal until the record is released with `ah quarantine`
  and the user runs `ah goal resume <id>`.

## 13. Phases

Status (2026-12-03): phases 1 and 2 done (phase 2's live GitHub run: a failing PR in a private
sandbox repository was fixed and pushed after one approval, and its CI passed). Phase 3 built:
`ah serve --web` serves the web chat; chat sessions work in their own worktrees and ship as a PR
after one approval; the API-key setup stores keys in `keys.env` (mode 600). The page is plain
HTML/JS served by the standard library instead of a Vite/React build, so the package keeps zero
dependencies and needs no Node; a live run chatted, reviewed the diff and queued the PR approval in
a browser (the approval itself is the user's).

Phase 4 done (v0.4.0): `agent_harness.core.__all__` is the stable API, documented in
[LIBRARY.md](LIBRARY.md) with a compatibility promise and a runnable example; `Worker` (shared with
`ah serve`) runs handlers for due timers and events. The reference application pins `v0.4.0`, keeps
its timers in its own backed-up SQLite database, and a weekly research schedule set from its chat
fired on time and finished its research run.

| Phase | Delivers | Done when |
|---|---|---|
| **1. Core + setup + plugins** | providers (Anthropic, OpenAI, Google, compatible), agent loop with tools, permissions and budgets; `ah chat`; `ah init` wizard; `ah mcp`; Claude Code plugin manifest; usage ledger, `ah usage` and budgets | `ah chat` edits a file through each provider in a test repo; cache-prefix tests pass; the plugin installs in Claude Code; the MCP server drives `ah do` from Codex; `ah usage` shows calls from every engine with cache hit rate |
| **2. Always-on** | `ah serve`, inbox/timers/outbox, GitHub events by polling, deferred approvals, memory, compaction | a failing CI run on a PR leads, with no command typed, to a fix pushed after one approval; idle service makes no model calls |
| **3. Web chat** | the SPA over the service API | a user with only an API key installs, chats, approves and ships a PR from the browser |
| **4. Library adoption** | stable `core` API, docs and examples | the reference application runs a scheduled research task through core timers |

Each phase is planned in small jobs. One job runs at a time. The cost estimate (sessions or
calls) is written down before starting.
