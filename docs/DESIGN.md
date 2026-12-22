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
  guarded local merge.
- **Harness Git.** Git subprocesses receive `-c core.hooksPath=/dev/null -c core.fsmonitor=`
  and child-only `GIT_CONFIG_NOSYSTEM=1`. Commit and merge also use `--no-verify`.
  Git 2.35.1 and earlier can interpret `core.fsmonitor=false` as a hook pathname. The empty
  value disables fsmonitor with both the older pathname handling and newer boolean handling.
  The Git fingerprint covers the common config, hooks tree and exact local base ref, including
  packed refs. Symlinked fingerprint inputs are errors. Before-and-after comparisons are part of S1.
- **Credentials.** API keys live only in the service process. Tool subprocesses get a scrubbed
  environment. A later option is a credential-injecting proxy for agents that must call
  authenticated APIs.
- **Host tests.** `[tests] command` is repository-supplied code that runs on the host, unsandboxed,
  with a scrubbed environment (`core/hostexec.py`). It runs only with (a) the user-layer opt-in
  `[projects."<project id>".tests] unsandboxed = true`, where the project id is the resolved absolute
  path of the main checkout (not `[project] name`, which a repository sets), **honoured only inside a
  foreground `ah do` run** (`hostexec.foreground_run`, entered by `pipeline.pipeline` on the thread
  that runs it; never in a job the MCP server started), or (b) a per-run
  approval. Only `ah do` asks: before any model call it records a `host_tests` approval bound to the
  run, the base commit and the exact command, prints `ah approve <id>` and polls (`[tests]
  approval_timeout`, `approval_poll`, user/package layers only; the wait is capped at 24 hours). The
  grant is a `ContextVar` set by `pipeline.pipeline` and tied to the asking thread, so threads,
  `ah serve` (CI fix, `on_ship`, chat) and the orchestrate path (goal baseline, node tests,
  `integrate.merge_node`, `integrate.final_verify`) never hold one: they are `blocked`, never `passed`, with
  `[tests] baseline = false` and with the opt-in set too: the opt-in is a convenience for the person at the
  terminal, not a standing permission for unattended work. An MCP job is different: `harness_do` starts a
  real `ah do`, which asks for (and so can hold) a per-run approval that a person answers from a terminal;
  the opt-in is never honoured there (`AGENT_HARNESS_SURFACE=mcp`). A pending approval is expired when its run ends for any
  reason (a `finally` in `pipeline.pipeline`), when `ah do` gets SIGTERM while waiting (the wait
  becomes a refusal, the run ends `blocked`) and when `harness_cancel` cancels the MCP job. A job
  waiting for an answer therefore ends `blocked` at the timeout or on cancel and frees the MCP job
  slot. `EventStore.decide` refuses to approve a
  `host_tests` approval unless `human=True`; `ah approve` passes it only with a tty, an openable
  `/dev/tty`, a surface other than MCP and a typed `approve <id>`; the web page passes it only with
  `confirm = <id>`. No other code calls `decide`. **The tty and typed-id confirmation is same-user trust,
  not proof that a human approved.** It keeps a script, a chat tool or an MCP client from approving by
  accident; it does not stop an agent that has a shell as the same user from editing `serve.db` or the user
  config. The boundary against that agent is the coordinator's own permission prompts (the session that holds
  the shell); deny rules there help but are defence in depth, since a deny rule is a pattern, not a sandbox.
  S3 (a real sandbox) is the fix. The command shown in the prompt (CLI, web, notifications, `ah chat`)
  goes through `hostexec.printable`: control characters, ANSI/OSC escapes and bidi overrides are removed and
  newlines shown as `\n`, so it cannot redraw the screen or pose as another command.
- **Trust model.** The user config (plus the package defaults) sets the maximum: permissions, sandboxes, tool
  sets, binaries, accounts, gateways, the merge policy and every limit. The repository config can only narrow
  it. Every agent, worker, MCP, API and chat execution request goes through one gate before it runs: a test
  command through `core/hostexec.py`, an agent's tool call through the permission policy
  (`core/shell_policy.py`, `core/tools.py`), a vendor-CLI worker through the role's sandbox or tool set; the
  table in 7a names the gate of each entry point.
- **Repository config narrows only.** `config._sanitize_repo` is an allowlist (README, "What a repository's
  config can change"). The repository may set `[project]` (name, rules, notes), `[tests]` (command, baseline,
  timeout), `[worktree] link`, `[safety]` (protect, protect_extra, max_file_mb), `[git]` (base,
  fix_ci_rounds), `[pipeline]` (max_rounds, plan_rounds, research), `[chat]` provider and model, `roles`,
  `claude_tool_sets` and inert `[projects."<id>".tests]` options; every other table or key (`[git] merge`,
  `remote`, `branch_prefix`, `[prices]`, `[mcp]`, `[memory]`, `[permissions]`, `[binaries]`, `[serve]`,
  credentials, endpoints, budgets, ...) is ignored with a warning. Limits (`tests.timeout`,
  `safety.max_file_mb`, `git.fix_ci_rounds`, `pipeline.max_rounds`, `pipeline.plan_rounds`) can only be
  lowered; `protect` and `protect_extra` can only grow (built-in and user entries are kept); `link` entries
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

  `--tools` carries the built-in tool names derived from the role's allowed tool set (`Bash(git log:*)`
  becomes `Bash`, `WebSearch` stays; a role with no tool set gets `Read,Glob,Grep`, plus `Edit,Write,Bash` when
  its permission mode is `acceptEdits` or `bypassPermissions`, plus the web tools when it has web access), so
  `--restricted` does not silently drop tools a role may use; `--allowedTools` still carries the patterns.
  No role passes `--mcp-config`; a trusted user-layer option would be the only way to add servers back.
  `tests/test_claude_isolation_live.py` repeats the four probes (hook, `.mcp.json`, write outside cwd, write
  `.git`) against the real binary with the exact command `claude_command` builds (marker `live_claude`;
  skipped unless `AH_LIVE_CLAUDE=1` and a claude binary exist, so CI skips it).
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
`ah do` only), **OS sandbox** (a sandbox the operating system enforces, from the vendor CLI), **allowlist** (a
list of what may run: command policy, tool set or fixed argument vector), **none** (nothing stands between the
caller and the process except the fixed argument vector or the hardening named in the row). The only OS sandbox in
the system is the one the Codex CLI applies to its own commands; the harness has none yet (S3).

| ID | Module | Runs | Gate | Still open |
| --- | --- | --- | --- | --- |
| H1 | `gitops.py` | `git` for every repository operation of the harness: worktrees, staging, commits, local merge, ref updates, history scans, `push` | none (hardened invocation: `-c core.hooksPath=/dev/null -c core.fsmonitor=`, `GIT_CONFIG_NOSYSTEM`, `GIT_NO_REPLACE_OBJECTS`, `--no-verify`, explicit safe-staging and merge checks) | B2: a worker that rewrites the worktree's `.git` pointer file can aim the harness's own `git add` at a crafted git dir whose `filter.*` config runs on the host. Tracked separately; `_safe_add_dirs` and `validate_resume_worktree` only narrow it |
| H2 | `engines.py` (`run_cli`) | `codex exec` and `claude -p` workers: planner, executor, reviewers, research, fixer | OS sandbox for Codex (role `sandbox`: read-only, or workspace-write for executors; `--ignore-user-config`; project MCP servers disabled; no `--add-dir` into the git dir); allowlist for Claude (`--permission-mode`, `--allowedTools` from `[claude_tool_sets]` without interpreters or test runners, `--tools`, `--restricted`, `--strict-mcp-config`; writes outside the cwd and into `.git` refused) | Claude has no OS sandbox, and managed (organisation) plugins still load in a worker. A user config can widen a role (`danger-full-access`, `bypassPermissions`); the repository layer cannot |
| H3 | `engines.py` (`_rev_parse_path`) | `git rev-parse --git-common-dir` for the `--add-dir` guard; skipped when there is nothing to check | none (read-only plumbing, `GIT_CONFIG_NOSYSTEM`) | runs in a worker-controlled worktree, so it reads that worktree's `.git` pointer (B2) |
| H4 | `core/tools.py` (`tool_bash`, `tool_grep`) | a shell command the model chose (`ah serve` chat sessions, `ah chat`, `engine = "api"` roles); `rg` with a fixed argument vector | allowlist (`core/shell_policy.py`: only read-only git and listing commands run unasked; test runners, installs, `git push`, `rm -rf` and anything unparsed ask; scrubbed environment; timeout and process-group kill) | no OS sandbox: a command the user approves, or a policy the user relaxed, runs with the user's privileges. `ah chat --yes` approves everything |
| H5 | `pipeline.py` (`_run_test_command`) | `[tests] command` with `shell=True` in a run worktree: baseline, fix rounds, orchestrate integration, serve CI fix and ship | hostexec (per-run approval bound to run, base and command, or the opt-in in a foreground `ah do` only; scrubbed environment; only under the run's worktrees) | no OS sandbox; an agent running as the same user can still edit the approval store or the user config. S3 is the fix |
| H6 | `serve.py` | `osascript` for desktop notifications (fixed argument vector, text JSON-quoted) | none (fixed argument vector) | nothing known. The service reaches H1, H2 (fixer role), H4 (chat sessions), H5 (always blocked there) and H7 through the rows above |
| H7 | `ship.py` | `gh` (auth status, `pr` list, create, checks, view, diff, review, merge, and `run` list and view) | none (fixed argument vector; runs only from `ah ship`/`ah review`/`ah merge` or an approved serve action, with the user's own `gh` login) | nothing known beyond the user's `gh` permissions |
| H8 | `jobs.py` | the MCP job runner `python -m agent_harness.jobs`, which starts `ah do`, `ah review` or `ah research` | allowlist (the MCP tools build the argument vector from fixed words, a run id and task files; one job slot; `AGENT_HARNESS_SURFACE=mcp`) | a job's `ah do` can still run host tests after a human `ah approve` at a terminal; `ah approve` refuses an MCP surface, and an MCP-started job never takes the opt-in shortcut |
| H9 | `cli.py` | `<codex or claude> --version` (`ah doctor`), `launchctl load`/`unload` (`ah serve --install`), `webbrowser.open` (`--open`) | none (fixed argument vector; started by the user's own command; binary paths come from the user layer only) | nothing known |

Callers that start no process themselves reach these rows:

- **`ah do` (foreground):** H1, H2, H5. Host tests need this run's approval, or the opt-in.
- **`ah orchestrate`, `ah goal resume`:** H1, H2 (workers through `backends/coding.py` and `pipeline.execute`), H5 for
  the goal baseline, node tests, `integrate.merge_node` and `integrate.final_verify`: always `blocked`, with the
  opt-in set or not.
- **`ah serve` (CI fix, `on_ship`, chat):** H1, H2 (fixer), H4 (chat tools), H5 (always `blocked`), H6, H7.
- **MCP (`harness_do`, `harness_review`, `harness_research`):** H8, then the rows of the command it starts.
  `harness_do` asks for the per-run approval like any `ah do` without an opt-in and ends `blocked` at the
  timeout or on `harness_cancel`.
- **`ah chat`, `engine = "api"` roles:** H4.
- **`mcp.py`, `config.py`, `web.py`:** no process of their own. `mcp.py` starts jobs through H8, `config.py` asks
  git through H1. `supervisor.py`, `integrate.py` and `backends/coding.py` reach H1, H2 and H5 as listed above.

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

## 12a. Task graphs: `ah orchestrate --graph`, `ah goal status|resume`

The serial graph runner is specified in [SUPERVISOR.md](SUPERVISOR.md); S1a implements it for the
coding backend only.

- `ah orchestrate --graph g.json [--dry-run] [--approve <graph_hash>]` validates a task graph
  (`decompose.validate_graph`), prints its nodes, the overlap edges it added and the budget, and runs
  it only with the exact hash. `core/graph.py` keeps goals, nodes, attempts, receipts and events in
  `state/serve.db`; every write is fenced by a goal lease token.
- Each node is `pipeline.execute` on an attempt branch (`write_git=False`, so the agent has no write
  access to `.git`), merged by `integrate.py` into `<branch_prefix><goal>` only after its tests pass
  on the merged tree. The base branch and `merge_locally` are never touched.
- `ah goal status <id> [--json]` and `ah goal resume <id>` show or continue a goal. There is no
  `cancel` yet.
- Tests run on the host, so without the user-layer opt-in they are `blocked` (§7, "Host tests"): the
  baseline, node tests, integration and final verification all report `blocked`, coding nodes end
  `env_blocked` and no model is called. A per-run `ah do` approval is never reused by orchestrate or
  goal resume.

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
