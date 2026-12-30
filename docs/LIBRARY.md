# Using the core as a library

`agent_harness.core` is the part of the harness other applications import: model providers with
usage accounting, the agent loop with permissioned tools, sessions, memory, and the always-on
building blocks (inbox, timers, outbox, approvals and a worker). It has no dependencies beyond the
Python standard library (3.11+).

```bash
pip install "agent-harness @ git+https://github.com/vutl/Agent-Harness@v0.8.0"
```

Import from `agent_harness.core` only. The names listed on this page are the stable API (see
[Stability](#stability)). Module paths below it (`agent_harness.core.events`, …) and everything
outside `core` (the CLI, `serve`, `web`, the coding pipeline) may change in any release.

## Scheduled work: `EventStore` and `Worker`

An application decides *what* runs; the core decides *when*, retries failures, and records what
the user should see. Everything is kept in one SQLite file, so a restart continues where it
stopped.

```python
import threading
from agent_harness.core import EventStore, Worker

store = EventStore("data/events.db")
store.schedule("weekly-digest", "digest", {"topic": "graph neural networks"},
               every=7 * 86400, start=next_monday_9am)

def run_digest(events):                       # every ready event of one batch
    topic = events[-1].payload["topic"]
    job = start_my_job(topic)                 # the application's own work
    store.notify("outcome", "Digest started", topic)
    return job                                # stored as the events' result

stop = threading.Event()
worker = Worker(store, {"digest": run_digest})
threading.Thread(target=worker.run, args=(stop,), daemon=True).start()
...
stop.set()                                    # the worker returns within a moment
```

A runnable version is [`examples/scheduled_task.py`](../examples/scheduled_task.py).

**`EventStore(path, clock=time.time)`** is the inbox, timers, outbox and approvals in one SQLite
file (WAL mode). It is safe to share between threads and processes.

- **Inbox.**
  - `put(kind, payload=None, *, session=None, dedupe=None, at=None) -> int | None` adds an event.
    It returns None when an event with the same `dedupe` key exists already. `at` delays the event.
  - `claim(owner, lease=1800) -> list[Event]` leases the oldest ready event and every other ready
    event of its session.
  - `renew(events, lease=1800)` renews an owned batch. Renewal, `finish` and `fail` atomically
    reject the entire batch with `RuntimeError` if any claim is stale, expired, or superseded.
    Ownership includes the worker owner and attempt generation; expiry includes the exact deadline.
  - `finish(events, result="")` and `fail(events, error, retry_in=300)` close a claim. After
    `MAX_ATTEMPTS` (3) failures the event stays `failed`.
  - `events(status=None, limit=50)` and `pending_count()` let you look at the inbox.
- **Timers.**
  - `schedule(name, event_kind, payload=None, *, at=None, every=None, start=None, session=None)`
    adds or replaces timer `name`. It runs once `at` a Unix time, or `every` N seconds (at least
    60). A repeating timer first fires at `start`, or one period from now if `start` is not given.
  - `fire_due()` turns due timers into inbox events. A missed repeat fires once, not once per
    missed period.
  - `timer(name)`, `timers()`, `cancel_timer(name)` and `next_wake()` inspect and change timers.
- **Outbox.**
  - `notify(kind, title, body="", *, session=None, ref=None)` records a notice; `kind` is
    `outcome`, `approval`, `error` or `reply`.
  - `notifications(unseen=False, limit=30, mark_seen=False)`, `undelivered()` and
    `mark_delivered(ids)` read notices and track delivery to your channels.
- **Approvals.**
  - `request_approval(session, action, title, detail=None) -> id` asks the user a question.
  - `decide(id, approved, note="")` answers it once. The answer becomes an `approval` event for
    the waiting session. The decision and deduplicated inbox insert commit in one transaction.
  - `approval(id)` and `approvals(status="pending")` read approvals.

**`Event`** is one claimed inbox row: `id`, `kind`, `session`, `payload`, `attempts` and
`created`. **`MAX_ATTEMPTS`** is how many times an event is tried before it stays failed.

**`Worker(store, handlers, *, owner=None, retry_in=300, log=None, on_handled=None)`** routes
events to handlers by kind.

- `handlers` maps a kind to a **`Handler`**, a function that takes `list[Event]` and returns a
  result string or None. `handlers` may also be a function returning that map, which is read on
  every tick.
- A heartbeat renews the lease every 60 seconds during handling and completion, using a new
  SQLite connection in its own thread. It stops and joins after success or failure. A worker
  that loses ownership cannot complete or retry the batch, notify terminal failure, or call
  `on_handled`. Handler side effects must remain retryable; execution is not exactly-once.
  Stop old workers when upgrading, as older completion code does not fence stale claims.
- `tick() -> bool` fires due timers and handles one batch. A handler that raises is retried after
  `retry_in` seconds. After the last attempt the worker writes an `error` notice
  (`"<kind> gave up"`). An event kind with no handler fails the same way.
- `run(stop=None, *, max_nap=5.0, between=None)` loops until `stop` is set:
  - it sleeps until the next timer or `max_nap`, so events written by other processes are seen
    soon and an idle worker makes no calls;
  - `between()` runs before each tick, for example to poll an outside source; it may return a
    time to wake at.
- `wake.set()` wakes a sleeping worker at once, for example right after `put`.

From asyncio, run the worker in a thread (`asyncio.to_thread(worker.run, stop)`) and set the
`threading.Event` on shutdown. Handlers run in the worker's thread.

## Models: providers and usage

```python
from agent_harness.core import Ledger, Message, make_provider

provider = make_provider("anthropic", {"kind": "anthropic", "api_key_env": "ANTHROPIC_API_KEY"},
                         ledger=Ledger(), surface="my-app", project="my-app")
reply = provider.complete(model="claude-sonnet-5-5", system="Be brief.",
                          messages=[Message("user", "Hello")], role="greeter")
print(reply.text, reply.usage)
```

- **`Provider`** is the protocol: `complete(*, model, system, messages, tools=(), max_tokens=4096,
  role=None, session=None) -> Reply`. Retryable errors are retried. Every call writes one row to
  the ledger when a ledger is given.
- **`make_provider(name, config, *, root=None, **kwargs)`** builds a provider from a config table.
  The table has:
  - `kind`: `anthropic`, `openai` or `gemini`;
  - `base_url`, for an OpenAI- or Anthropic-compatible gateway;
  - the key: `api_key_env` (one name or a list), or `token_file` + `token_key`;
  - `billing`: `api`, `subscription` or `local` (the last two cost 0);
  - `cache_key` and `headers`.

  Keyword arguments go to the provider: `ledger`, `prices`, `surface`, `project`, `timeout`,
  `retries`, `transport`.
- **`AnthropicProvider`**, **`OpenAIProvider`** and **`GeminiProvider`** are the concrete classes,
  for direct construction.
- **Message types:**
  - **`Message(role, content="", tool_calls=[], tool_call_id=None, tool_name=None, is_error=False)`**,
    where `role` is `user`, `assistant` or `tool`;
  - **`ToolCall(id, name, arguments)`**;
  - **`ToolSpec(name, description, parameters)`**, where `parameters` is a JSON Schema;
  - **`Reply(text, tool_calls, usage, stop, model)`**.
- **`Usage`** counts input, output, cache-read, cache-write and reasoning tokens.
- **`ProviderError`** has `status`, `retryable` and `rate_limited`.
- **`Ledger(path=None)`** is the usage ledger, shared with the `ah` CLI by default:
  - `record(**fields)` writes a row;
  - `rows(...)` and `summary(by=("role",), ...)` read rows;
  - `spent(since=..., **filters)` totals spending for budgets.

  Costs are estimated from prices. Subscription routes cost 0, and an unknown price stays
  unknown, never 0.

## The agent loop and tools

```python
from pathlib import Path
from agent_harness.core import Agent, Budget, Context, Message, tool_set

agent = Agent(provider, "claude-sonnet-5-5", system="You edit files carefully.",
              tools=tool_set("edit"), ctx=Context(root=Path("work")), budget=Budget(max_turns=20))
result = agent.run([Message("user", "Add a README")])
print(result.stop, result.text)
```

- **`Agent(provider, model, system, tools, ctx, role=None, session=None, budget=Budget(),
  max_output=8192, on_event=None)`**:
  - `run(messages) -> Result` continues the conversation (mutating `messages`) until the model
    stops calling tools or the budget ends;
  - `on_event(kind, *args)` receives `reply`, `tool_call` and `tool_result`.
- **`Budget(max_turns=40, max_tokens=None)`** limits a run.
- **`Result`** has `text`, `messages`, `usage`, `turns`, `stop` and `pending`. `stop` is `done`,
  `max_turns`, `max_tokens` or `approval`.
- **Tools** are a dict `name -> (ToolSpec, handler)`, and a handler is
  `handler(ctx, **arguments) -> str`. Mix your own tools with the built-ins.
  - **`tool_set("read" | "edit" | "assistant" | [names])`** returns built-in tools: read, glob,
    grep, edit, write, bash, memory_read and memory_write.
  - **`describe(tools)`** lists their specs.
  - **`ToolError`** is how a handler reports a failure the model should see.
- **`Context(root, policy=DEFAULT_POLICY, approve=None, bash_timeout=120, defer=False, memory=None)`**:
  - file tools stay inside `root`;
  - `policy` maps a tool or `tool(pattern)` to `allow`, `ask` or `deny`; see
    **`DEFAULT_POLICY`** and **`decide(policy, call)`**.
  - bash runs an ordinary shell subprocess with cwd set to `root`, after policy checks, with
    secret-named environment variables scrubbed. Its timeout defaults to 120 seconds and is
    capped at 600; timeout kills the process group. This does not provide OS isolation.
    The separate Codex CLI engine retains its configured sandbox.
- **Approvals.** With `approve=None`, an `ask` call is refused. With `defer=True`, it raises
  **`ApprovalNeeded`** and the run stops with `stop="approval"`. Save the messages, ask with
  `EventStore.request_approval`, and call `run` again with the call id in `ctx.approved` or
  `ctx.denied`.

## Sessions and memory

- **`SessionStore(root)`** keeps conversations as JSON: `load(session) -> (messages, state)`,
  `save(session, messages, state=None)` and `sessions()`.
- **`compact(messages, provider, model, *, limit_tokens, keep_last=10)`** summarises older turns
  when a conversation exceeds `limit_tokens`. It keeps tool calls with their results.
- **`Memory(root, shared=False)`** holds one fact per note, with an index for the system prompt.
  `shared=True` means the project commits its memory; otherwise the folder keeps itself out of git.
  - `write(name, description, text)`, `read(name)` and `forget(name)` manage notes;
  - `index_text()` returns the index;
  - `progress(task, text=None)` reads or writes a task's progress note.

  **`MemoryError`** is raised for a bad or unknown note name, a note that is too long, or a full
  memory.

## Stability

- The stable API is the names in `agent_harness.core.__all__`, each documented above. A test
  fails if a name is exported but not documented here.
- Within 0.x:
  - a patch release never changes them;
  - a minor release may add names or keyword arguments;
  - removing or renaming a name, or changing what it does, needs a minor release and an entry
    below.
- Pin a tag (`@v0.8.0`) in applications.

### Changes

- **0.8.0.** Agents run tests and builds in the macOS sandbox. A goal can be cancelled, waits for quota, survives a
  crash without paying twice, and ends as a pull request. A changed test needs a reason. The core API only gains
  names. What to know when you upgrade:
  - A Claude executor gets one command tool, `exec`, when its tool set names `"Exec"` (the built-in set `code` does;
    a set of the same name in your config needs the entry added). A repository's config cannot grant it.
  - `ah serve` chat sessions and API roles get the tool `exec`, allowed by default. `exec = "ask"` or `"deny"` under
    `[permissions]` changes that. Without a working sandbox (Linux, for example) there is no `exec`.
  - For applications: `exec` is in the tool sets `code` and `assistant`, and runs only when the application supplies
    `Context.shell`. Without it the tool is not offered.
  - The tools `edit` and `write` refuse a file that has other hard links.
  - `ah goal cancel <id>` stops a goal and its model calls, and keeps its worktrees, branches and verified merges.
  - A runner that stops (SIGTERM, Ctrl+C) gives up its lease at once, so `ah goal resume` works without a wait.
  - An empty quota or role budget no longer ends a node: the goal is `parked`, its work so far is committed on the
    attempt branch, and the process waits up to `[supervisor] park_hold` seconds (default 1800) before it goes on.
    After that, `ah goal resume` does. Scripts that looked for `needs_human` in this case need `parked`.
  - `ah ship`, `ah merge` and `ah clean` take a goal. A `partial` goal is shipped for a person to judge, never merged.
  - The text of a pull request no longer comes from `report.md`. It names no account and no path of your machine.
  - A change to an existing test blocks a run unless the reviewer accepts it with a reason, which the pull request
    shows. `[tests] integrity = false` in your user config turns this off.
- **0.7.0.** `ah orchestrate`, `ah goal resume` and `ah serve` run tests in the macOS sandbox, as `ah do` does since
  0.6.0. Before, their tests were always `blocked`. The core API is unchanged. What to know when you upgrade:
  - No approval and no opt-in is needed, and none selects the host: only `ah do --host-tests` runs tests there.
  - On Linux their tests are still `blocked`.
  - If test processes may still run, a goal is `halted`. Release its worktree with `ah quarantine`, then run
    `ah goal resume <id>`.
  - `ah serve` commits a CI fix before it tests it. SIGTERM stops the service after the current batch.
- **0.6.1.** Fixes; the core API is unchanged.
  - A new test failure could pass as one the base branch already had. Failures are now compared by their full name, and
    only when the names add up to the test runner's totals. A run whose output does not name every failure (pytest with
    `-x`, `-qq` or `--no-summary`, for example) excuses none, so it can fail where 0.6.0 passed it. The exception is a
    script that prints its own `FAILED file::test` lines without totals: it is trusted to print all of them.
  - `ah review` without `--pr`, and `harness_review`, review the worktree they are started in. Before, they reviewed the
    main checkout.
- **0.6.0.** `ah do` and the MCP tool `harness_do` run the repository's test command in the macOS sandbox by default
  (macOS 15.4 or later, no network, no approval needed); the core API is unchanged. What to change when you upgrade:
  - `ah do --host-tests` runs the tests on the host as 0.5.0 did, with an approval for the run or your opt-in.
    `unsandboxed = true` alone no longer selects the host; it applies together with that flag.
  - On Linux, `ah do` with a test command ends `blocked` without `--host-tests`.
  - Test dependencies that the sandbox cannot read go in a bundle outside the checkout, named by `dependency_dir`.
  - `ah quarantine` lists, stops and releases runs whose processes could not be cleaned up; their worktrees stay
    locked until then.
- **0.5.0.** Security release; the core API is unchanged. One host-execution policy for every entry point
  (the repository's test command needs a per-run approval and an opt-in in your own config; Claude workers
  run without native Bash or other code-executing tools), an approval display that shows exactly what runs,
  and git hardening in worktrees (harness git pinned to the registered git directory; submodule, gitlink and
  `.gitmodules` guards).
- **0.4.0.** First stable core API. Added:
  - `Worker`;
  - `EventStore.schedule(start=...)` and `EventStore.timer(name)`;
  - the `agent_harness.core` exports.
