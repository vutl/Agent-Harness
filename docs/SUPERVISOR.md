# Supervisor: deterministic goal execution

Status: design, approved for implementation slice by slice (2026-12-22). Slices run one at a time
(§12). Nothing here is implemented yet unless a slice says so. **S1a** adds the serial coding runner.
**S1b, part A** adds cancellation. See the implementation notes before the resolved review issues.

## Guiding principle

- **Agent-Harness is general-purpose execution infrastructure.** Coding is the first and most
  mature execution backend, not the only one. Research, browser, verification, data processing,
  scheduled and human-approval backends plug into the same scheduler later (§1.1).
- **Aya (a consumer app) is the largest consumer, but AH runs standalone** through the CLI, MCP
  and the Python API. AH never imports Aya.
- **The supervisor is deterministic code, not a model.** LLMs are called only to plan (decompose a
  goal), execute nodes, review, and reason about conflicts. Code does everything else: scheduling,
  admission, budgets, merging, status changes, escalation, approval bookkeeping and cleanup.

### Source anchors

Re-checked against the source:
- `gitops.create_worktree(settings, run, base_ref)` derives `branch = <prefix><run>` and runs
  `worktree add -b` (`src/agent_harness/gitops.py:53-66`).
- `run_cli` starts each process with `start_new_session=True` (`engines.py:116`).
- `record_call(session=log_dir.name)` runs only after the call returns (`engines.py:383`, `:471`).
- `[safety] protect` does not cover config, CI or agent dirs (`defaults.toml:43`). `max_rounds=2`
  (`:59`).
- `shell_policy.WRAPPERS` (`core/shell_policy.py:47`) and `PROTECTED_WRITE` (`:68`).

### Satisfied prerequisite

The bash authorization fix is merged (`e970f0c`, `core/shell_policy.py`): CI green, 361 tests
including the red-team regressions. It is a precondition of S0a, not S0a work. Any regression in
those tests blocks every slice that widens autonomous execution.

## 0. Principles and threat model

- **Workers never spawn workers.** A node can only *propose* graph changes (subtasks, replacements,
  wider scope). The supervisor validates each proposal against scope, budget and permissions, then
  either asks the human (now) or applies it inside pre-approved limits (future `preauthorized`
  mode, §2). No proposal goes straight into the graph.
- **The task contract is backend-neutral.** A node names an execution `backend`; worktrees,
  branches and write-sets belong to the coding backend only (§1.1).
- **Threat model.** Everything a worker writes is untrusted: code, tests, reports and git state.
  The design must hold even when a worker:
  - edits files in its worktree, including tests, test configuration and `conftest.py`
  - weakens or deletes assertions to make a test pass (§6.1)
  - tries to write `.git/hooks`, `.git/config` or refs
  - returns hostile text, for example text that closes a wrapper tag and injects instructions
  - cites fake evidence
  - keeps running after its supervisor lost the lease (§1, fencing)

  This leads to five rules:
  1. Workers get no write access to `.git`.
  2. Every harness git call is hardened.
  3. Verifier commands run in an OS sandbox.
  4. Receipts are checked against SHAs the supervisor recorded itself.
  5. Every state write is fenced by the current lease token.

  Plan approval, budget extension, `needs_human` decisions and shipping are human gates. Nothing in
  a worker's output can satisfy one.
- **Governance is user-owned.** These keys are read from the user config layer only: the model
  allowlist, supervisor roles, escalation, backends, verifier entries and commands, `approve_plan`,
  fallback policy, quota reserve, test sandbox opt-outs, `git.merge`, and budgets. A repo layer
  may narrow them (intersection), never widen them. `ah orchestrate` refuses to start when
  `[models] allowed` is empty (fail-closed). `ah run` and `ah do` keep their current behaviour.
- **One-node coding graph = today's `ah do`.** The existing `execute()` is the unit of work of the
  coding backend.
- **Stdlib only, local-first.** Consumer apps import only the `core/*` pieces.
- **Built to sit on the planned P1 interfaces.**
  - Each goal phase change and node transition is one `node_events` row. The P1 lifecycle hooks
    become subscribers to that stream, so no supervisor code changes.
  - Spans use the P1 shared span/usage schema (§9).

### Modules

| Module | Location | Contents |
|---|---|---|
| `core/graph.py` | core (importable by apps) | GraphStore: goals, nodes, events, effects, baselines, spans |
| `core/quota.py` | core | Shared quota manager: account identity, usage ledger view, quota state with confidence, reservations, priority, cooldown |
| `core/slots.py` | core | Cross-process execution slots |
| `core/spans.py` | core | Span record and `contextvars` current span |
| `core/wrap.py` | core | `wrap_untrusted(text, tag, cap)`: escapes closing tags, caps length, flags instruction-shaped lines |
| `supervisor.py` | AH | Phase machine, scheduler, admission, budgets, leases, signals |
| `backends/__init__.py` | AH | Backend registry and `Backend` interface |
| `backends/coding.py` | AH | Coding backend: worktrees, `execute()`, integration (§4, §7) |
| `approval.py` | AH | `ApprovalPolicy` interface; `always` implementation |
| `decompose.py` | AH | Planner call, `validate_graph`, graph review |
| `verifiers.py` | AH | Verifier registry |
| `integrity.py` | AH | Test manifest, acceptance baseline, deterministic weakening checks |
| `integrate.py` | AH | Integration worktree, merge, verified head (used by the coding backend) |
| `stats.py` | AH | Estimates and role choice from history |

New schemas: `schemas/task_graph.json`, `node_report.json`, `node_result.json`,
`backends/coding.params.json`.
New prompts: `prompts/decompose.md`, `graph_review.md`, `node_code.md`, `node_read.md`,
`resolve.md`, `integrity_review.md`.

## 1. Persistence, identity and fencing (`core/graph.py`)

The new tables live in `state/serve.db` (WAL), created with `CREATE TABLE IF NOT EXISTS`. The
EventStore `inbox` and `claim()` are unchanged. The supervisor never consumes inbox events.

```sql
goals(id PK, spec, status, phase, graph, graph_hash, graph_version, approved_hash, approval_id,
      approval_mode, base_sha, verified_head, budget, usage, baseline, inflight_estimate,
      cancel_requested REAL, idle REAL, idle_since REAL, wake_at, created, updated,
      lease_owner, lease_token INT, lease_until)
nodes(goal, id, idx, version, kind, backend, role, spec, params, replaces, status, attempt INT,
      escalated INT, idem_key, result, checkpoint, pid, pgid, pid_start TEXT,
      lease_owner, lease_token INT, lease_until, started, ended,
      PRIMARY KEY(goal,id))
edges(goal, src, dst, kind /*dep|overlap|replaces*/, PRIMARY KEY(goal,src,dst,kind))
attempts(goal, node, n, branch, base_sha, head_sha, status, token INT, outcome, usage, started, ended,
         PRIMARY KEY(goal,node,n))
node_events(seq PK AUTOINCREMENT, goal, node, ts, kind, data)
effects(goal, node, kind, key UNIQUE, state /*started|verified|done*/, sha, fence INT, ts)
baselines(goal, node, kind /*acceptance|test_manifest*/, hash, data, created)
spans(id PK, parent, trace, goal, node, attempt, name, kind, role, model, start, end, status, attrs)
```

### Fencing

- `lease_token` is a **monotonic integer fencing token**, incremented on every goal reclaim and
  every node (re-)dispatch. It is never reused.
- Every node or goal transition, every `record_effect` and every result write runs in one
  `BEGIN IMMEDIATE` transaction that:
  - checks `WHERE lease_owner=? AND lease_token=?` plus a compare-and-set on the expected status
    (the pattern of `events._verify_claim`);
  - appends a `node_events` row.
- A write that fails this check raises `LeaseLost` and changes nothing.
- **Workers do not write state.** A worker returns artifacts; the supervisor records them. Each
  dispatch hands the attempt its token; a result, commit effect or checkpoint carrying an older
  token is rejected and logged as `stale_write`.
- **Git writes are fenced too.** The harness advances the integration branch only with
  `git update-ref <ref> <new> <expected-old>` under the integrator lock, after a token check in the
  same critical section. A stale process cannot move `harness/<goal>` even if its DB write would
  have been rejected later.

### Leases

- The supervisor holds the goal lease, renewed by a heartbeat every 60 s.
- **If a renewal fails,** the supervisor kills the process groups of all its recorded children,
  stops dispatching, and exits without writing any status. The goal's new owner reconciles.
- `ah goal resume <id>` and `ah goal cancel <id>` can claim a released or expired lease.
- On reclaim, the new owner bumps the token. For each `running` node, it checks the process start time
  before sending SIGTERM to the recorded model process group. After 5 s it sends SIGKILL if the group
  is still there. Then recovery can continue.
- **Integrator lock** = the goal lease plus `fcntl.flock` on `state/wt/<goal>/.ah-int.lock`. It is
  not a threading lock.

### Names

| Thing | Name |
|---|---|
| Goal | `g<YYYYmmdd-HHMMSS>-<4hex>` |
| Integration worktree (coding) | `state/wt/<goal>` |
| Integration branch (coding) | `harness/<goal>`, via a new `create_worktree(..., branch=)` parameter |
| Node attempt run dir | `runs/<goal>/<goal>.<node>.a<N>` |
| Attempt worktree and branch (coding) | `<goal>.<node>.a<N>`, branch `harness/<goal>.<node>.a<N>` |
| Ledger session for node calls | `<goal>.<node>.a<N>` |
| Ledger session for planner, review, integration and final calls | `<goal>.supervisor` |
| Goal cost query | `summary(session="<goal>.*")` |

`Run.new` gets a random suffix and `mkdir(exist_ok=False)` with retry. Log stamps get
`-<ms><rand3>`.

### Idempotency

- `idem_key = sha256(kind, backend, role, task, done_when, params, goal base_sha,
  sorted(resolved input content hashes))`.
- An input hash is a dependency's verified result sha or a file blob hash. `graph_version` is not
  part of the key, so a replan does not change the keys of done nodes.
- A `done` node whose key is unchanged is never re-run.

### Node status

`pending → running → verifying → merging → done`, or one of `failed | budget_stopped |
env_blocked | quota_parked | needs_human | cancelled | skipped | superseded`.

- **Terminal:** done, failed, budget_stopped, cancelled, skipped, superseded.
- `merging` exists only for backends that integrate state (coding). **A coding node is `done` only
  after its `merge:<goal>.<node>` effect is `verified`.** Read and synthesize nodes are done when
  their verification passes.
- `quota_parked` is the waiting state after quota exhaustion; the node holds a checkpoint (§3.6).
- **`replaces: <id>`.** When a resolve, fix or replacement node supersedes X, the same
  transaction rewrites every dependent's `deps` from X to the new id. Dependents of a superseded
  node therefore never wait forever or get skipped by mistake.
- `skipped` is set only when a dependency has failed for good and has no replacement.

### Goal phases

`plan → review → approve → run → integrate → final_verify → ready | partial | failed | cancelled |
needs_human`.

Each phase block is re-entrant. The approve phase reuses `goals.approval_id` and never asks for a
second approval of the same graph hash.

### Graph schema (`schemas/task_graph.json`)

```json
{"goal_summary":"str","contract":"str",
 "acceptance":["str"],
 "nodes":[{"id":"^[a-z][a-z0-9_-]{0,23}$","kind":"read|code|synthesize",
   "backend":"coding|research|…","role":"str","task":"str",
   "done_when":"str","deps":["id"],"inputs":["node:<id>|file:<repo-relative path>|url:<u>"],
   "params":{},
   "verify":["tests|scope|integrity|review|claims|command:<name>|ext:<name>"],"size":"s|m|l"}],
 "shared_files":["glob"]}
```

- `params` is backend-specific and validated by the backend's own schema. For `coding`:
  `{"write_set":["glob"]}` (`backends/coding.params.json`).
- If `backend` is omitted, it defaults from `kind`: `code → coding`, `read | synthesize →
  research`.
- Model-supplied `status`, `attempt`, `budget`, `result` and `replaces` are stripped. Budget is
  computed by the supervisor.

### 1.1 Backend registry (`backends/`)

The scheduler only talks to this interface, so adding a backend never requires rewriting it.

```python
class Backend(Protocol):
    name: str                       # "coding", "research", ...
    kinds: frozenset[str]           # node kinds it accepts
    params_schema: dict
    def resources(self, node) -> set[str]       # write resources, for overlap edges
    def quota_pools(self, node) -> list[str]    # slots/quota it needs (§3)
    def prepare(self, ctx, node) -> Workspace   # e.g. worktree; may be a no-op
    def run(self, ctx, node, ws) -> NodeResult
    def checkpoint(self, ctx, node, ws) -> Checkpoint
    def reconcile(self, ctx, node) -> Reconciled  # after crash / reclaim
    def integrate(self, ctx, node, result) -> IntegrationResult  # no-op if stateless
    def cleanup(self, ctx, node) -> None
```

| Backend | Kinds | Workspace | Integrates | Slice |
|---|---|---|---|---|
| `coding` | code, resolve, fix | git worktree per attempt | merge into `harness/<goal>` (§7) | S1 |
| `research` | read, synthesize | none (read-only main checkout) | no | S3 |
| `browser` | browse | browser profile | no | later |
| `verification` | verify | sandbox | no | later |
| `data` | transform | scratch dir | artifact handoff | later |
| `scheduled` | any, on a timer | delegates | delegates | later |
| `human_approval` | approve | none | no (waits on an approval) | later |

Only `coding` is implemented in S1. Unknown or unimplemented backends fail `validate_graph`.

## 2. Decomposition and approval (`decompose.py`, `approval.py`)

| Step | Detail |
|---|---|
| Plan graph | `run_role(settings, "planner", prompt("decompose", goal, repo_map, stats_hint, limits, backends), schema=task_graph.json)`. Codex enforces the schema with `--output-schema`. The gm fallback uses schema-in-prompt plus `extract_json`. Session `<goal>.supervisor`. |
| `validate_graph` | 1. Schema. 2. Unique ids; deps exist. 3. `backend` is registered and implemented, accepts the node's `kind`, and is allowed by the user layer; `params` match the backend schema. 4. `role ∈ allowed_roles[kind]`, intersected with the user allowlist; `named_only` roles only with `--allow-role`. 5. Coding nodes have a non-empty `write_set`; read nodes have none. 6. A `write_set` may not match `shared_files ∪ [safety].protect ∪ shell_policy.PROTECTED_WRITE` (`.agent-harness`, `.claude`, `.codex`, `.github/workflows`, …). 7. `file:` inputs must be repo-relative, resolve inside root, and not match `secret_name`, `credential_store`, protect or any `[worktree] link` entry. 8. Kahn acyclicity on the original edges. 9. **Resource overlaps:** for each pair of concurrent nodes (neither an ancestor of the other) whose `backend.resources()` overlap, add an edge from the node earlier in one fixed topological order to the later one. This cannot create a cycle. Each added edge is recorded as a deviation. 10. Re-run Kahn and the limits on the final graph: `max_nodes` 6, `max_depth` 3, `max_fanout` 4, and the goal budget's `max_subtasks` (§8.3). |
| Repair | One planner retry with the problems listed; after that, `no_plan`. |
| Graph review | `plan_review` role with `graph_review.md` and the lenses split quality, write-set safety and cost. `VERDICT_SCHEMA` / `parse_verdict`. Up to `plan_rounds` revisions. If review hits quota, the graph is saved unreviewed and never runs. |
| Estimate | Computed by `stats.py` (§9) from deterministic measures (kind, backend, write_set file count, role), not from the planner's `size`. Priors use the observed worst round until n ≥ 3. |
| Baselines | Before approval the supervisor stores the acceptance baseline (goal `contract`, `acceptance`, every node's `done_when`) and, for coding goals, the test manifest of `base_sha` (§6.1). Both hashes go into the approval. |
| Human gate | `request_approval(f"goal:{id}", "goal_plan", detail={graph_hash, baseline_hashes, estimate, budget, nodes})`. `graph_hash` is a sha256 of the canonical JSON of nodes, backends, roles, params and deps. The approval id is stored in `goals.approval_id`. The supervisor polls `store.approval(id)` (§11). |
| Bypass | `ah orchestrate --graph g.json` (CLI) skips the planner but still runs `validate_graph`, baselines and the estimate, and still needs approval. A graph from MCP or the Python API counts as agent-provided: it always goes through graph review and human approval. |

### 2.1 Approval policy (`approve_plan`)

```python
class ApprovalPolicy(Protocol):
    mode: str   # "always" | "risk_based" | "preauthorized"
    def plan(self, goal, graph, estimate, budget) -> Decision        # require_human, reasons
    def change(self, goal, approved, proposed, estimate) -> Decision # graph changes after approval
```

| Mode | Meaning | Status |
|---|---|---|
| `always` (default) | Every task graph, and every graph change listed in §8.1, needs a human approval. | Implemented (S1 CLI confirmation, S2 approvals table) |
| `risk_based` | Approval only when the graph exceeds configured scope, budget or risk thresholds (for example a write-set outside allowed dirs, an estimate over a limit, a higher-tier role, a new backend). | Implemented for write sets and the number of tasks (S2, part A). Thresholds on cost need calibrated estimates (S6: within 2× of actual). |
| `preauthorized` | Runs without a prompt inside a pre-approved workflow template (user layer: template hash, allowed backends, roles, write scopes and maximum budget), for recurring work. Any deviation from the template goes to the human. | Interface only. |

- The mode is a user-layer key; a repo layer cannot set it.
- `ah orchestrate` refuses a value it does not know, `preauthorized` included (fail-closed), rather than silently
  treating it as `always`.
- **S1 approval.** S1 has no approvals-table flow yet. For a CLI `--graph` file, `always` is
  satisfied by an interactive confirmation that shows the graph hash, baseline hashes, estimate
  and budget, or by `--approve <graph_hash>` matching the computed hash. The confirmation is stored
  as the goal's approval record. S2 moves this onto `request_approval`.

**No recursion.**
- `harness_goal` is in no role's `mcp` list.
- Codex disables project MCP unless a role lists it.
- Replans: at most 2 per goal and 1 per subtree.
- `max_nodes_total` = 12 counts superseded, resolve, fix and replacement nodes.

## 3. Roles, models, quota and admission

### 3.1 Allowlist

- `[models] allowed` lives in the user config.
- `run_role` raises `ConfigError` before dispatch, and again on every fallback hop, when
  `config["model"]` is not listed.

### 3.2 Roles per kind (user layer)

```toml
[supervisor.roles]
read = ["scout", "researcher"]
code = ["coder", "executor"]
synthesize = ["researcher"]
review = ["reviewer"]
resolve = ["executor"]
named_only = ["coder_sonnet", "reviewer_sonnet"]

[supervisor.escalate]   # quality path, one step, never to *_gm
coder = "executor"
scout = "researcher"
```

**Selection.**
1. The planner's role, if allowed for the kind.
2. Otherwise the first role for the kind.
3. Stats override (S6): start at the escalated role when the cheap role's first-pass verify rate
   in the `(kind, files bucket)` is below 0.5 with n ≥ 5.

**Escalation.** At most one per node, and at most `max_escalations` per goal (§8.3). It triggers
when:
- verification failed after the node's rounds,
- scope grew (files outside `write_set`, or diff lines more than 3× the bucket), or
- the node reported `confidence: low` **and** verification failed or was skipped.

Low confidence with passing verification is only recorded. Escalation continues on the node's
existing attempt branch (`resume_worktree`), with `review_fix` feedback. It does not start from
scratch. After that, the node goes to `needs_human`.

### 3.3 Execution slots vs usage quota

Two different resources, tracked separately. A free slot never implies remaining quota.

| Resource | What it limits | Source | Module |
|---|---|---|---|
| Execution slots | How many workers run at the same time | Local slot table | `core/slots.py` |
| Usage quota | How much use remains in the provider's window (5 h / 7 d) | Provider reports, AH ledger, gateway usage | `core/quota.py` |

**Concurrency policy (start).**
- At most **one background coding job per account** (`max_inflight_background = 1`). Raising it
  is a later, data-driven change.
- `max_parallel` per goal defaults to **1** (§3.8).

**Interactive reserve.** `interactive_reserve` (default `0.3`) is a configurable user-layer policy
value, not a constant:
- On usage quota: background admission keeps projected window use at or below
  `(1 − interactive_reserve) × cap` when a cap is known (§3.7).
- On slots: background holders get `limit − reserve_interactive_slots` (default 1 on the `codex`
  pool); interactive holders get all of it.

**Priority.** When the scheduler admits new work, interactive requests (Aya chat) go ahead of
waiting background requests. Running workers are never interrupted or preempted to make room.

### 3.4 Shared quota accounting (`core/quota.py`)

Aya and the supervisor draw on the same accounts, so they share one quota manager: usage ledger,
reservations, priority and cooldown.

- **Two call paths, one account identity.** Aya calls `cx/*` models through a gateway (9router);
  AH calls the Codex CLI directly from its own Codex homes. When both paths use the same upstream
  account, the quota manager must charge both to the same **account key**:
  - each AH Codex home maps to a stable local account key (derived from the provider account id,
    never stored in results or PR bodies);
  - each gateway connection maps to an account key through a user-layer mapping, or through
    account information the gateway reports per request when it does;
  - a gateway call whose account cannot be determined is charged to the shared `codex` pool with
    `account = unknown`, which lowers per-account confidence to `estimated`.
- **Quota state carries its confidence.** Each `(account, window)` holds
  `{used, remaining, confidence, source, as_of, reset_at}` with
  `confidence ∈ reported | estimated | unknown`:
  - `reported`: the provider returned the figure (for example rate-limit reset data); still a
    snapshot with `as_of`.
  - `estimated`: derived from the AH ledger plus whatever gateway usage was readable.
  - `unknown`: no reliable source.
  
  Remaining quota is never recorded as exact when the provider does not report it reliably.
  Admission treats `estimated` conservatively and `unknown` as "serial only" (§3.7).
- **Cooldown** stays per account (`accounts.json`), set only by real rate limits, never by budget
  hits (§3.5).

### 3.5 Quota exceptions (S0a)

- `QuotaExhausted` gains `cause` (`rate_limit | gateway`) and `reset_at`:
  - rate limit: the parsed reset time
  - gateway: a backoff ladder from 30 s to 600 s
- New `BudgetExhausted(scope, period_end)` for role- or model-scoped budget hits:
  - It never cools the account (fixes `engines.py:365-369`).
  - `run_role` does not convert it into a fallback unless that budget sets `fallback = true`.
- Park `wake_at = max(now + 60 s, reset_at or period_end)`. The node cannot spin.

### 3.6 Quota exhaustion in a node: checkpoint, then fallback policy

When a node hits `QuotaExhausted` after its allowed account failover:

1. **Checkpoint.** The backend saves a checkpoint, recorded as an effect
   `checkpoint:<goal>.<node>.a<N>` with the current fencing token. For coding: worktree path,
   branch and head sha (uncommitted work is committed by the harness as a checkpoint commit), the
   diff against `base_sha`, the last test results, and the remaining work from the node's last
   report or round summary.
2. **Fallback policy.** User layer, per node kind:

   ```toml
   [supervisor.fallback]
   read = "route"      # read, review, plan roles follow their fallback chain
   code = "route"      # default (owner decision 2026-12-22): routing is automatic
   ```

   - `route` (default for every kind): continue from the checkpoint along the role's configured
     fallback chain (other Codex account, then the `*_gm` Gemini role, then the `*_sonnet` Claude
     role). Every switch is recorded in the node result (`limitations`, model per round) and in the
     S1 metrics, so benchmark comparisons can exclude or annotate mixed-model runs.
   - `park` (opt-in, e.g. for benchmark runs): `quota_parked`, `wake_at` from §3.5, then resume from
     the checkpoint on the same attempt branch with the same role.
3. **Safety condition for claude-engine edit roles on code nodes.** `coder_gm` / `executor_gm` run
   `claude -p --permission-mode dontAsk` with no OS sandbox, i.e. outside `shell_policy`. Since the
   hotfix a Claude worker has no `Bash` tool at all (`Bash` entries in a tool set are dropped, and
   `--restricted --strict-mcp-config --tools <file tools>` apply), so it edits files but runs no command;
   reviewers get the diff from the harness. Therefore:
   - the fallback policy is read from the user layer only; a repo layer cannot set it;
   - the preferred target is an `engine="api"` role through `[providers.9router]`, which applies
     `tools.decide` / `shell_policy`;
   - when the target is a claude-engine edit role, the supervisor warns at start-up and lists the
     unsandboxed fallback in the goal report's `limitations`.
4. **Start-up check.** The supervisor still refuses any claude-engine role listed directly in
   `[supervisor.roles]` whose tool set contains interpreter or wrapper Bash patterns (matched
   against `shell_policy.WRAPPERS`, `python*`, `node`, `sh`, `env`).
5. **Unchanged:** the existing `ah do` / `ah run` Gemini fallback chains.

### 3.7 Window admission (before each node dispatch)

- **No global 5 h / 7 d cap yet.** `[quota.accounts.<key>] window_5h_tokens` and
  `window_7d_tokens` exist but stay unset until S1/S2 ledger data exists.
- **Usage source:** `core/quota.py` (§3.4): AH ledger per account for the last 5 h and 7 d, plus
  gateway per-account usage, read-only, when readable.
- **Rule:** dispatch only if projected usage, including the node estimate, stays at or below
  `(1 − interactive_reserve) × cap`.
- **If the cap is unset or the quota state is `unknown`,** the goal runs serially (as `ah do` does
  today) and status shows "interactive reserve unverified".
- Per-goal execution budgets (§8.3) apply regardless: serial execution limits concurrency, not
  total spend.

### 3.8 Slots (`core/slots.py`)

Slots live in `user_state_dir/slots.db`:

```
slots(resource, holder, pid, pgid, host, priority, acquired, lease_until)
```

Resources are keyed by upstream quota pool, not by gateway:

| Resource | Limit | Who takes it |
|---|---|---|
| `codex:<account>` | `max_inflight_background` 1 for background; interactive may use the rest | Direct AH Codex calls, together with one `codex` unit |
| `codex` (pool) | sum of per-account limits | Direct AH Codex calls, and Aya's gateway `cx/*` calls (with `interactive=True` for chat). Without account information from the gateway, Aya takes one pool unit only. |
| `antigravity` | 2 | `ag/*` models; interactive chat never blocks on it |
| `claude` | 1 | Claude engine |
| `tests:<project>` | 1 | Every test run of a project (§4) |

- **Liveness:** a holder counts while `lease_until > now` and the recorded CLI child pid (not the
  supervisor pid) is alive on this host.
- **A busy slot means wait, not quota.** `acquire(wait=True, timeout)` backs off without holding
  anything; interactive waiters are served first. `pick_account` returns the first account with a
  free slot and admissible quota, or waits. It raises `QuotaExhausted` only when every account is
  cooling down or over budget, so a busy slot never triggers a `*_gm` fallback.
- `run_codex` holds its slots around the subprocess, renews them by heartbeat, and releases them in
  `finally`.

**Parallelism.**
- `max_parallel` defaults to 1. Values above 1 are opt-in per run (`--max-parallel`) or per
  project, after S1/S2 cost data. The estimate is printed first.
- `max_parallel` is forced to 1 when `[worktree] link` is non-empty, unless
  `[supervisor] parallel_links_safe = true` (§4).
- A goal counts as one `max_jobs` job. Parallelism inside a goal is governed by slots.

## 4. Coding backend: worker execution

Everything in this section is specific to `backends/coding.py`.

### `execute()` refactor (S0b)

```python
execute(settings, *, run, task, plan, executor, max_rounds, base_ref="HEAD", branch=None,
        resume_worktree=None, write_git=False, write_set=None, verifiers=None,
        on_child=None, token_cap=None) -> ExecOutcome
```

| Parameter | Effect |
|---|---|
| `write_git=False` | Drops `add_dirs=[root/.git]`. Supervisor node runs never get write access to `.git`, because the harness stages and commits. `pipeline()` passes `True` and keeps today's behaviour. |
| `on_child(pid, pgid)` | Records the CLI child in the node row and the slot row. |
| `token_cap` | Codex runs with `--json`; `run_cli` gains a streaming mode that parses `turn.completed` usage line by line. When the cap is exceeded it runs `killpg` and returns `budget_stopped`. |

`ExecOutcome` holds: worktree, branch, base_sha, head_sha, rounds, tests, findings, status, usage.
`pipeline()` maps it back to today's status strings, so the CLI and MCP keep working.

### Node kinds

| Kind | Backend | Where | How |
|---|---|---|---|
| `code` | coding | worktree `<goal>.<node>.a<N>` from the integration SHA recorded at dispatch (`goals.verified_head`, never the live integration HEAD) | `execute(...)`. The plan is `prompt("node_code", task, done_when, write_set, contract, wrapped inputs)`. `make_plan` runs only for size `l`. `max_rounds = [supervisor] node_rounds` (default 1, so at most 2 executor rounds). No separate supervisor fix loop. Final message: `--output-schema node_report.json`. |
| `resolve`, `fix` | coding | own attempt worktree | See §7. |
| `read` | research (S3) | main checkout, read-only sandbox | `run_role(role, prompt("node_read"), cwd=root, log_dir=runs/<goal>/<goal>.<node>.a<N>, schema=node_report.json)`. Writes `output.md` plus the report. |
| `synthesize` | research (S3) | no workspace | Inputs are the wrapped, compact structured results of its deps: accepted claims, summaries, refs. Never transcripts. |

**Dependency base.** A coding node is dispatched only when all its deps are `done`, which for
coding deps means their merges are verified. Its `base_sha` is the `verified_head` at dispatch;
the supervisor asserts that every dep's `merge:` effect sha is an ancestor of `base_sha` before
creating the worktree.

### Re-dispatch and reconciliation (`Backend.reconcile`)

Re-dispatch happens on resume, wake, escalation and `ah goal retry`. Git is checked first, receipts
second:
- **The attempt branch exists:**
  - Read its head and commits, and `status --porcelain` for uncommitted work.
  - Resume it (`resume_worktree`, same attempt, new token) when it is the escalation or wake path
    and it is clean or committable, or a checkpoint exists.
  - Otherwise discard it: `worktree remove --force` plus `effects(discard:<attempt>)`. Then start
    attempt N+1.
- Each round commit is written as an effect `commit:<goal>.<node>.a<N>.r<k>` with its sha and
  fencing token.
- **Finished but unrecorded:** if the attempt branch has a head commit and a valid
  `node_report.json` in the run dir but the node row is still `running`, the supervisor rebuilds
  `node_result` from the artifacts and the recorded commit sha and continues at `verifying`. It
  does not re-run the model.

### Hardened git

All harness git calls run with:
- `-c core.hooksPath=/dev/null -c core.fsmonitor=false`
- `GIT_CONFIG_NOSYSTEM=1`
- `--no-verify` on commit and merge

Before and after each node, `.git/config`, `.git/hooks` and `refs/heads/main` are hashed. Any
change fails the node and the goal goes to `needs_human`.

### Linked runtime inputs

`[worktree] link` entries such as `data`, `backend/.env` and `node_modules` are reachable from
every worktree. To protect them:
- Verifier commands run in the OS sandbox (§6), where link targets are read-only.
- A per-project `tests:<project>` slot (limit 1) serialises every test run.

## 5. Structured results

### `node_report.json` (written by the model)

An invalid report becomes the blocking finding "invalid node report".

```json
{"summary":"str<=2000","confidence":"high|medium|low",
 "claims":[{"text":"str","quote":"str","evidence":["file:<path>:<line>|node:<id>|url:<u>"]}],
 "deviations":["str"],"open_questions":["str"],
 "proposed_changes":[{"op":"add_node|widen_scope|replace_node","task":"str","why":"str",
                      "backend":"str","params":{}}],
 "needs":"none|human|bigger_model|env"}
```

`proposed_changes` are proposals only (§8.1). A worker never creates nodes.

### `node_result.json` (built by the supervisor)

The harness measures every field here. The model supplies none of them.

```json
{"node":"id","attempt":1,"backend":"coding","role":"coder","model":"<model id>",
 "status":"ok|failed|budget_stopped|env_blocked|needs_human|quota_parked|cancelled",
 "report":{},
 "artifacts":{"branch":"…","base_sha":"…","head_sha":"…","files":[],"diffstat":{},"outputs":[]},
 "checkpoint":null,
 "tests":{"outcome":"passed|failed|blocked|not_configured|skipped","cmd":"…",
          "new_failures":[],"baseline_failures":0,"log":"<run-relative path>"},
 "integrity":{"flags":[{"kind":"assert_weakened","file":"…","test":"…"}],"reviewed":false},
 "verification":{"status":"passed|failed|blocked|unverified|skipped","by":[]},
 "cost":{"calls":4,"executor_rounds":2,"tokens_in":0,"tokens_out":0,"tokens_cached":0,
         "tokens_quota":0,"tokens_total":0,"list_usd":0.0,
         "cost_kind":"<copied from ledger rows>","seconds":0},
 "rejected":[{"reason":"claim_number_not_in_quote","count":1}],
 "limitations":["…"]}
```

- `cost` is copied from the `CallResult.usage` / ledger rows.
- `tokens_quota` = uncached input + output + reasoning + `cache_weight` × cache_read. Default
  `cache_weight` = 0.1.
- Results never contain account names or keys. These are visible only in local `ah usage` output.

### Test outcomes

The test outcome enum is exactly `passed | failed | blocked | not_configured | skipped`.

| Outcome | Meaning | Effect |
|---|---|---|
| `passed` | Ran; no new failures against the base baseline | Counts as test evidence |
| `failed` | Ran; new failures | Fix round inside `execute`, then escalation |
| `blocked` | Could not run because of the environment or permissions (sandbox refusal, env pattern, missing service) | Node `env_blocked`, no fix round, notify. **Never treated as passed.** |
| `not_configured` | The project has no test command | No test evidence; recorded in `limitations` |
| `skipped` | Deliberately not run (policy or budget) | No test evidence; recorded in `limitations` |

A goal can be `ready` only if its final-verify tests are `passed`; otherwise it ends `partial`
with the reason.

## 6. Verifiers (`verifiers.py`)

The interface is `Verifier.check(ctx, node, result) -> Check(status, findings, evidence)`, with a
registry.

| Name | Kinds | Behaviour |
|---|---|---|
| `schema` | all | Always on. |
| `scope` | code | Changed files ⊆ `write_set`. None match `protect ∪ PROTECTED_WRITE ∪ shared_files`. `unsafe_changes` is clean. |
| `integrity` | code, integration | Deterministic test-integrity check (§6.1). Flags go to `integrity_review`. |
| `tests` | code, integration | `run_tests` plus `judge_tests` against the base baseline, producing a §5 test outcome. Runs in the OS sandbox: macOS `sandbox-exec` profile through subprocess; writable worktree and tmp; link targets read-only; network off. Holds `tests:<project>`. `blocked` when failures match `[tests] env_patterns` and not the base, or when the sandbox refuses an operation. |
| `review` | code, integration | `reviewer` with `VERDICT_SCHEMA`; inputs wrapped. |
| `claims` | read, synthesize | Strict: every claim has a `quote`; every number in the claim text appears in its quote (number-in-quote rule); `file:` refs are repo-relative, not secret or link paths, exist, and the line is in range with the quote within ±3 lines; `node:` refs cite claims *accepted* in done deps. A claim with only `url:` or other unresolvable evidence is `unverified`, never `passed`. Rejections are counted by reason. Quotes from forbidden paths are never copied. |
| `command:<name>` | any | User-layer command, timeout, sandboxed like `tests`. |
| `ext:<name>` | any | `module:function` from the user layer only, loaded with importlib. A consumer app can register its own evidence verifier this way; AH never imports the app. |

- **Defaults:** code = schema, scope, integrity, tests, review. Read = schema, claims. Synthesize
  = schema, claims, review.
- Verification also runs on the integration result (§7). Extra problems a verifier finds are
  tagged `found_in_verify`.

**Tests outside the sandbox.** Only a foreground `ah do --host-tests` can use a per-run approval or the
user-layer opt-in `[projects."<id>".tests] unsandboxed = true`. The supervisor, goal resume, `ah serve`
and MCP jobs use `testbox.run` through `pipeline._run_test_command` for configured tests. The goal baseline,
node tests, integration and final verification report `blocked` without a working sandbox. The preflight
still runs with `[tests] baseline = false` and ends a coding node `env_blocked` before any model call.
A quarantine halts the goal. Inspect and release the record with `ah quarantine`, then run
`ah goal resume <id>`. Resume counts the model calls of an attempt it discards, but not one that its last owner
is still waiting for. The service sandboxes CI fix and ship tests and denies interpreters, script runners
and test runners in chat sessions. The user-layer key is the
absolute path of the main checkout (`ah doctor` prints it). The tty / typed-id confirmation of `ah do`'s
approval is same-user trust, not proof that a human approved (a process running as you can always reach the
approval store, and the tty check cannot tell a person from a program that owns your terminal): against an
agent that has a shell as you, the boundary is the
coordinator's own permission prompts, and deny rules there are defence in depth. This is a stop-gap and not a
sandbox; S3 is the fix. The repository's config can only narrow what the user layer allows (an allowlist: it
cannot set `[git] merge`, `[prices]`, `[mcp]`, budgets or permissions), and a supervisor worker is a plain
`claude -p`/`codex exec` that inherits none of the coordinator's plugins or MCP servers (`--restricted
--strict-mcp-config`, DESIGN "Claude workers").

**Long term: a controlled test runner.** Some test suites need `npm install`, a local HTTP server,
Chromium, a database or network. The sandbox profile cannot express these safely. A later slice
should add a controlled runner (for example a container or VM with declared services, an egress
allowlist and read-only link targets) exposed as a `verification` backend. Out of scope until then.

### 6.1 Test integrity (`integrity.py`)

Motivating incident: a coder agent changed an existing assertion so a failing test passed, which
removed the test's meaning. Editing tests is allowed; weakening them silently is not.

**Baselines (stored before execution, `baselines` table, hashed into the approval).**
- *Acceptance baseline:* goal `contract`, `acceptance`, each node's `done_when`.
- *Test manifest* of `base_sha`: test files and collected test ids (collection runs in the
  sandbox), assertion count per test function (AST), skip/xfail/only markers, mocks/patches per
  test, and hashes of test configuration (`pytest.ini`, `pyproject.toml` test sections,
  `conftest.py`, `setup.cfg`, `tox.ini`, `package.json` test scripts, jest/vitest configs, CI
  workflow files).

**Deterministic flags on every coding diff and on the integration result.**

| Flag | Detected when |
|---|---|
| `test_deleted` | A test file or test function in the manifest is removed or renamed away |
| `assert_removed` | Assertion count of an existing test drops |
| `assert_weakened` | An existing assertion's expected value, comparator or tolerance changes, or it becomes trivially true (`assert True`, `assert x or True`, broad `except`) |
| `skip_added` | A skip, xfail, `.only`, `-k`/`--deselect` or conditional skip is added to existing tests |
| `mock_added` | A new mock or patch in an existing test replaces the unit under test |
| `config_relaxed` | Test configuration changes so failures are ignored or tests are not collected (`testpaths`, `addopts`, `--continue-on-collection-errors`, `\|\| true`, `continue-on-error`, coverage thresholds) |
| `collected_drop` | Collected test count falls below the manifest without an approved reason |
| `acceptance_changed` | Acceptance criteria differ from the baseline, in particular after a failure. Criteria are supervisor-held; changing them needs a new human approval. |

**Handling.** Any flag makes `integrity` fail until a dedicated reviewer check
(`integrity_review.md`, wrapped diff plus the flag list) accepts each flagged change with a stated
reason (for example "test asserted the old buggy behaviour, now asserts the spec"). The reason is
stored in `node_result.integrity`. A rejected or unanswered flag is a blocking finding; after the
node's rounds it goes to `needs_human`. Until the reviewer lens lands (S3), any flag sends the node
straight to `needs_human`.

## 7. Integration (`integrate.py`, coding backend)

Per-worktree tests are a pre-check only. The candidate merged state is what gets verified.

1. **At goal start:** `create_worktree(settings, goal, base_ref=base, branch="harness/<goal>")`.
   Set `verified_head = base_sha`.
2. **Integrator start-up recovery** (under the integrator lock): if `MERGE_HEAD` exists, or the
   worktree is dirty, or `HEAD != verified_head`:
   - `git merge --abort` (ignore failure), then
   - `git reset --hard <verified_head>`.

   This is the only reset, and it only drops commits that were never verified. No child ever
   branched from those commits, because children branch only from `verified_head`.
3. **Merging a verified coding node:**
   1. **Receipt check.** If `effects[merge:<goal>.<node>]` is `verified`, its sha is an ancestor of
      HEAD, and it equals the recorded value, this step is a no-op. If the effect is `started` and
      HEAD already contains the child's `head_sha` with a commit whose sha matches the recorded
      merge, the merge happened before a crash: write `verified` and continue.
   2. `effects(state=started)`, then `git merge --no-ff --no-commit <child head_sha>`. The
      supervisor-recorded sha is used, not the branch ref.
   3. **Conflicts** (`diff --name-only --diff-filter=U`): `merge --abort`, then create a `resolve`
      node. Role `executor`; base `verified_head`; inputs: the child diff, the conflicting files,
      and both intents (wrapped); `replaces` = the original. At most 1 per node; after that
      `needs_human`.
   4. **Clean merge:** run `unsafe_changes`, `local_paths_at_risk` and `integrity`, then run the
      `tests` verifier on the uncommitted merged tree, i.e. on the combined changes.
   5. **Tests pass:** commit (`--no-verify`), advance `harness/<goal>` with a fenced `update-ref`,
      set `verified_head` and `effects(state=verified, sha)` in one transaction, then mark the node
      `done`.
   6. **Tests fail:** `merge --abort`. History is never rewritten. Create a `fix` node with
      `replaces` = the original. It starts from a fresh worktree where the child is merged into the
      current `verified_head`, with the integration failures as feedback. At most 1 per node.
4. **Rollback.** Not needed in normal operation. If a human ever asks for one, use
   `git revert -m 1`, never reset.
5. **Final verify** (when every node is terminal):
   - Full sandboxed tests on `harness/<goal>`, plus `integrity` of `base..harness/<goal>` against
     the baseline manifest.
   - A full reviewer pass of `base..harness/<goal>` only if a resolve or fix node ran, or more than
     one child touched overlapping directories. Otherwise a diff-only `review_fix` pass.
   - Result: `ready` (final tests `passed`), `partial` (with a coverage map and limitations), or
     `needs_human`.
6. **Shipping, by policy only.**
   - `ah merge <goal>` → `merge_locally("harness/<goal>")`, with its existing guards, plus a check
     that main still equals the recorded `base_sha` or a descendant of it.
   - `ah ship <goal>` → the existing PR, CI and verdict path. Auto-merge only when
     `git.merge="auto"` in the user layer.
   - The PR body comes from a sanitised template: goal summary, node list with status, test
     summary, verdict. It never contains account names, absolute or home paths, log paths, costs or
     quotes. The full report stays local.
   - The supervisor never calls `merge_locally`.

## 8. Failure handling

| Class | Detected by | Action |
|---|---|---|
| Transient CLI error | `ok=False`, not rate-limited | Next account; counts toward the attempt (max 3). |
| Busy slot | slot acquire | Wait with backoff. Not a failure; no fallback. |
| Quota (rate limit / gateway) | `QuotaExhausted` after account failover | Checkpoint, then the fallback policy (§3.6): default `route` along the role's fallback chain; opt-in `park` sets `quota_parked` with `wake_at`, worktree kept. Other nodes continue. If nothing can run, the goal parks with `goals.wake_at` and `EventStore.schedule("goal.wake")`. |
| Role or model budget | `BudgetExhausted` | Park until `period_end`. No `*_gm` fallback unless the budget sets `fallback = true`. |
| Goal execution budget | admission, ledger check, wall clock, or in-call token stream | The node becomes `budget_stopped` or is not dispatched. The goal goes to `needs_human(budget)`. `ah goal extend` requests a new human approval and resumes. |
| Env-blocked | test outcome `blocked` | `env_blocked`, no fix round, notify. Never counted as passed. |
| Wrong output | verifier | Remaining `node_rounds` inside `execute`, then one escalation on the same branch, then `needs_human`. |
| Test weakening | `integrity` | `integrity_review`; unaccepted flags block; then `needs_human`. |
| Scope growth / `proposed_changes` | `scope` / report | Validated and shown to the human (§8.1). |
| Merge conflict / integration test failure | §7 | Resolve node or fix node (each counts in `max_nodes_total`), then `needs_human`. |
| Dependency failed for good | scheduler | Dependents → `skipped`; goal → `partial`. |
| Stale worker / lost lease | fencing token | Stop the active call or test. Fencing rejects state writes. |
| Cancel | `ah goal cancel` | Save the request, stop work, drop the in-progress merge and record cancellation. |
| Crash | lease expiry | `ah goal resume` claims first, stops matching stale model groups, then runs recovery. |

### 8.1 Graph changes after approval

Worker proposals (`proposed_changes`) and supervisor-detected scope growth go through one path:

1. **Validate** deterministically: `validate_graph` on the resulting graph (overlap and cycle checks
   against the frozen set: done **plus** running, verifying and merging nodes), backend and role
   permissions, protected paths, and the remaining goal budget (§8.3).
2. **Decide** with `ApprovalPolicy.change()`:
   - `always` (now): a `goal_replan` approval to the human, with the validation result.
   - `preauthorized` (future): applied without a prompt only if inside the template's limits.
3. **Replan** after approval: the planner gets the goal, the frozen nodes and the failing node's
   findings, all wrapped. It returns replacement nodes with `replaces`. They go through
   `validate_graph` and graph review. Bumps `graph_version` and `approved_hash`.

Under `always`, any graph change after approval needs a new human approval before dispatch when it:
- adds nodes other than the bounded resolve and fix nodes,
- widens a write_set or other backend resource set,
- adds a backend,
- moves a node to a higher-tier role, or
- pushes the estimate above approved × 1.2.

Before every dispatch the supervisor checks that the node is in `approved_hash`, or is a resolve or
fix node inside the approved budget.

### 8.2 Crash-injection tests

Each test kills or stalls the process at a named point (test hook `AH_CRASH_AT=<point>`), then runs
`ah goal resume` and checks the result.

| Failure window | Injection point | Expected behaviour |
|---|---|---|
| Worker dies mid-edit | kill the executor pgid during a round | Worktree kept; checkpoint recorded; resume continues the same attempt or starts N+1 per §4; no partial state on `harness/<goal>` |
| Worker finished, DB not written | after the round commit and `node_report.json`, before the node row update | Reconcile finds the attempt head sha and report; `node_result` rebuilt from artifacts; no model re-run |
| Artifact created, effect not recorded | after a commit, before `effects(commit:…)` | Commit adopted from git with the current token; no duplicate commit |
| Merge started, not committed | after `merge --no-commit` (MERGE_HEAD present) | Integrator recovery aborts and resets to `verified_head`; merge retried once |
| Merge committed, status not updated | after the merge commit, before `effects(verified)` | Receipt check detects the merge from HEAD ancestry and the recorded sha; writes `verified`; node `done`; no second merge |
| Lease expired while the process still runs | stall the heartbeat past `lease_until`, then reclaim from a second process | New owner bumps the token; the stale process's commit, effect and status writes are rejected (`LeaseLost` / `stale_write`); its `update-ref` fails the expected-old check; stale pgid killed |
| Supervisor restart | kill the supervisor between nodes and mid-phase | Resume from the persisted graph and phase; done nodes with unchanged `idem_key` not re-run; same approval reused |
| Quota exhausted mid-task | inject `QuotaExhausted(rate_limit, reset_at)` during a round | Checkpoint saved; node `quota_parked` with `wake_at ≥ now + 60 s`; no spin; on wake, resumes from the checkpoint; with `code="park"` no `*_gm` call; with `code="route"` the next role resumes from the checkpoint |
| Crash mid-cleanup | kill during §10 steps | Cleanup retryable; link targets intact; receipt written last |

### 8.3 Goal execution budget (from S1)

Every goal has a bounded execution budget, independent of quota windows. Serial execution limits
concurrency, not total spend. Defaults are user-layer values, overridable per goal (CLI or
approval), and enforced by the scheduler:

| Budget | Default | Notes |
|---|---|---|
| `max_subtasks` | 6 planned, 12 total (`max_nodes_total`) | Total counts superseded, resolve, fix and replacement nodes |
| `max_model_calls` (per role) | planner 4, plan_review 4, executor/coder 8, reviewer 8 | Each logical call charged once, retries included |
| `max_executor_rounds` | 6 | Across all nodes |
| `max_review_rounds` | 2 per node, 6 per goal | Code review rounds, plan review revisions counted separately by `plan_rounds` |
| `max_escalations` | 1 per node, 2 per goal | |
| `max_wall_time` | 3 h | Excludes time between release or lease expiry and the next claim |
| `max_tokens` | config, or estimate × 1.5 | `tokens_quota` units; enforced only when measurable (Codex `--json` usage). Otherwise recorded as "unmeasured" in `limitations`. |

A node that always fails stops at a budget limit. Defaults are recalibrated from S1/S2 data.

## 9. Spans, budget accounting and stats

### Spans (`core/spans.py`)

- `Span(id, parent, trace, name, kind=goal|node|call|verify|merge, backend, role, model, start,
  end, status, attrs{tokens_in, tokens_out, tokens_cached, tokens_quota, tokens_total, list_usd,
  calls, rounds, files, diff_lines, verdict, escalated, env_blocked, integrity_flags})`.
- The current span is held in a `ContextVar`.
- **Ledger migration (S6):** nullable `span` and `trace` columns, allowed in `record()`.
- **Kill handling:** a placeholder `started` row is written before each call. On reconcile, a
  killed call becomes `outcome=killed` with `cost_kind="unknown"` and estimated tokens.
- **Until S6,** goal cost is `summary(session="<goal>.*")` (§1 names).

### Budget accounting

- Units: the §8.3 budget plus `list_usd`, which is shown only as a "list estimate". Subscription
  billing makes real USD 0.
- **Reservation** for integration tests, final review and the in-call overshoot term
  `max_parallel × p80(executor round)`. Until n ≥ 3, the observed worst round is used.
- **Admission rule:** `remaining − reservation − Σ inflight_estimate ≥ estimate(node)`, together
  with window admission (§3.7).
- Anything skipped or capped goes into `limitations`.

### `stats.py`

Window 60 days. Grouped by `(kind, backend, role, files bucket)`:
- median and p80 of tokens_quota, seconds and calls → plan estimate and node token cap
  = min(p80 × 1.5, cap)
- first-pass verify rate, mean rounds, escalation rate → start role
- failure rate by size → a 5-line `stats_hint` for the planner
- conflict and env_blocked paths → a hint to serialise those paths

### S1 metrics

S1 acceptance keeps the initial target **total tokens ≤ 1.3× the same work done as two sequential
`ah do` runs**, but token overhead is not the only criterion. Each S1 evaluation run records:

| Metric | Source |
|---|---|
| Input, output and cached tokens; `tokens_quota` | ledger rows for `<goal>.*` |
| Wall-clock time (goal and per node) | spans / node rows |
| Model calls by role | ledger |
| Task success | goal acceptance tests pass on `harness/<goal>` |
| Human interventions | approvals and `needs_human` events |
| Review findings (blocking / non-blocking), integrity flags | verifier results |
| Recovery correctness | crash-injection suite (§8.2) all pass |

## 10. Cleanup

- **Order is receipt-last:**
  1. Backend cleanup; for coding, `git worktree remove` (never forced on unmerged work; never
     `rm -rf` on resolved symlinks; link targets untouched)
  2. `worktree prune`
  3. delete branches
  4. trim run dirs (keep `result.json`, `report.md`, checkpoints of kept attempts, spans)
  5. `effects(cleanup:<goal>)`
- **Child worktree:** removed after its merge receipt is `verified`.
  `unsaved_work(..., merged_into="harness/<goal>")` does not report it as unmerged.
- **Failed, `needs_human`, `budget_stopped` and `quota_parked` attempts** are kept for
  `retain_days` (7), or while the goal can still resume.
- **Child branches** are deleted once the goal is terminal and `harness/<goal>` has been merged,
  shipped or abandoned past retention. The integration branch is kept while a PR exists.
- **Sweeps** run at `ah orchestrate` and `ah goal resume` start, and via
  `ah clean --goals [--force]`.

## 11. Surfaces and the resume driver

### CLI

- `ah orchestrate "<goal>" [--graph] [--approve <graph_hash>] [--dry-run] [--max-parallel N]
  [--budget-tokens/--budget-calls/--budget-time] [--allow-role R]`
- `ah goal status <id> [--json]`
- `ah goal resume|cancel|extend|retry <node> [--role]|skip <node>`
- `ah merge <goal>`, `ah ship <goal>`
- `ah clean --goals`

`--approve-plan` is not a CLI flag: the approval mode is user-layer governance (§2.1).

### MCP

- `harness_goal(goal, graph?, dry_run?, max_parallel?, budget?)` starts a detached job and returns
  `{goal, job}`. A graph passed here is agent-provided.
- `harness_goal_status(goal)` returns JSON.
- `harness_cancel` and `harness_notifications` are reused.
- The "agent never answers approvals" rule stays.

### Approvals and wake-up

- **Goal approvals** use session `goal:<id>` and the actions `goal_plan`, `goal_replan`,
  `goal_budget`, `goal_ship`.
- **While its process is alive,** the supervisor reads the decision by polling
  `store.approval(goals.approval_id)`. It never claims inbox events.
- **Waking a parked goal:**
  - `ah approve` / `decide()` on a `goal_*` action, or a `goal.wake` timer, starts
    `ah goal resume <id>` through `jobs.start`, deduplicated by goal.
  - `serve` registers handlers for `goal.wake` and for `goal_*` approval actions that do the same.
  - `serve`'s `on_approval` handling of push, tool and ship approvals is unchanged.
- **A parked supervisor** stays alive for `park_hold` (30 min); after that it exits. Without
  `ah serve`, timers fire at the next `ah` start's sweep, and `ah goal status` shows `wake_at`.
- **Regression test:** goal resume and a push approval both work with `ah serve` running
  concurrently.

### Python API

- `Supervisor(settings).start(spec) -> id`, `.status(id)`, `.cancel(id)`.
- Consumer apps import `core.quota` and `core.slots` first, then later `core.graph` and
  `core.wrap`.
- An app's evidence verifier plugs in as `ext:<name>`.

## 12. Vertical slices

Rules:
- **One slice at a time.** Each slice is one harness run (Codex planner/executor, a different-model
  reviewer). Never start several slices, or all of S0–S7, at once.
- **Before a slice starts,** its scope, acceptance criteria and estimated usage (number of harness
  runs, expected model calls and tokens from ledger priors) are stated and agreed.
- A slice is accepted only when its acceptance criteria pass and the full suite, including the
  shell-policy red-team regressions, is green.

| # | Scope | Key tests | Acceptance criteria | Estimated usage (stated before start) |
|---|---|---|---|---|
| S0a | Safety and quota prerequisites: collision-free `Run.new` and log names; allowlist in `run_role` incl. fallback hops; user-layer-only governance keys (incl. `approve_plan`, fallback policy, `interactive_reserve`, test opt-outs); `QuotaExhausted(cause, reset_at)`, `BudgetExhausted` (no cooldown, no fallback); hardened git flags; `core/wrap.py`. Prerequisite already met: bash authorization fix `e970f0c`. | Same-second runs get distinct dirs; disallowed model raises before the subprocess, also on a fallback hop; repo config cannot widen the allowlist or set governance keys; budget hit leaves `accounts.json` untouched and does not run `*_gm`; a planted hook does not run on a harness commit; `</node_output>` injection is neutralised | Full suite green (incl. shell-policy regressions); `ah do` unchanged | 1 run, size m |
| S0b | `execute` refactor: `create_worktree(branch=)`, `execute(base_ref, branch, resume_worktree, write_git, on_child)` → `ExecOutcome`; `CallResult.usage` (in/out/cached); streaming `run_cli` with token cap | Existing `test_pipeline` unchanged; resume an existing attempt; token cap kills the process group | `ah do` toy task behaves as before | 1 run, size m |
| S1 | Serial static graph runner on the backend registry with the `coding` backend only: `core/graph.py` with fencing tokens and leases; `--graph` with `always` CLI approval; `validate_graph` (backend check, topological overlap edges, protected and secret paths); code nodes on attempt branches from the dependency-containing integration SHA; test-before-commit integration with `verified_head` and recovery; goal execution budget (§8.3); test outcome enum; acceptance baseline, test manifest and deterministic integrity flags (flag → `needs_human`); cancel flag and pgid tracking; checkpoint on quota; sanitised report; `goal status --json`; resume | 2 disjoint nodes → both on `harness/<goal>`, main untouched; cycle, overlap-cycle counterexample, unknown backend, `file:backend/.env` and `.github/workflows` write_set rejected; dependent node's base contains its dep's merge; integration test failure → abort, no history rewrite, fix node created; `blocked` tests never counted as passed; weakened assertion → `assert_weakened` flag; always-failing node stops at a budget limit; crash-injection suite §8.2 (all rows except mid-cleanup) | Real 2-node AH goal: tree done, `git log main` unchanged; **total tokens ≤ 1.3× two sequential `ah do` runs**; S1 metrics (§9) recorded; crash-injection suite passes | 1–2 runs, size l |
| S2 | Decompose, approval and shared quota accounting: planner plus retry, graph review, estimate from priors, `ApprovalPolicy` with `always` on `request_approval` (`graph_hash` + baseline hashes, approval id reuse), other modes refused; `proposed_changes` validation → `goal_replan`; serve `goal.wake` and `goal_*` handlers; `core/quota.py` account keys for CLI and gateway paths, quota state with `reported/estimated/unknown`; window admission (ledger); MCP tools | Invalid output → retry → `no_plan`; review quota → saved, not run; approval pending → `ah approve` resumes once; MCP graph still needs approval; `risk_based` config refused; worker proposal never enters the graph without approval; gateway call with unknown account → `estimated`, never exact; concurrent `ah serve` still handles a push approval | `--dry-run` on a real feature: a reviewed graph within limits, with an estimate and quota confidence shown | 1–2 runs, size l |
| S3 | Verifiers and the `research` backend (read and synthesize nodes): registry; strict claims; sandboxed tests and commands with per-project user-layer opt-in; `tests:<project>` slot; `integrity_review` lens; `ext` from the user layer | Claims: missing quote, number not in quote, url-only → unverified; env pattern → `blocked`; no sandbox and no opt-in → `blocked`; sandboxed test cannot write the `data/` link target; flagged integrity change accepted only with a reason | Scout read node feeding a code node; rejection counts and integrity review visible | 1 run, size l |
| S4 | Failure handling: escalation on the same branch, resolve and fix nodes with `replaces` and dependency rewrite, replan with re-approval and frozen running nodes, fallback policy (`route` default or `park`) with checkpoint resume, quota park and wake via `reset_at`, cancel via SIGTERM handler | Coder→executor once, then `needs_human`; a dependent of a superseded node runs after its replacement; parked node does not spin; `code="park"` never calls `*_gm`; `code="route"` resumes from the checkpoint on the next role in the chain and the switch is listed in `limitations`; repo layer cannot set it; cancel kills Codex children | Forced failing node escalates and passes; budget limit parks the goal; extend resumes it; quota-mid-task crash test passes with both policies | 1 run, size l |
| S5 | Parallel execution and slots (only after S1/S2 cost data): `core/slots.py` pools, interactive priority in the wait queue, configurable reserves, one background coding job per account, slot-aware `pick_account` with waiting, gateway usage read, opt-in `max_parallel>1`, links rule, consumer apps import `core.quota` and `core.slots` | Limit-1 contention serialises; dead child pid frees its slot; interactive request admitted before a waiting background one; running worker not preempted; free slot with exhausted quota does not dispatch; both slots busy → reviewer waits, no `*_gm` | 2 nodes on 2 accounts; goal leaves at least the interactive reserve on both accounts where caps are known; Aya chat answers during the goal | 1–2 runs, size l |
| S6 | Spans and stats: spans, ledger migration, killed-call reconcile, `stats.py`, stats hint, role choice | Migration keeps old rows; medians and n-thresholds on fixtures | Estimate within 2× of actual on 3 real goals (precondition for `risk_based`) | 1 run, size m |
| S7 | Cleanup and docs: receipt-last cleanup, `merged_into`, retention, `ah clean --goals` | Merged child removed, failed one kept, crash mid-cleanup retryable, link target intact | `git worktree list` clean; main data intact | 1 run, size s |

**Out of scope:**
- ML or bandit routing.
- Any self-approval.
- Implementing `preauthorized` approval (interface only).
- Backends other than `coding` and `research` (registry entries only).
- Auto-merge outside policy.
- Worker-spawned workers.
- Multi-host workers.
- Moving a consumer app's research runner onto GraphStore (later, behind the backend registry).
- Browser verifier and the controlled test runner (interface only).
- Global 5 h / 7 d quota caps (until S1/S2 data exists).
- Non-allowlisted models.
- A web UI.
- Cross-goal priorities beyond slots and interactive priority.

## S1a: implemented, with deviations

S1a is the serial runner of S1 without the items that belong to later slices: `ah orchestrate
--graph FILE [--dry-run] [--approve HASH]`, `ah goal status|resume`, `core/graph.py`,
`backends/coding.py`, `decompose.validate_graph`, `integrate.py`, `supervisor.py` and `budget.py`.
S1b, part A adds cancel and process cleanup on reclaim; part B adds parking for quota, the takeover of a
finished attempt after a crash and the crash tests; part C adds `ah ship`, `ah merge` and `ah clean` for a
goal; part D the test integrity check. S2 adds approval and wake-up (part A) and decomposition (part B). S3a puts the
tests and the shell of workers into the sandbox; S3b adds reading nodes and enforces write sets. Still pending:
resolve nodes and escalation (S4).

Deviations from the design above:

- **Tables.** `edges` replaces `nodes.deps`; `attempts` is new; `goals` gains `graph`, `graph_hash`
  and `baseline`. Per-node lease tokens are not implemented: an attempt records the goal fence taken
  at dispatch.
- **Run directory** is flat, `runs/<goal>.<node>.a<N>`, so the ledger session `log_dir.name` equals the
  attempt name (the design had `runs/<goal>/<name>`).
- **Integrator lock** is `state/locks/<goal>.int.lock`, not inside the worktree (a file there would
  dirty the integration worktree).
- **Fix nodes.** The original node ends `failed`, not `superseded`; the fix node has
  `replaces = <original>`, a `replaces` edge, and every dependent's edges are rewritten to it in the
  same transaction. The fix base is `merge-tree --write-tree <verified_head> <child head>` plus
  `commit-tree` (git 2.38+; otherwise `needs_human`), stored as `params.fix_base_sha` with
  `params.child_head_sha`, and rebuilt by `integrate.prepare_fix_base` when another node merged first.
  The fix node's own baseline is sampled on `verified_head`, never on the fix base, and integration
  judges against the **goal baseline** (the suite run once on `base_sha` at goal start), never a node's
  `tests.base.log`.
- **Integration safety** covers the full protected set: `gitops.protected_violations` (a `.git`
  component, `PROTECTED_WRITE`, credential stores, secret-shaped names at any depth, `[safety] protect`
  and `[worktree] link`) runs on every path changed in `merge-base..child`, on every staged entry
  of the `--no-commit` merge **and on every added or modified entry of every single commit** of
  `merge-base..child` (`git log -z -m --raw`, symlinks and gitlinks included), because the history is
  what a merge brings in: a secret committed in round 1 and deleted in round 2 is still refused
  ("protected path in child history: <path>"). It runs in addition to `unsafe_changes` (against the
  merge-base), `unsafe_staged` and `local_paths_at_risk(child_sha, merge-base)`. `ah do` and `ah ship`
  keep their defaults.
- **The tested tree is the committed tree.** After the checks and before the tests the integrator
  snapshots `write-tree` and HEAD. The tests run arbitrary code in that worktree; if the staged tree
  differs afterwards, HEAD moved or the merge was ended, the merge is aborted and the node fails with
  "index changed during tests". The commit is made from the snapshot tree with `commit-tree`.
- **Test artifacts.** The integration worktree counts as dirty on tracked changes only. After every
  integration test run (and the goal baseline and final verify), after an abort and in `recover()`,
  untracked and ignored files are removed with `git clean -fdx`, so a test artifact such as
  `__pycache__` cannot survive into a later merge. Kept: every `[worktree] link` entry (normalised:
  `./data/` is `data`) and every entry of the user-layer list `[supervisor] keep_ignored` (default
  `[".venv", "node_modules"]`; a repository value is ignored with a warning). `clean` does not follow
  symlinks, so link targets are never touched. Sandboxed tests can still modify kept directories inside
  the writable worktree. A quarantined worktree stays in place until the record is released.
- **History that cannot be checked.** Raw diff and log calls between trees or against the index pass
  `--ignore-submodules=none` (never a comparison with the work tree: those pass `=all`, see DESIGN "Submodules"), git runs
  with `GIT_NO_REPLACE_OBJECTS=1`, and a node is `needs_human` (`history_unverifiable:<node>`) when the
  repository is shallow or has `info/grafts`.
- **Recovery.** `recover()` aborts any merge, moves a branch ref that is ahead of `verified_head` back
  with a fenced compare-and-swap `update-ref` (only unverified commits are dropped; a branch that is
  not based on `verified_head`, or a detached HEAD, is `needs_human`), resets the integration worktree
  to `verified_head` and lets the merge run again for a `started` receipt (the merge is idempotent by
  its key). It never adopts an `update-ref` that was not recorded.
- **Branch names** come from `[git] branch_prefix`; the integration branch is `<prefix><goal>`.
- **Tests that cannot run.** Outcome `blocked` (exit 126/127 or `OSError`) ends the node `env_blocked`
  at once: no retry, no reviewer call; a blocked baseline returns before the first executor call.
  `blocked`, `not_configured` and `skipped` are never converted to `passed` by baseline matching.
  `not_configured`/`skipped` merge with a recorded `limitation` and cap the goal at `partial`.
- **Tokens.** The budget counts `tokens_quota = input + output + 0.1 x cached`; when `input`/`output`
  are unknown it falls back to the call's `total`, else the call is **unmeasured** (never estimated).
  `status` then reports `unmeasured_calls` and a "token budget is a lower bound" note. The Codex
  stopper keeps its stricter raw `input + output` rule and so never fires later than the budget would.
  No subprocess is spawned once the remaining cap is 0, and a `capped` call ends the node
  `budget_stopped` and the goal `needs_human` with `budget:max_tokens`.
- **Budget caps.** Before each dispatch every remaining limit must be > 0; `execute(max_rounds=...)`
  is capped by `min(node_rounds, remaining executor rounds - 1, remaining review rounds - 1,
  remaining executor calls - 1, remaining reviewer calls - 1)`. A fix node is inserted only within
  `max_nodes_total` and the remaining budget, else the goal is `needs_human` with `budget:<limit>`.
  `max_model_calls` is kept per role class (`executor`, `reviewer`) in S1a.
- **Write-set rules** (`decompose.py`): raw `..` and `.git` segments are rejected before any
  normalisation, and so is any path component with an unbalanced `[` or `]` (`workflows[/]x.yml`);
  every existing prefix (a dangling symlink included) must resolve inside the repository; literals
  are checked against the protected set and the `[worktree] link` entries, and a literal that is an
  ancestor of a protected path (`.github`, `.vscode`, `.config`, `library`, a directory holding a
  `protect_extra` file) is rejected; globs are judged by what they can *reach* (`glob_reaches`),
  reject `.git`-matching components and secret-shaped file patterns, and are expanded on disk (at
  most 2000 matches) with the literal rules applied to each match. **A glob may not pass through a
  symlink** (fail closed): every directory level in front of its last component is expanded and a
  symlink among the matches rejects the entry (`elin[k]/x.py`, `ci/w*/x.yml`). `shared_files` follow
  the same rules. Write sets must therefore name explicit directories; wildcard-only and
  leading-`**` globs are rejected. The S2 decomposition prompt must say so.
- **Node fields.** `inputs` and `verify` must be empty in S1a (nothing reads them; they are validated
  by the slice that does). A node's `role` must be listed in `[supervisor] allowed_roles.<kind>` (user
  layer only; default `code = ["executor", "coder"]`, kinds without an entry allow no role), so a graph
  cannot select a reviewer, planner or Claude-engine role for code. A fallback hop of an allowed role
  is not listed: every hop is checked against `[models] allowed` by `run_role`. Claude-engine roles
  are not given `add_dirs`, so `write_git=False` relies on their permission mode there. A graph file
  with a duplicate JSON key is rejected (`decompose.parse_graph`), and `--dry-run` and the approval
  refusal print every node's `task` and `done_when` and the graph's goal, contract and acceptance
  text (JSON-escaped, so control and bidirectional characters show up as escapes).
- **What `graph_hash` covers.** The normalised graph (goal, contract, acceptance, shared files, nodes
  with their roles, tasks, `done_when`, deps and write sets). It does **not** cover what comes from
  configuration: the budget limits, the role-to-model mapping and `[models] allowed`, the test
  command, `[safety] protect` and `[worktree] link`, `[supervisor] allowed_roles`, and the base sha.
  Those are user or project config, read when the goal starts (the budget is then stored on the goal
  and used on resume instead of the current settings).
- **Resume.** `ah goal resume` reclaims an expired lease. A node whose attempt finished (`ready`, head
  sha recorded) and that was `merging` resumes into integration: after `recover()` the merge runs
  again, idempotent by its key, with no new executor or reviewer call and no extra attempt. Only
  attempts that were `running` or `verifying` without a stored outcome (S1b, part B) are discarded (worktree removed, branch kept,
  `discard:` receipt) and re-run as attempt N+1; if no attempt is left the node ends `failed`.
- **No dead ends.** An unexpected exception parks the goal in phase `halted` (not terminal, accepted
  by `resume`) after closing what it can: an exception from `backend.run` ends the attempt and the
  node `failed` (an empty quota or role budget parks them instead: S1b, part B); a failed
  compare-and-swap `update-ref` or a database error after `update-ref` leaves the branch ahead of
  `verified_head`, which `recover()` moves back on resume. A fix base that no longer merges cleanly
  puts the fix node in `needs_human`. A start that fails before the nodes exist removes the goal row
  and the worktree and branch it created. `needs_human` stays terminal (a decision for a person).
- **Lease options.** `[supervisor] heartbeat_seconds` must be positive and less than `lease_seconds`
  (checked at start and resume). The supervisor renews the lease from the claim through the goal baseline
  and the rest of the run. Any renewal error stops the runner and cancels a running test.

## S1b, part A: implemented

- `ah goal cancel <id>` saves the first request time for an unfinished goal. The runner checks for it
  every second. The command waits up to 30 s for a live owner, or claims the goal and stops it itself
  if the lease is free. If it times out, the request stays saved.
- Once the request is saved, the store refuses the runner's transactions, so nothing is decided after
  it. Exceptions are the lease check, repair of the integration worktree, parking and the cancel itself.
- The owner stops active tests and model calls. Codex and Claude kill and reap their process groups
  and record cancelled calls with whatever usage they reported. API roles check at agent events.
  Losing the lease stops work and leaves the goal state for the next owner.
- The owner records cancelled nodes and running attempts, using the usage saved in each run.
  Recovery drops the unfinished merge where possible. Worktrees, branches and verified merges stay.
  A sandbox quarantine parks the goal with the request saved. After the quarantine is released,
  `resume` applies the request before running anything.
- A sandbox quarantine or SIGTERM during the goal baseline keeps the goal. `resume` runs the baseline.
- The runner tries to release its lease when it stops. The wall-time budget skips the time from
  release or expiry to the next claim. On reclaim, only a running node's process with a matching
  start time is signalled. It gets SIGTERM, then SIGKILL after up to 5 s.
- Deviation from the original design. SIGTERM stops the runner, releases its lease and leaves the
  goal resumable. Use `ah goal cancel` to cancel the goal.

## S1b, part B: implemented

- **Resume point.** Before every model call `pipeline.execute` writes to the run's `run.json` what comes
  next: the round, `executor` or `reviewer`, the open findings, where the round started and how many
  rounds are left. A run that an exception ended goes on there: an interrupted executor call is made
  again with the same findings and a note that the worktree may hold unfinished work; an interrupted
  review is made without a second executor call. When a run ends, the point is removed and the whole
  outcome is stored instead.
- **Empty quota.** `QuotaExhausted` and `BudgetExhausted`, after the role's own failover and fallback,
  park the goal. What an interrupted executor call left is committed on the attempt branch as
  `harness <attempt>: checkpoint`, under the rules of a round commit. One transaction then records the
  usage, the receipt `checkpoint:<attempt>.<sha>`, attempt and node `quota_parked`, phase `parked` and
  `wake_at`: the earliest time at which the role or its fallback can be called again (end of the account's
  cooldown, reset or period end), at least 60 s away; without one 60 s, doubled for each park of the attempt,
  at most 30 min.
- **Waiting.** The process releases the lease and waits, for at most `[supervisor] park_hold` seconds in
  all (default 1800); then it ends and the goal stays `parked`. Without the lease a cancel or an
  `ah goal resume` in another terminal takes the goal at once, and the wait is idle time for the
  wall-time budget. `ah goal resume` before `wake_at` tries at once.
- **Going on.** A parked attempt goes on before new work starts, with the same number, when its worktree
  passes the resume checks and its branch is at the checkpoint. Otherwise it is discarded and N+1
  starts. A changed `.git` or a planted repository ends the goal `needs_human` instead, and a quarantined
  worktree halts it. Its rounds were admitted when it started, so only tokens and time are checked again. What it
  spent is counted when it parks, and only the rest when it ends.
- **After a crash** an attempt that is still `running` is settled from the stored outcome when branch,
  base and head are the ones recorded: no second model call. Without an outcome it is discarded, also
  when it had gone on from a checkpoint.
- **Fallback policy.** `[supervisor.fallback] code = "park"` never goes to a role's `fallback` for a code
  node, neither for the executor nor for the reviewer. With `"route"` (default) every call that another
  role answered is listed in the notes of `ah goal status`.
- `tests/test_supervisor_crash.py` ends a forked runner with `os._exit` at seven points and checks the
  merges, the model calls and the usage after the resume.
- Deviations from §3.6, §4 and §8:
  - `route` needs no checkpoint: the fallback role is called inside the same `execute` call, in the same worktree.
  - The outcome is rebuilt from `run.json`, not from a `node_report.json`, and there are no `commit:` receipts.
  - The whole goal parks, since nodes run one at a time.
  - No timer starts a goal whose process ended (S2).

## S1b, part C: implemented

- `ah ship <goal>` and `ah merge <goal>` take what `Supervisor.delivery` returns: the goal described like a run
  in `runs/<goal>/run.json`, after these checks. The goal is `ready` (or `partial`, only to ship); its
  integration worktree is the registered one, on its branch and not quarantined; the branch is at
  `verified_head`. `ah ship` also accepts the last CI fix it committed itself (`shipped_head`); `ah merge` does
  not, because the final tests never saw it. `ah merge` also needs a base branch that still contains `base_sha`.
- The fingerprint of the agent configuration is taken when the worktree of the goal is created, so what a node
  adds to it stops `ah ship` as it does for a run. It is kept with the final test result in `goals.delivery`.
- `ah ship` never merges a `partial` goal, whatever `[git] merge` or `--merge` says. Its pull request says what
  is missing.
- **Text for GitHub.** `ship.pr_body` builds the body of a pull request from metadata: task, tests, verdict and
  open minor issues, one line per node. It is no longer `report.md`, which names accounts, log paths and the
  worktree. `ship.public_text` then masks secrets, makes paths in a harness worktree or the checkout relative
  and writes the home directory as `~`. It covers title, body and review comment of `ah ship`, `ah review
  --post` and the service, and the commit messages the service writes from a chat or a fixer's answer.
- `ah clean <goal>` removes the integration worktree under the rules for a run. A goal that has not ended is
  refused.
- `ah merge` aborts a merge that fails. The user's checkout used to be left inside it. It refuses when the user
  has a merge in progress there.
- A commit that appears on the branch while `ah ship` waits for the checks stops it. A merge by policy names the
  commit that was pushed.
- Deviations from §7:
  - `--merge auto` on the command line works for a goal as for a run, not only `git.merge` of the user layer.
  - Account names are not searched for in the text of a model: a name can be a common word. The harness
    itself never writes one there.

## S1b, part D: implemented

- `integrity.weakened(worktree, base, head)` compares the test files and the test configuration of two commits.
  It reads blobs, never the worktree, and runs nothing. Findings: `test_deleted`, `test_moved` (and changed on the
  way), `assert_removed`, `assert_changed`, `skip_added`, `config_changed`, `unreadable`, and `not_compared` or
  `more` where a limit is reached. Each has an id made from its content, the test, and the old and the new text.
- Python is compared by syntax tree, function by function: tests, and every helper or fixture of a test directory
  that checks something or can skip. An assertion counts together with the `if`, `for`, broad `try` or `suppress`
  around it. The literals that a check reads count too: a local one with its test, a constant of the module or class
  once, under its own name. Cases of `parametrize` and of a loop over a literal count one by one. What keeps a test
  from running is a skip: a mark that is not one of pytest's own, a skip in a setup method or an automatic fixture,
  an early `return`, an `if` around the test, a class or a file that pytest does not collect.
- A name that a check reads counts as computed, so a literal in place of a call (`result = 3`) is a finding.
- A new `conftest.py` is compared with an empty one: it can switch off tests that were there.
- A renamed local variable, new assertions and new cases are no finding. Neither is a renamed or moved test: a new
  test with the same body, and each new test stands for one old one.
- JavaScript and TypeScript are compared as text without comments and white space, `test.each` tables case by case.
- The files are an agent's work. No step takes the square of their size, and a file that cannot be read is a finding
  of its own; the others are compared all the same.
- `pipeline.execute` does this for the whole branch after every round. Findings go into the review prompt, and the
  schema asks for `changed_tests: [{id, accepted, reason}]` in the same call. The harness decides: a missing,
  refused or empty answer is a blocking issue. An accepted id is not asked again, also after a resume. Without
  findings, prompt and schema stay as they were.
- The end of a goal compares every merged node with its own start, as the node's reviewer saw it. A change that was
  not accepted there makes the goal `partial` with `tests_changed:<n>`. The pull request lists the changed tests with
  their reasons. `ah ship` does not merge by policy when a CI fix changed a test that nobody was asked about.
- `[tests] integrity` (default true) belongs to the user's configuration.
- Deviations from §6.1:
  - There is no stored manifest. The base commit is one: it cannot change and the goal records it.
  - The reviewer that reads the diff answers; there is no second reviewer call.
  - Nothing is collected or run, so `collected_drop` and `mock_added` are not detected. Neither are another input
    for the same assertion, a value that a call, a fixture or another file gives, helpers outside the test
    directories, and in JavaScript an early `return` or an `if` around an assertion.
  - A renamed helper or constant is a finding in each test that uses it.
  - `assert_changed` replaces `assert_weakened`: whether a change is weaker is the reviewer's question.
  - The goal is not compared as a whole: a test that one node renames and the next one changes would look deleted.

## S2, part A: implemented

- **A goal that waits.** `Supervisor.submit` validates a graph and stores it as a goal in phase `approve`, with the
  graph, its hash and the base commit. `approval.reasons` says why a person has to decide: always with
  `approve_plan = "always"`; with `"risk_based"` when a write set leaves `[supervisor] auto_approve.write` or there are
  more than `max_nodes` tasks. The question is an approval of action `goal_plan` in session `goal:<id>` whose text is
  the whole graph. It is answered by `ah approve`, at the terminal that planned the goal, or on the web page; a
  terminal shows the graph and then asks for a `yes`. `ah notifications` shows it whole too. An answer counts for the
  graph hash it was asked about, and for no other. `ah approve` refuses a client of the MCP server, but an agent with
  a shell on the host can still call it: the sandbox, not this check, is what keeps workers from it.
- **The start is part of the resume.** `ah goal resume` starts an approved goal that has no nodes yet. A start that
  was killed left at most a worktree and a branch at the base commit: they are removed and made again. A start that
  fails, or that the configuration refuses by now, leaves the goal `halted` with the reason.
  `ah orchestrate --graph FILE --approve HASH` still discards it; with `--detach` it is a goal like the others.
- **Who goes on.** `Supervisor.due` lists the goals that need nobody: answered, parked with the quota back, with an
  expired lease, which only a dead process leaves, or with a cancel request that no process has applied. A goal that
  somebody stopped gave its lease up and is not one.
  `supervisor.wake` runs `ah goal resume <goal> --wait` as a background job `<goal>.r<N>`: one at a time, not within
  10 minutes of the last, and at most three without progress (a task that ended, or a stop to wait for quota); then a
  notification asks for a person. `ah approve`, `--detach` and every round of `ah serve` call it. The goal's lease
  decides between two of them.
- **Sleep and shutdown.** A background run whose lease ran out while the machine slept claims the goal again, three
  times without progress. SIGTERM ends it without giving the lease up, so after a restart the goal is due. A job that
  was cancelled is not started again by itself.
- **Telling.** The end of a goal, a halt, a quarantine and a background run that was refused are entries of the outbox
  with the next command. `ah serve` and the background run put them on the desktop, each once, and no question that
  was answered meanwhile.
- **MCP.** `harness_goal(goal, dry_run?)` plans in the background and submits; `harness_goal_status` reads;
  `harness_cancel` also cancels a goal. There is no tool that approves.
- Deviations from §2.1 and §10:
  - No `goal.wake` timer and no handler for `goal_*` answers: the goal rows say what is due, so nothing can be lost
    between a row and a timer.
  - `harness_goal` takes no graph, `max_parallel` or `budget`: a graph file is the business of a person, limits
    belong to the user config.
  - `goal_replan` comes with the resolve nodes (S4), window admission and shared quota accounting (`core/quota.py`)
    with parallel goals (S5).
  - `risk_based` looks at write sets and the number of tasks. What bounds a goal that nobody watches is the same in
    both modes: the sandbox, the budget, the protected paths, and that nothing leaves the goal's branch.
- Limits: a planning job holds the MCP server's job slot while it runs; all due goals start at the same time (S5 adds
  slots); write sets are compared with the main checkout as it is when the goal starts; an attempt that was cut off
  counts as one of `max_attempts`; a goal whose background job was cancelled is not woken until somebody takes it.

## S2, part B: implemented

`ah orchestrate "<goal>"` turns a goal into a reviewed task graph (`planner.py`) and submits it. With `--dry-run` it
ends with the command that starts it, `ah orchestrate --graph <run>/graph.json --approve <hash>`.

- **Loop.** The `planner` role answers in the flat schema `task_plan.json`. Each task in it becomes a `code` node with
  the default role, and `validate_graph` decides. What is printed, stored and hashed is always the validated graph.
  An invalid answer goes back once in the whole proposal, with every problem. The `plan_review` role then judges
  goal and graph (`graph_review.md`); blocking findings go back to the planner, at most `[pipeline] plan_rounds`
  rounds in all. `make_plan` and this loop share `pipeline.ask_planner` and `pipeline.review_draft`.
- **Outcome.** Only `ready` is submitted. `unreviewed` (valid, but no reviewer was available) and `no_plan` say why
  and exit 2. So do `budget` (a role budget is spent) and `blocked` (a refused worker, or a role whose
  model is outside the allowlist).
- **Files** in `runs/plan-<time>-<id>/`: `graph.r<N>.json` for every valid proposal, `graph_review.r<N>.json`, and
  `graph.json`, the last valid one, also when nobody approved it. `run.json` has `kind: "plan"`. The run has no
  branch: `ah ship` and `ah merge` refuse it, `ah clean` has nothing to remove. `goal` names the goal made from it.
- **Data.** Goal, graph and the previous answer reach a model through `core/wrap.py`, and are never cut: a reviewer
  would approve what it was not shown. `planner.review` reviews a graph that somebody else wrote.
- **Estimate** (`budget.estimate`, also printed by `--graph FILE --dry-run`). Low: one executor and one reviewer
  call per node. High: `1 + node_rounds` of each. Neither exceeds the limits of the goal. Tokens are calls x the
  median quota tokens of the role's measured, successful calls of the last 60 days, in every project. With fewer than
  3 such calls for a role they are unknown.
- Deviations from §2:
  - Only `code` nodes, and since S3b `read` nodes, are proposed, with a backend and role the planner does not choose.
    `synthesize` nodes, `file:` inputs and `shared_files` are not.
  - The prompt has no `repo_map` and no `stats_hint`: the planner reads the repository itself.
  - One review with all questions, not one per lens.
  - The estimate does not look at the size of a write set. `stats.py` (S6) replaces it.
  - The ledger session is the run id, since there is no goal yet. The limits of §8.3 for planner and `plan_review`
    calls are not separate settings: `plan_rounds` bounds them.
  - No baseline is stored before the approval.

## S3b: implemented

- **Reading nodes** (`backends/research.py`, kinds `read` and `synthesize`). An attempt asks one role a question in a
  throwaway worktree at the goal's verified head, so it sees what was merged before it, and nothing it writes or
  commits survives. A `synthesize` node is one whose `deps` have reports. The default role is the first in
  `allowed_roles.<kind>` whose model is allowed: `scout`, then `researcher`, the other way round for `synthesize`.
- **Claims** (`verifiers.check_claims`). An answer is a summary, claims `{id, text, quote, ref}` and open questions
  (`node_report.json`). A claim is accepted when its quote is in the file that `ref` names, as the commit has it, or
  in an accepted claim of a dependency, and when every number in its text is in the quote. A quote does not cut a
  word or a number. A `url:` claim stays `unverified`. Failed claims go back to the agent within the node's rounds;
  what still fails is dropped and counted. A node without an accepted claim fails.
- **What it is for.** Nodes that depend on a reading node get its accepted claims as wrapped data, and nothing else of
  the answer: not the summary, not what was dropped. `ah goal report <goal>` (or `harness_goal_status` with
  `report`) shows all of it, marked. The planner may propose `read` nodes, not `synthesize`.
- **A goal that only reads** runs no tests, ends `ready` with the branch at its base commit, and has nothing to ship.
- **Write sets are a limit** (`verifiers.outside`). A round whose branch changes a file outside the node's write set
  gets a blocking finding, and an attempt that keeps it is not merged. A `fix` node may change what any node of the
  goal may: the failure can be in a file of another one. New files that the harness's own test runs leave are removed,
  so they do not count as the worker's; ignored files stay.
- What the check does not do: it cannot tell whether a quote means what the text says, and it does not see numbers
  written as words. The approval of the graph and the review of the code that used a claim remain.
- Deviations from §4, §5 and §6:
  - The worktree is a throwaway one, not the main checkout: that has what nobody committed.
  - One `ref` per claim. A wrong line is put right instead of rejected: the quote is the evidence.
  - No `confidence`, `deviations`, `needs` or `proposed_changes` in the report (S4 may add the last), and no
    `node_result.json`: attempt, outcome and claims are in the store.
  - No registry of verifiers, no `command:` or `ext:` verifiers, and no review of a `synthesize` answer. What a node
    needs is fixed by its backend. The integrity check asks the reviewer of the round, not a reviewer of its own.
  - No fallback policy per kind beyond `[supervisor.fallback] code` and `read`.

## Resolved review issues

### State lens

| Issue | Resolution |
|---|---|
| Merge done before tests; crash windows; MERGE_HEAD (blocker) | **Resolved.** Tests run on the merged tree before commit; receipts have a `started`/`verified` state; "merged" requires a verified receipt with a matching sha; start-up recovery aborts and resets to `verified_head` (§7.2-3); crash-injection suite (§8.2). |
| `reset --hard pre` rewrites history siblings branched from (blocker) | **Resolved.** Children branch only from `verified_head`, which only ever advances to verified commits. The integration branch never rewrites verified history; a rollback uses `revert -m 1`. |
| Re-dispatch hits an existing branch or worktree; receipt-first recovery (blocker) | **Resolved.** Attempt-scoped names `.a<N>`; `resume_worktree`; git is reconciled before receipts are consulted (§4). |
| Codex children survive cancel or crash; slots keyed on the dying pid (major) | **Resolved.** pid/pgid recorded in node and slot rows; durable cancel flag; SIGTERM handler; kill-before-reclaim; slot liveness uses the child pid. |
| Nothing resumes parked goals; approvals unwired; duplicate prompts (major) | **Resolved.** Approval id stored and reused; supervisor polls the approvals table; `ah approve`, the timer and serve handlers start a deduplicated `goal resume`; serve regression test (§11). |
| Dependency semantics with superseded nodes; `done` before merge; replan misses running nodes (major) | **Resolved.** `replaces` with dependency rewrite in the same transaction; a coding node is `done` only after its verified merge; running, verifying and merging nodes are frozen during replan. |
| Overlap edges in id order can create a cycle (major) | **Resolved.** Edges follow one topological order; Kahn and the limits run again afterwards. |
| Transitions unfenced; process-local integrator lock (major) | **Resolved.** Monotonic fencing token on every DB write and a fenced `update-ref` for git; a failed renewal stops the supervisor; only `goal resume <id>` reclaims; integrator lock = goal lease + flock. |
| Parallel worktrees race on linked `data/` (major) | **Resolved.** `max_parallel=1` when links exist unless the project opts in; `tests:<project>` slot; sandbox makes link targets read-only for verifier commands. |
| Minors: fix node base, ledger session names, idem_key, integration branch name | **Resolved** in §7.3, §1 names, §1 idempotency, and `create_worktree(branch=)`. |

### Cost lens

| Issue | Resolution |
|---|---|
| Quota is a usage window, not concurrency; interactive traffic invisible (blocker) | **Resolved.** Slots and usage quota are separate resources (§3.3); shared quota manager with account identity across gateway and CLI (§3.4); configurable interactive reserve; serial default; S5 acceptance is about the reserve. **Partly rejected:** "unknown remaining quota → do not dispatch" becomes "unknown → serial only". Refusing outright would make the supervisor unusable whenever the gateway is down, and serial is exactly today's sanctioned `ah do` load. Per-goal budgets still bound total spend. |
| Busy slot causes a silent fallback (major) | **Resolved.** Waiting is not quota; the test is in S5. |
| USD budget is inert under subscription billing (major) | **Resolved.** The budget uses calls, rounds, wall time and quota tokens; `list_usd` is labelled an estimate; `cost_kind` is copied from the ledger. |
| No per-goal ceiling; retry loops multiply (major) | **Resolved.** Goal execution budget in S1 (§8.3); resolve and fix nodes count; `node_fix_rounds` dropped in favour of `execute`'s own rounds; escalation continues on the same branch. |
| Budget checked only between calls (major) | **Resolved.** Streaming `turn.completed` with a `killpg` token cap (`budget_stopped`), plus an overshoot term in the reservation. |
| Budget fix spins park/wake and re-routes to Gemini (major) | **Resolved.** `QuotaExhausted(cause, reset_at)`, separate `BudgetExhausted` with no fallback, minimum wake delay. |
| Parallelism ships before cost limits; cost vs `ah do` unknown (major) | **Resolved.** Budgets and window admission in S1/S2; parallel moved to S5, gated on S1/S2 cost data; ≤ 1.3× acceptance plus the wider S1 metrics; conditional final review. |
| Minors: low-confidence escalation; cache tokens | **Resolved.** Low confidence escalates only when verification failed or was skipped; budgets use quota-weighted tokens. |

### Safety lens

| Issue | Resolution |
|---|---|
| Workers can write `.git`, hooks, refs; tests run unsandboxed (blocker) | **Resolved.** Threat model added; `write_git=False` for node runs; hardened git flags; hashes of config, hooks and main; verifier commands in an OS sandbox, refused by default outside it; receipts use supervisor-recorded SHAs; main base check before merge. |
| `shell_policy` bypassed by codex and claude engines; unsandboxed `*_gm` code path (major) | **Accepted with mitigation (owner decision 2026-12-22: automatic routing).** Fallback targets that run outside `shell_policy` are warned about at start-up and listed in `limitations`; `engine="api"` roles under `shell_policy` are the preferred targets; start-up refusal of interpreter Bash patterns in `[supervisor.roles]`; `park` remains available. |
| Approval not bound to the executed graph (major) | **Resolved.** `graph_hash`, baseline hashes and estimate in the approval; dispatch checks the hash; growth needs re-approval; worker proposals are validated and go to the human. |
| serve consumes goal approval events (major) | **Resolved.** Supervisor polls the approvals table; serve handles `goal_*` only by starting a deduplicated resume; concurrent-serve test. |
| Governance widenable from the repo; fail-open allowlist; protected paths committable (major) | **Resolved.** User-layer-only keys (repo may narrow); fail-closed for `orchestrate`; write_set and scope checks reject `protect ∪ PROTECTED_WRITE`. |
| `claims` cannot stop fabricated numbers (major) | **Resolved.** Quote required; number-in-quote rule; url-only → `unverified`; synthesize may cite only accepted claims. |
| Secrets via planner-chosen paths (major) | **Resolved.** Path containment plus secret, credential, protect and link rejection in `validate_graph` and `claims`; tests for `.env` and `~/.ssh`. |
| PR body leaks account names, paths, costs (major) | **Resolved.** Sanitised template, a test for it, no accounts in `node_result`. |
| Tests weakened to pass (added) | **Resolved.** Acceptance baseline and test manifest before execution; deterministic integrity flags; dedicated reviewer check with a stated reason (§6.1). |
| Minors: MCP-graph bypass, approval-mode gaming, wrapper only in the consumer app | **Resolved.** MCP and API graphs are agent-provided; `risk_based` starts only what the user's own `auto_approve` limits cover; `core/wrap.py` used for every cross-node prompt. |

## Decisions and open questions

### Decided (project owner, 2026-12-22)

| # | Question | Decision |
|---|---|---|
| 1 | Default `approve_plan` | `always`. `risk_based` came with S2, `preauthorized` may follow (§2.1). |
| 2 | Concurrency and reserve | One background coding job per account at first. Interactive reserve is configurable (default 30%). Slots and usage quota are tracked separately. Interactive requests get admission priority; running workers are not interrupted (§3.3). |
| 3 | Shared quota accounting | Yes. One quota manager for the consumer app's gateway calls and AH's direct CLI calls, mapped to the same account identity; remaining quota is `reported`, `estimated` or `unknown`, never assumed exact (§3.4). |
| 4 | 5 h / 7 d caps | No global cap yet. Every goal has a bounded execution budget from S1 (§8.3). |
| 5 | Tests outside the sandbox | Refused by default; per-project opt-in in the user layer. Outcome enum `passed / failed / blocked / not_configured / skipped`; `blocked` is never passed (§5, §6). |
| 6 | Quota exhaustion in code nodes | Checkpoint, then the fallback policy (§3.6). Revised 2026-12-22: default `route` (automatic: other Codex account → Gemini → Claude), each switch recorded; `park` is opt-in for benchmark runs. `ah do`/`ah run` use the same chains. |
| A | Backend-neutral task contract | `backend` field and registry; worktrees belong to the coding backend; S1 implements only coding (§1.1). |
| B | Worker-spawned work | Never. Proposals are validated, then go to the human (§8.1). |
| C | Integration verification | Tests run on the candidate merged state; dependents start from the integration SHA containing their deps (§4, §7). |
| D | Crash recovery | Crash-injection suite with fencing (§8.2). |
| E | Test integrity | Baselines, deterministic flags, dedicated reviewer check (§6.1). |

### Still open

1. **Gateway account identity.** Can the gateway report which upstream account served a `cx/*`
   request? If not, the choice is between a user-layer mapping (pinning a consumer app to one
   account) and charging the shared pool only (per-account figures stay `estimated`).
2. **`risk_based` thresholds.** Which scope, budget and risk thresholds, and the go-live criterion
   beyond S6 estimate calibration.
3. **`preauthorized` template format.** How a recurring workflow template is written, hashed and
   approved, and which graph deviations it tolerates.
4. **Budget defaults.** `max_wall_time`, `max_review_rounds` and `max_tokens` defaults are
   placeholders until S1/S2 data; whether parked time counts toward wall time.
5. **Projects without tests.** Current design: a goal whose final tests are `not_configured` ends
   `partial`, never `ready`. Confirm, or allow `ready` with review-only evidence per project.
6. **Gemini for code via `engine="api"`.** Whether and when to port `coder_gm` / `executor_gm` to an
   `engine="api"` role under `shell_policy` as its own slice.
7. **Controlled test runner.** Container, VM or extended sandbox profile for tests that need
   package installs, local servers, a browser, a database or network (§6).
