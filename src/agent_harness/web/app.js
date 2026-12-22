// Agent Harness web chat. Plain JavaScript (no build step); everything comes from /api (see web.py).
"use strict";

const $ = (id) => document.getElementById(id);
const state = { token: "", current: null, data: null, view: "chat", sessionBusy: false, lastMessages: "" };

function readToken() {
  const match = location.hash.match(/token=([A-Za-z0-9_-]+)/);
  if (match) {
    try { sessionStorage.setItem("ah-token", match[1]); } catch (_) { /* private mode */ }
    history.replaceState(null, "", location.pathname + location.search);
    return match[1];
  }
  try { return sessionStorage.getItem("ah-token") || ""; } catch (_) { return ""; }
}

async function api(path, body) {
  const options = { headers: { Authorization: "Bearer " + state.token } };
  if (body !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch("/api/" + path, options);
  const data = await response.json().catch(() => ({}));
  if (response.status === 401) { $("gate").hidden = false; throw new Error("token"); }
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function toast(text) {
  const box = $("toast");
  box.textContent = text;
  box.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { box.hidden = true; }, 4000);
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== undefined && value !== null && value !== false) node.setAttribute(key, value);
  }
  for (const child of children.flat()) if (child) node.append(child);
  return node;
}

function ago(seconds) {
  const delta = Date.now() / 1000 - seconds;
  if (delta < 60) return "just now";
  if (delta < 3600) return Math.round(delta / 60) + " min ago";
  if (delta < 86400) return Math.round(delta / 3600) + " h ago";
  return new Date(seconds * 1000).toLocaleDateString();
}

// --- views -------------------------------------------------------------------------

function show(view) {
  state.view = view;
  for (const name of ["chat", "approvals", "activity", "setup"]) $("view-" + name).hidden = name !== view;
  for (const name of ["approvals", "activity", "setup"]) $("nav-" + name).classList.toggle("active", name === view);
  render();
}

function render() {
  const data = state.data;
  if (!data) return;
  $("project").textContent = data.project + " · " + data.repo;
  const count = data.approvals.length;
  $("approval-count").hidden = count === 0;
  $("approval-count").textContent = count;
  renderSessions(data.sessions);
  renderMeter(data.usage);
  if (state.view === "approvals") renderApprovals(data.approvals);
  if (state.view === "activity") renderActivity(data.notifications);
  if (state.view === "setup") renderProviders(data.setup);
}

function renderSessions(sessions) {
  const list = $("sessions");
  list.replaceChildren(...sessions.map((session) => {
    const badge = session.waiting ? el("span", { class: "badge wait", text: "approval" })
      : session.busy ? el("span", { class: "badge busy", text: "working" }) : null;
    return el("li", {}, el("button", {
      type: "button", class: session.id === state.current ? "active" : "", title: session.id,
      onclick: () => openSession(session.id),
    }, el("span", { class: "title", text: session.title }), badge));
  }));
}

function renderMeter(usage) {
  if (!usage || usage.calls_today === undefined) { $("meter").textContent = ""; return; }
  const hit = usage.cache_hit_rate == null ? "" : ` · cache ${Math.round(usage.cache_hit_rate * 100)}%`;
  $("meter").textContent = `Today: ${usage.calls_today} calls · ${usage.tokens_today.toLocaleString()} tokens · ` +
    `$${usage.cost_today_usd.toFixed(2)}${hit}`;
}

function renderApprovals(approvals) {
  const box = $("approvals");
  if (!approvals.length) { box.replaceChildren(el("div", { class: "empty", text: "Nothing is waiting for you." })); return; }
  box.replaceChildren(...approvals.map((approval) => {
    const note = el("input", { type: "text", placeholder: "note (optional)" });
    const hostTests = approval.action === "host_tests";
    const answer = async (approve) => {
      try {
        const body = { approve, note: note.value };
        if (approve && hostTests) {
          // Runs the repository's test command on this machine, unsandboxed: show the command, ask to confirm.
          const text = `Run this command on your machine with no sandbox?\n\n${approval.command || approval.summary}\n\n` +
            `Type the approval id (${approval.id}) to confirm.`;
          const typed = window.prompt(text, "");
          if (typed !== approval.id) { toast("Not approved: the id did not match."); return; }
          body.confirm = typed;
        }
        await api("approvals/" + approval.id, body);
        toast(approve ? "Approved; the service continues." : "Declined.");
        refresh();
      } catch (error) { toast(error.message); }
    };
    const kind = { ship: "Open a pull request", push: "Push a CI fix", tool: "Run a tool",
                   host_tests: "Run the tests on this machine" }[approval.action] || approval.action;
    return el("article", { class: "card" },
      el("h2", { text: approval.title }),
      el("div", { class: "meta", text: `${kind} · ${approval.session} · ${ago(approval.created)}` }),
      approval.summary ? el("pre", { text: approval.summary }) : null,
      el("div", { class: "row" },
        approval.action !== "tool" && !hostTests ? el("button", { type: "button", text: "View diff", onclick: () => showApprovalDiff(approval) }) : null,
        note,
        el("button", { type: "button", class: "danger", text: "Decline", onclick: () => answer(false) }),
        el("button", { type: "button", class: "primary", text: "Approve", onclick: () => answer(true) })));
  }));
}

function renderActivity(notes) {
  $("activity").replaceChildren(...notes.map((note) => {
    const link = /^https?:\/\//.test(note.ref || note.body || "")
      ? el("a", { href: note.ref || note.body, target: "_blank", rel: "noopener noreferrer", text: note.ref || note.body }) : null;
    return el("li", {},
      el("div", {}, el("span", { class: "kind " + note.kind, text: note.kind }), el("strong", { text: note.title }),
        el("span", { class: "hint", text: "  " + ago(note.created) })),
      link || (note.body ? el("div", { class: "body", text: note.body.slice(0, 1200) }) : null),
      note.session ? el("button", { type: "button", text: "Open chat", onclick: () => { openSession(note.session); } }) : null);
  }));
}

function renderProviders(setup) {
  if (!setup) return;
  const parts = setup.providers.map((p) => el("div", {}, `${p.name}: `,
    p.key_set ? el("span", { class: "ok", text: "key set" }) : el("span", { text: "no key" })));
  const chat = setup.ready ? `Chat model: ${setup.chat.provider} · ${setup.chat.model}` : "Chat model: not chosen yet";
  $("providers").replaceChildren(el("p", { text: chat }), ...parts);
}

// --- chat ----------------------------------------------------------------------------

function inline(text) {
  // `code` spans and **bold**; everything else stays text.
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/).filter(Boolean).map((part) =>
    part.startsWith("`") && part.endsWith("`") && part.length > 2 ? el("code", { text: part.slice(1, -1) })
      : part.startsWith("**") && part.endsWith("**") && part.length > 4 ? el("strong", { text: part.slice(2, -2) })
        : document.createTextNode(part));
}

function paragraphs(text) {
  // Text with ``` fences: fenced parts as code, the rest as paragraphs. Nothing is parsed as HTML.
  const nodes = [];
  const pieces = String(text || "").split(/```[a-zA-Z0-9_-]*\n?/);
  pieces.forEach((piece, index) => {
    if (!piece.trim()) return;
    if (index % 2 === 1) nodes.push(el("pre", {}, el("code", { text: piece.replace(/\n$/, "") })));
    else for (const para of piece.split(/\n{2,}/)) if (para.trim()) nodes.push(el("p", {}, inline(para.trim())));
  });
  return nodes;
}

function argSummary(args) {
  if (!args) return "";
  const value = args.command || args.path || args.pattern || args.name || JSON.stringify(args);
  return String(value).slice(0, 160);
}

function renderMessages(session) {
  const box = $("messages");
  const results = {};
  for (const message of session.messages) if (message.role === "tool") results[message.tool_call_id] = message;
  const nodes = [];
  for (const message of session.messages) {
    if (message.role === "user") nodes.push(el("div", { class: "msg user", text: message.content }));
    if (message.role === "assistant") {
      if (message.content && message.content.trim()) nodes.push(el("div", { class: "msg assistant" }, paragraphs(message.content)));
      for (const call of message.tool_calls || []) {
        const result = results[call.id];
        nodes.push(el("details", { class: "tool" },
          el("summary", {}, el("span", { class: "name", text: call.name }), el("span", { class: "arg", text: argSummary(call.arguments) }),
            result && result.is_error ? el("span", { class: "err", text: "error" }) : null,
            result ? null : el("span", { text: "pending" })),
          el("pre", { text: JSON.stringify(call.arguments, null, 2) + (result ? "\n\n" + result.content : "") })));
      }
    }
  }
  if (session.waiting) {
    nodes.push(el("div", { class: "notice" }, el("span", { text: "The agent is waiting for your approval to run a tool." }),
      el("button", { type: "button", class: "primary", text: "Review", onclick: () => show("approvals") })));
  } else if (session.busy) {
    nodes.push(el("div", { class: "thinking", text: "Working…" }));
  }
  if (!nodes.length) nodes.push(el("div", { class: "empty", text: "Describe the change you want. The agent works in its own worktree; you review the diff and approve before anything is pushed." }));
  const signature = JSON.stringify([session.messages.length, session.busy, session.waiting]);
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  box.replaceChildren(...nodes);
  if (atBottom || signature !== state.lastMessages) box.scrollTop = box.scrollHeight;
  state.lastMessages = signature;
}

async function openSession(id) {
  state.current = id;
  show("chat");
  await loadSession();
  $("input").focus();
}

async function loadSession() {
  if (!state.current) {
    $("chat-title").textContent = "New chat";
    $("chat-sub").textContent = "Ask for a change; it is made in its own worktree and shipped as a PR only after you approve.";
    $("ship").disabled = $("show-diff").disabled = true;
    renderMessages({ messages: [], busy: false });
    return;
  }
  try {
    const session = await api("sessions/" + encodeURIComponent(state.current));
    const summary = (state.data && state.data.sessions.find((s) => s.id === state.current)) || {};
    $("chat-title").textContent = summary.title || state.current;
    $("chat-sub").textContent = session.branch ? `Branch ${session.branch}` : state.current;
    $("ship").disabled = $("show-diff").disabled = !session.shippable || session.busy;
    state.sessionBusy = session.busy || Boolean(session.waiting);
    renderMessages(session);
  } catch (error) { if (error.message !== "token") toast(error.message); }
}

async function send(event) {
  event.preventDefault();
  const text = $("input").value.trim();
  if (!text) return;
  $("send").disabled = true;
  try {
    const result = await api("sessions", { text, session: state.current || undefined });
    $("input").value = "";
    state.current = result.session;
    await refresh();
  } catch (error) {
    toast(error.message);
    if (/Setup/.test(error.message)) show("setup");
  } finally { $("send").disabled = false; }
}

async function ship() {
  if (!state.current) return;
  const title = prompt("Pull request title (empty: the first request of this chat)", "");
  if (title === null) return;
  try {
    await api("sessions/" + encodeURIComponent(state.current) + "/ship", { title });
    toast("Committing and testing; the PR waits for your approval under Approvals.");
    refresh();
  } catch (error) { toast(error.message); }
}

// --- diffs ---------------------------------------------------------------------------

function showDiff(title, text) {
  $("diff-title").textContent = title;
  const lines = (text || "No changes.").split("\n").map((line) => {
    const kind = line.startsWith("diff --git") ? "file" : line.startsWith("@@") ? "hunk"
      : line.startsWith("+") && !line.startsWith("+++") ? "add" : line.startsWith("-") && !line.startsWith("---") ? "del" : "";
    return el("span", { class: kind, text: line || " " });
  });
  $("diff-body").replaceChildren(...lines);
  $("diff-dialog").showModal();
}

async function showSessionDiff() {
  try { showDiff("Changes in this chat", (await api("sessions/" + encodeURIComponent(state.current) + "/diff")).diff); }
  catch (error) { toast(error.message); }
}

async function showApprovalDiff(approval) {
  try { showDiff(approval.title, (await api("approvals/" + approval.id + "/diff")).diff); }
  catch (error) { toast(error.message); }
}

// --- setup ---------------------------------------------------------------------------

async function saveSetup(event) {
  event.preventDefault();
  const status = $("setup-status");
  status.className = "status";
  status.textContent = "Checking the key with the provider…";
  try {
    const result = await api("setup", { provider: $("setup-provider").value, api_key: $("setup-key").value,
                                        model: $("setup-model").value });
    $("setup-key").value = "";
    $("setup-models").replaceChildren(...result.models.map((m) => el("option", { value: m })));
    status.className = "status ok";
    status.textContent = result.setup.ready ? `Ready: ${result.setup.chat.provider} · ${result.setup.chat.model}` : "Key saved.";
    refresh();
  } catch (error) {
    status.className = "status bad";
    status.textContent = error.message;
  }
}

// --- loop ----------------------------------------------------------------------------

async function refresh() {
  try {
    state.data = await api("state");
    render();
    if (state.view === "chat") await loadSession();
  } catch (error) { if (error.message !== "token") toast(error.message); }
}

function schedule() {
  const busy = state.sessionBusy || (state.data && state.data.sessions.some((s) => s.busy));
  setTimeout(async () => { await refresh(); schedule(); }, busy ? 1500 : 4000);
}

function main() {
  state.token = readToken();
  if (!state.token) { $("gate").hidden = false; return; }
  $("composer").addEventListener("submit", send);
  $("input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
  });
  $("new-chat").addEventListener("click", () => { state.current = null; show("chat"); loadSession(); $("input").focus(); });
  $("nav-approvals").addEventListener("click", () => show("approvals"));
  $("nav-activity").addEventListener("click", () => show("activity"));
  $("nav-setup").addEventListener("click", () => show("setup"));
  $("ship").addEventListener("click", ship);
  $("show-diff").addEventListener("click", showSessionDiff);
  $("diff-close").addEventListener("click", () => $("diff-dialog").close());
  $("setup-form").addEventListener("submit", saveSetup);
  refresh().then(() => {
    if (state.data && !state.data.setup.ready) show("setup");
    else show("chat");
    loadSession();
  });
  schedule();
}

main();
