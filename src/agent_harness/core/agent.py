"""The agent loop: model turn → permitted tool calls → results → next turn, within a budget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .providers import Message, Provider, Reply, ToolCall, Usage
from .tools import ApprovalNeeded, Context, describe, run_tool

CODING_SYSTEM = """You are a careful coding agent working in {root}.
- Read the relevant code before changing it; prefer the smallest correct change.
- Use the edit tool for changes to existing files; never rewrite a whole file to change a few lines.
- Run the project's tests or a quick check when you can, and say what you ran.
- Never print, copy or commit secrets (.env files, keys, tokens).
- If an action is refused, do not retry it unchanged: choose another way or ask the user.
- Finish with a short summary: what changed, where, and how it was verified.
{rules}"""


def record_result(messages: list[Message], result: Message) -> bool:
    """Put a tool result in its turn: over the placeholder of a call that started (then True), else after the turn's
    other results, and so before a user message that came while the turn was open."""
    turn = max(i for i, message in enumerate(messages) if message.role == "assistant")
    place = turn + 1
    while place < len(messages) and messages[place].role == "tool":
        if messages[place].tool_call_id == result.tool_call_id:
            messages[place] = result
            return True
        place += 1
    messages.insert(place, result)
    return False


@dataclass
class Budget:
    max_turns: int = 40
    max_tokens: int | None = None      # input (all kinds) + output over the whole run


@dataclass
class Result:
    text: str
    messages: list[Message]
    usage: Usage
    turns: int
    stop: str                          # "done", "max_turns", "max_tokens", "approval"
    pending: ApprovalNeeded | None = None   # stop == "approval": the call waiting for the user


@dataclass
class Agent:
    provider: Provider
    model: str
    system: str
    tools: dict[str, Any]
    ctx: Context
    role: str | None = None
    session: str | None = None
    budget: Budget = field(default_factory=Budget)
    max_output: int = 8192
    on_event: Callable[..., None] | None = None

    def __post_init__(self) -> None:
        if self.ctx.shell is None and "exec" in self.tools:
            self.tools = {name: tool for name, tool in self.tools.items() if name != "exec"}

    def _emit(self, kind: str, *args: Any) -> None:
        if self.on_event:
            self.on_event(kind, *args)

    def run(self, messages: list[Message]) -> Result:
        """Continue the conversation in ``messages`` (mutated in place) until the model stops calling tools.

        A deferred run (``ctx.defer``) stops with ``stop="approval"`` at the first ``ask`` call: the
        caller saves ``messages`` and calls ``run`` again with the answer in ``ctx.approved`` (a pair of the call id
        and ``tools.call_hash``: it covers that exact call, once) or ``ctx.denied`` (call ids); the unanswered calls
        of that turn then run before the next model turn."""
        usage, turns, text = Usage(), 0, ""
        specs = describe(self.tools)
        try:
            self._answer_open_calls(messages)
        except ApprovalNeeded as pending:
            return Result(text, messages, usage, turns, "approval", pending)
        while True:
            if turns >= self.budget.max_turns:
                return Result(text, messages, usage, turns, "max_turns")
            reply: Reply = self.provider.complete(model=self.model, system=self.system, messages=messages,
                                                  tools=specs, max_tokens=self.max_output, role=self.role,
                                                  session=self.session)
            turns += 1
            usage.add(reply.usage)
            text = reply.text
            self._emit("reply", reply)
            calls: dict[str, ToolCall] = {}
            for call in reply.tool_calls:  # one result answers an id, so a repeated id is one call: the first
                calls.setdefault(call.id, call)
            messages.append(Message("assistant", reply.text, tool_calls=list(calls.values())))
            if not reply.tool_calls:
                return Result(text, messages, usage, turns, "done")
            try:
                self._answer_open_calls(messages)
            except ApprovalNeeded as pending:
                return Result(text, messages, usage, turns, "approval", pending)
            spent = (usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens + usage.output_tokens)
            if self.budget.max_tokens and spent >= self.budget.max_tokens:
                return Result(text, messages, usage, turns, "max_tokens")

    def _answer_open_calls(self, messages: list[Message]) -> None:
        """Run the last assistant turn's tool calls that have no result yet, in order."""
        last = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "assistant"), None)
        if last is None or not messages[last].tool_calls:
            return
        answered = {m.tool_call_id for m in messages[last + 1:] if m.role == "tool"}
        for call in messages[last].tool_calls:
            if call.id in answered:
                continue
            output, is_error = self._call(call)
            result = Message("tool", output, tool_call_id=call.id, tool_name=call.name, is_error=is_error)
            # An approved call or exec leaves a placeholder before it runs (``Context.on_start``). The real
            # result replaces it. A placeholder still there on reload counts as answered, so the call never runs twice.
            if record_result(messages, result):
                self._emit("started_call_answered", call)

    def _call(self, call: ToolCall) -> tuple[str, bool]:
        self._emit("tool_call", call)
        output, is_error = run_tool(self.ctx, call, self.tools)
        self._emit("tool_result", call, output, is_error)
        return output, is_error
