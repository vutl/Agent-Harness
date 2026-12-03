"""The reusable agent core, importable without the coding pipeline.

The names below are the stable library API (see docs/LIBRARY.md). From 0.4 on they change only
with a minor version bump, listed in the changelog section of docs/LIBRARY.md; anything not listed
here (module internals, the CLI, ``serve``, ``web``) may change in any release.
"""

from .agent import Agent, Budget, Result
from .events import MAX_ATTEMPTS, Event, EventStore
from .memory import Memory, MemoryError
from .providers import (
    AnthropicProvider,
    GeminiProvider,
    Message,
    OpenAIProvider,
    Provider,
    ProviderError,
    Reply,
    ToolCall,
    ToolSpec,
    Usage,
    make_provider,
)
from .session import SessionStore, compact
from .tools import DEFAULT_POLICY, ApprovalNeeded, Context, ToolError, decide, describe, tool_set
from .usage import Ledger
from .worker import Handler, Worker

__all__ = [
    # events and the worker: inbox, timers, outbox, approvals
    "EventStore", "Event", "MAX_ATTEMPTS", "Worker", "Handler",
    # model providers
    "Provider", "make_provider", "AnthropicProvider", "OpenAIProvider", "GeminiProvider",
    "Message", "ToolCall", "ToolSpec", "Usage", "Reply", "ProviderError",
    # the agent loop and its tools
    "Agent", "Budget", "Result", "Context", "tool_set", "describe", "decide", "DEFAULT_POLICY",
    "ToolError", "ApprovalNeeded",
    # sessions, memory, usage
    "SessionStore", "compact", "Memory", "MemoryError", "Ledger",
]
