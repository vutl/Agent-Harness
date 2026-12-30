"""Model providers for the harness's own agent loop, standard library only.

One internal format: ``Message`` / ``ToolCall`` / ``ToolSpec`` in, ``Reply`` with normalised
``Usage`` out. Usage counts uncached input separately from cache reads and writes, as in the usage
ledger. Adapters:

- ``anthropic``: Anthropic Messages API and Anthropic-compatible gateways. Cache breakpoints go
  after the tools, after the system prompt and on the newest message.
- ``openai``: OpenAI chat completions and OpenAI-compatible gateways (routers, OpenRouter, Ollama).
  Caching is automatic on a stable prefix; ``cache_key`` sends ``prompt_cache_key``.
- ``gemini``: Google Gemini ``generateContent``. Implicit caching on a stable prefix.

The prefix is kept byte-stable: tools sorted by name, system prompt first, nothing volatile before
the history.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Protocol

from .usage import Ledger

# (url, headers, body, timeout) -> (status, parsed JSON or {"error": text}, response headers)
Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, dict[str, Any], dict[str, str]]]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)   # provider data to send back (Gemini thoughtSignature)


@dataclass
class Message:
    """role: "user", "assistant" or "tool" (a tool result for ``tool_call_id``)."""
    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False


@dataclass
class Usage:
    input_tokens: int = 0          # uncached input
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0

    def add(self, other: Usage) -> None:
        for name in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def as_ledger(self) -> dict[str, int]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens, "cache_write_tokens": self.cache_write_tokens,
                "reasoning_tokens": self.reasoning_tokens}


def _empty_reported_usage() -> dict[str, int | None]:
    return {"input": None, "output": None, "cached": None, "total": None}


def _opt_int(mapping: dict[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    if value is None or isinstance(value, bool):
        return None
    return int(value)


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop: str            # "end", "tool_use", "max_tokens", "other"
    model: str
    reported_usage: dict[str, int | None] = field(default_factory=_empty_reported_usage)


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, status: int = 0, retryable: bool = False, rate_limited: bool = False,
                 reset_at: float | None = None):
        super().__init__(message)
        self.status, self.retryable, self.rate_limited = status, retryable, rate_limited
        self.reset_at = reset_at


class Provider(Protocol):
    name: str

    def complete(self, *, model: str, system: str, messages: list[Message], tools: list[ToolSpec] = (),
                 max_tokens: int = 4096, role: str | None = None, session: str | None = None) -> Reply: ...


def urllib_transport(url: str, headers: dict[str, str], body: dict[str, Any],
                     timeout: float) -> tuple[int, dict[str, Any], dict[str, str]]:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (configured URL)
            return response.status, json.loads(response.read() or b"{}"), dict(response.headers)
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"error": raw[:2000]}
        return error.code, parsed, dict(error.headers or {})
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ProviderError(f"{url}: {error}", retryable=True) from error


def _error_text(data: dict[str, Any]) -> str:
    error = data.get("error", data)
    if isinstance(error, dict):
        return str(error.get("message") or error)[:500]
    return str(error)[:500]


def _retry_after_reset(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        digits = value.replace(".", "", 1)
        if digits.isascii() and digits.isdigit():
            delay = float(value)
            return time.time() + delay if math.isfinite(delay) else None
        stamp = parsedate_to_datetime(value)
        return stamp.timestamp() if stamp.utcoffset() is not None else None
    except (ValueError, OverflowError, OSError):
        return None


class _Base:
    kind = ""

    def __init__(self, name: str, *, base_url: str, api_key: str = "", billing: str = "api",
                 ledger: Ledger | None = None, prices: dict[str, Any] | None = None, surface: str = "library",
                 project: str | None = None, timeout: float = 600, retries: int = 3,
                 transport: Transport | None = None, headers: dict[str, str] | None = None,
                 cache_key: bool = False):
        self.name, self.base_url, self.api_key = name, base_url.rstrip("/"), api_key
        self.billing, self.ledger, self.prices = billing, ledger, prices
        self.surface, self.project, self.timeout, self.retries = surface, project, timeout, retries
        self.transport = transport or urllib_transport
        self.extra_headers = headers or {}
        self.cache_key = cache_key

    # subclasses: _request(...) -> (url, headers, body); _parse(data, model) -> Reply

    def complete(self, *, model: str, system: str, messages: list[Message], tools: list[ToolSpec] = (),
                 max_tokens: int = 4096, role: str | None = None, session: str | None = None) -> Reply:
        tools = sorted(tools, key=lambda tool: tool.name)
        url, headers, body = self._request(model=model, system=system, messages=messages, tools=tools,
                                           max_tokens=max_tokens, session=session)
        started = time.time()
        outcome, reply = "error", None
        try:
            for attempt in range(self.retries + 1):
                try:
                    status, data, response_headers = self.transport(url, {**headers, **self.extra_headers}, body,
                                                                    self.timeout)
                except ProviderError:
                    if attempt == self.retries:
                        raise
                    time.sleep(min(30, 2 ** attempt + random.random()))
                    continue
                if status == 200:
                    reply = self._parse(data, model)
                    outcome = "ok"
                    return reply
                limited = status == 429
                retryable = limited or status >= 500 or status == 529
                wait = next((value for name, value in response_headers.items() if name.lower() == "retry-after"), None)
                if not retryable or attempt == self.retries:
                    outcome = "rate_limited" if limited else "error"
                    raise ProviderError(f"{self.name} {model}: HTTP {status}: {_error_text(data)}", status=status,
                                        retryable=retryable, rate_limited=limited,
                                        reset_at=_retry_after_reset(wait) if limited else None)
                time.sleep(min(60, float(wait)) if wait and wait.replace(".", "", 1).isdigit()
                           else min(30, 2 ** attempt + random.random()))
            raise ProviderError(f"{self.name} {model}: no response")
        finally:
            if self.ledger is not None:
                tokens = reply.usage.as_ledger() if reply else {}
                self.ledger.record(prices=self.prices, surface=self.surface, project=self.project, session=session,
                                   role=role, engine=self.kind, model=model, route=self.name, billing=self.billing,
                                   seconds=round(time.time() - started, 2), outcome=outcome, **tokens)

    def _request(self, **kwargs: Any) -> tuple[str, dict[str, str], dict[str, Any]]:
        raise NotImplementedError

    def _parse(self, data: dict[str, Any], model: str) -> Reply:
        raise NotImplementedError


# --- Anthropic -------------------------------------------------------------------

class AnthropicProvider(_Base):
    kind = "anthropic"

    def _request(self, *, model, system, messages, tools, max_tokens, session):
        cache = {"type": "ephemeral"}
        body: dict[str, Any] = {"model": model, "max_tokens": max_tokens,
                                "messages": anthropic_messages(messages)}
        if system:
            body["system"] = [{"type": "text", "text": system, "cache_control": cache}]
        if tools:
            body["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                             for t in tools]
            body["tools"][-1]["cache_control"] = cache
        if body["messages"]:
            # Rolling breakpoint on the newest message: the next turn reads everything before it.
            last = body["messages"][-1]["content"]
            if last:
                last[-1] = {**last[-1], "cache_control": cache}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        return f"{self.base_url}/v1/messages", headers, body

    def _parse(self, data, model):
        text = "".join(block.get("text", "") for block in data.get("content") or [] if block.get("type") == "text")
        calls = [ToolCall(block.get("id") or f"call_{uuid.uuid4().hex[:12]}", block["name"], block.get("input") or {})
                 for block in data.get("content") or [] if block.get("type") == "tool_use"]
        counts = data.get("usage") or {}
        reported_usage = {
            "input": _opt_int(counts, "input_tokens"),
            "output": _opt_int(counts, "output_tokens"),
            "cached": _opt_int(counts, "cache_read_input_tokens"),
            "total": None,
        }
        usage = Usage(input_tokens=int(counts.get("input_tokens") or 0),
                      output_tokens=int(counts.get("output_tokens") or 0),
                      cache_read_tokens=int(counts.get("cache_read_input_tokens") or 0),
                      cache_write_tokens=int(counts.get("cache_creation_input_tokens") or 0))
        stop = {"end_turn": "end", "stop_sequence": "end", "tool_use": "tool_use",
                "max_tokens": "max_tokens"}.get(data.get("stop_reason"), "other")
        return Reply(text, calls, usage, stop, data.get("model") or model, reported_usage=reported_usage)


def anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Consecutive tool results become one user turn, as the API requires."""
    result: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            block = {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}
            if message.is_error:
                block["is_error"] = True
            if result and result[-1]["role"] == "user" and all(b.get("type") == "tool_result"
                                                               for b in result[-1]["content"]):
                result[-1]["content"].append(block)
            else:
                result.append({"role": "user", "content": [block]})
        elif message.role == "assistant":
            content: list[dict[str, Any]] = [{"type": "text", "text": message.content}] if message.content else []
            content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                        for c in message.tool_calls]
            result.append({"role": "assistant", "content": content})
        else:
            result.append({"role": "user", "content": [{"type": "text", "text": message.content}]})
    return result


# --- OpenAI and compatible ---------------------------------------------------------

class OpenAIProvider(_Base):
    kind = "openai"

    def _request(self, *, model, system, messages, tools, max_tokens, session):
        chat: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        for message in messages:
            if message.role == "tool":
                chat.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
            elif message.role == "assistant":
                item: dict[str, Any] = {"role": "assistant", "content": message.content or None}
                if message.tool_calls:
                    item["tool_calls"] = [{"id": c.id, "type": "function",
                                           "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                                          for c in message.tool_calls]
                chat.append(item)
            else:
                chat.append({"role": "user", "content": message.content})
        body: dict[str, Any] = {"model": model, "messages": chat, "max_completion_tokens": max_tokens}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                                "parameters": t.parameters}} for t in tools]
        if self.cache_key and session:
            body["prompt_cache_key"] = session
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return f"{self.base_url}/chat/completions", headers, body

    def _parse(self, data, model):
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except ValueError:
                arguments = {"_unparsed": function.get("arguments")}
            calls.append(ToolCall(call.get("id") or f"call_{uuid.uuid4().hex[:12]}", function.get("name", ""),
                                  arguments if isinstance(arguments, dict) else {"value": arguments}))
        counts = data.get("usage") or {}
        prompt_tokens = _opt_int(counts, "prompt_tokens")
        cached_tokens = _opt_int(counts.get("prompt_tokens_details") or {}, "cached_tokens")
        uncached = None if prompt_tokens is None else max(0, prompt_tokens - (cached_tokens or 0))
        reported_usage = {
            "input": uncached,
            "output": _opt_int(counts, "completion_tokens"),
            "cached": cached_tokens,
            "total": _opt_int(counts, "total_tokens"),
        }
        cached = int((counts.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        usage = Usage(input_tokens=max(0, int(counts.get("prompt_tokens") or 0) - cached),
                      output_tokens=int(counts.get("completion_tokens") or 0), cache_read_tokens=cached,
                      reasoning_tokens=int((counts.get("completion_tokens_details") or {})
                                           .get("reasoning_tokens") or 0))
        stop = {"stop": "end", "tool_calls": "tool_use", "length": "max_tokens"}.get(choice.get("finish_reason"),
                                                                                     "other")
        if calls:
            stop = "tool_use"
        return Reply(message.get("content") or "", calls, usage, stop, data.get("model") or model,
                     reported_usage=reported_usage)


# --- Google Gemini ---------------------------------------------------------------

_GEMINI_SCHEMA_DROP = {"$schema", "additionalProperties", "$id", "$defs", "definitions", "examples", "default"}


def gemini_schema(schema: Any) -> Any:
    """Gemini accepts an OpenAPI subset of JSON Schema; drop the keys it rejects."""
    if isinstance(schema, dict):
        return {key: gemini_schema(value) for key, value in schema.items() if key not in _GEMINI_SCHEMA_DROP}
    if isinstance(schema, list):
        return [gemini_schema(item) for item in schema]
    return schema


class GeminiProvider(_Base):
    kind = "gemini"

    def _request(self, *, model, system, messages, tools, max_tokens, session):
        contents: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "tool":
                part = {"functionResponse": {"name": message.tool_name or "tool",
                                             "response": {"error" if message.is_error else "result":
                                                          message.content}}}
                if contents and contents[-1]["role"] == "user" and all("functionResponse" in p
                                                                         for p in contents[-1]["parts"]):
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
            elif message.role == "assistant":
                parts: list[dict[str, Any]] = [{"text": message.content}] if message.content else []
                parts += [{"functionCall": {"name": c.name, "args": c.arguments}, **c.meta}
                          for c in message.tool_calls]
                contents.append({"role": "model", "parts": parts})
            else:
                contents.append({"role": "user", "parts": [{"text": message.content}]})
        body: dict[str, Any] = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [{"functionDeclarations": [
                {"name": t.name, "description": t.description, "parameters": gemini_schema(t.parameters)}
                for t in tools]}]
        headers = {"x-goog-api-key": self.api_key}
        return f"{self.base_url}/v1beta/models/{model}:generateContent", headers, body

    def _parse(self, data, model):
        candidate = (data.get("candidates") or [{}])[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        calls = [ToolCall(part["functionCall"].get("id") or f"call_{uuid.uuid4().hex[:12]}",
                          part["functionCall"].get("name", ""), part["functionCall"].get("args") or {},
                          {"thoughtSignature": part["thoughtSignature"]} if part.get("thoughtSignature") else {})
                 for part in parts if "functionCall" in part]
        counts = data.get("usageMetadata") or {}
        prompt_tokens = _opt_int(counts, "promptTokenCount")
        cached_tokens = _opt_int(counts, "cachedContentTokenCount")
        uncached = None if prompt_tokens is None else max(0, prompt_tokens - (cached_tokens or 0))
        reported_usage = {
            "input": uncached,
            "output": _opt_int(counts, "candidatesTokenCount"),
            "cached": cached_tokens,
            "total": _opt_int(counts, "totalTokenCount"),
        }
        cached = int(counts.get("cachedContentTokenCount") or 0)
        usage = Usage(input_tokens=max(0, int(counts.get("promptTokenCount") or 0) - cached),
                      output_tokens=int(counts.get("candidatesTokenCount") or 0), cache_read_tokens=cached,
                      reasoning_tokens=int(counts.get("thoughtsTokenCount") or 0))
        stop = "tool_use" if calls else {"STOP": "end", "MAX_TOKENS": "max_tokens"}.get(
            candidate.get("finishReason"), "other")
        return Reply(text, calls, usage, stop, data.get("modelVersion") or model, reported_usage=reported_usage)


KINDS: dict[str, type[_Base]] = {"anthropic": AnthropicProvider, "openai": OpenAIProvider, "gemini": GeminiProvider}
DEFAULT_URLS = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com/v1",
                "gemini": "https://generativelanguage.googleapis.com"}


def read_key_file(path: Path, key: str) -> str:
    """``key`` from a KEY=value file such as a .env (never logged)."""
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == key:
            return value.strip().strip('"').strip("'")
    return ""


def resolve_key(config: dict[str, Any], root: Path | None = None) -> str:
    names = config.get("api_key_env") or []
    for name in [names] if isinstance(names, str) else names:
        if os.environ.get(name):
            return os.environ[name]
    if config.get("token_file"):
        path = Path(os.path.expanduser(config["token_file"]))
        if not path.is_absolute() and root is not None:
            path = root / path
        return read_key_file(path, config.get("token_key", ""))
    return ""


def make_provider(name: str, config: dict[str, Any], *, root: Path | None = None, **kwargs: Any) -> _Base:
    """A provider from a ``[providers.<name>]`` table: kind, base_url, api_key_env or token_file + token_key,
    billing, cache_key, headers."""
    kind = config.get("kind", "openai")
    if kind not in KINDS:
        raise ValueError(f"provider {name!r}: unknown kind {kind!r}; choose from {', '.join(KINDS)}")
    return KINDS[kind](name, base_url=config.get("base_url") or DEFAULT_URLS[kind],
                       api_key=resolve_key(config, root), billing=config.get("billing", "api"),
                       cache_key=bool(config.get("cache_key", kind == "openai" and not config.get("base_url"))),
                       headers=copy.deepcopy(config.get("headers") or {}), **kwargs)
