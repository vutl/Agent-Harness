import json

import pytest

from agent_harness.core import providers as p
from agent_harness.core.usage import Ledger


@pytest.mark.parametrize(("header", "delta"), [("45", 45), ("Fri, 15 Jan 2027 08:00:00 GMT", 120), ("bad", None)])
def test_terminal_retry_after_is_provider_reset(monkeypatch, header, delta):
    from email.utils import parsedate_to_datetime

    now = parsedate_to_datetime("Fri, 15 Jan 2027 07:58:00 GMT").timestamp()
    monkeypatch.setattr(p.time, "time", lambda: now)
    monkeypatch.setattr(p.time, "sleep", lambda seconds: None)
    calls = []

    def transport(*args):
        calls.append(args)
        return 429, {"error": "limited"}, {"rEtRy-AfTeR": "2" if len(calls) == 1 else header}

    provider = p.GeminiProvider("test", base_url="https://example.invalid", retries=1, transport=transport)
    with pytest.raises(p.ProviderError) as stop:
        provider.complete(model="test", system="", messages=[p.Message("user", "prompt")])
    assert len(calls) == 2 and stop.value.rate_limited
    assert stop.value.reset_at == (None if delta is None else now + delta)


TOOLS = [p.ToolSpec("write", "Write a file", {"type": "object", "properties": {"path": {"type": "string"}},
                                                "additionalProperties": False}),
         p.ToolSpec("read", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}})]
HISTORY = [p.Message("user", "fix the bug"),
           p.Message("assistant", "Reading.", tool_calls=[p.ToolCall("c1", "read", {"path": "a.py"})]),
           p.Message("tool", "print(1)", tool_call_id="c1", tool_name="read")]


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append((url, headers, json.loads(json.dumps(body))))
        status, data = self.responses.pop(0)
        return status, data, {"retry-after": "0"}


def test_anthropic_request_cache_breakpoints_and_stable_prefix():
    reply = {"content": [{"type": "text", "text": "Done."},
                         {"type": "tool_use", "id": "c2", "name": "write", "input": {"path": "a.py"}}],
             "stop_reason": "tool_use", "model": "m",
             "usage": {"input_tokens": 50, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 100,
                       "output_tokens": 20}}
    transport = FakeTransport((200, reply), (200, reply))
    provider = p.AnthropicProvider("anthropic", base_url="https://x", api_key="k", transport=transport)
    out = provider.complete(model="m", system="You are helpful.", messages=HISTORY[:1], tools=TOOLS)
    assert out.stop == "tool_use" and out.tool_calls[0].arguments == {"path": "a.py"}
    assert (out.usage.input_tokens, out.usage.cache_read_tokens, out.usage.cache_write_tokens) == (50, 900, 100)
    provider.complete(model="m", system="You are helpful.", messages=HISTORY, tools=TOOLS)
    (url, headers, first), (_, _, second) = transport.requests
    assert url == "https://x/v1/messages" and headers["x-api-key"] == "k"
    # tools sorted, breakpoints after tools, system and the newest message
    assert [t["name"] for t in first["tools"]] == ["read", "write"]
    assert "cache_control" in first["tools"][-1] and "cache_control" in first["system"][-1]
    assert "cache_control" in second["messages"][-1]["content"][-1]
    assert first["tools"] == second["tools"] and first["system"] == second["system"]
    assert second["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "c1", "content": "print(1)", "cache_control": {"type": "ephemeral"}}]}


def test_anthropic_groups_parallel_tool_results():
    messages = p.anthropic_messages([
        p.Message("assistant", "", tool_calls=[p.ToolCall("a", "read", {}), p.ToolCall("b", "read", {})]),
        p.Message("tool", "1", tool_call_id="a"), p.Message("tool", "boom", tool_call_id="b", is_error=True)])
    assert len(messages) == 2 and [b["tool_use_id"] for b in messages[1]["content"]] == ["a", "b"]
    assert messages[1]["content"][1]["is_error"] is True


def test_openai_request_and_cached_usage_normalisation():
    reply = {"model": "gpt", "choices": [{"finish_reason": "tool_calls", "message": {
        "content": None, "tool_calls": [{"id": "c9", "type": "function",
                                         "function": {"name": "read", "arguments": '{"path": "b.py"}'}}]}}],
             "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 800},
                       "completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 10}}}
    transport = FakeTransport((200, reply))
    provider = p.OpenAIProvider("openai", base_url="https://api.openai.com/v1", api_key="k", transport=transport,
                                cache_key=True)
    out = provider.complete(model="gpt", system="sys", messages=HISTORY, tools=TOOLS, session="s1")
    assert out.tool_calls == [p.ToolCall("c9", "read", {"path": "b.py"})] and out.stop == "tool_use"
    assert (out.usage.input_tokens, out.usage.cache_read_tokens, out.usage.reasoning_tokens) == (200, 800, 10)
    url, headers, body = transport.requests[0]
    assert url.endswith("/chat/completions") and headers["authorization"] == "Bearer k"
    assert body["prompt_cache_key"] == "s1" and body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"path": "a.py"}'
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "print(1)"}


def test_gemini_request_schema_and_thought_signature_round_trip():
    reply = {"modelVersion": "g", "candidates": [{"finishReason": "STOP", "content": {"parts": [
        {"text": "thinking", "thought": True},
        {"functionCall": {"name": "read", "args": {"path": "c.py"}}, "thoughtSignature": "sig"}]}}],
             "usageMetadata": {"promptTokenCount": 500, "cachedContentTokenCount": 400, "candidatesTokenCount": 9,
                               "thoughtsTokenCount": 4}}
    transport = FakeTransport((200, reply), (200, reply))
    provider = p.GeminiProvider("google", base_url="https://g", api_key="k", transport=transport)
    out = provider.complete(model="gemini-x", system="sys", messages=HISTORY[:1], tools=TOOLS)
    assert out.text == "" and out.tool_calls[0].meta == {"thoughtSignature": "sig"}
    assert (out.usage.input_tokens, out.usage.cache_read_tokens, out.usage.reasoning_tokens) == (100, 400, 4)
    url, headers, body = transport.requests[0]
    assert url == "https://g/v1beta/models/gemini-x:generateContent" and headers["x-goog-api-key"] == "k"
    assert "additionalProperties" not in json.dumps(body["tools"])
    history = [*HISTORY[:1], p.Message("assistant", "", tool_calls=out.tool_calls),
               p.Message("tool", "x = 1", tool_call_id=out.tool_calls[0].id, tool_name="read")]
    provider.complete(model="gemini-x", system="sys", messages=history, tools=TOOLS)
    contents = transport.requests[1][2]["contents"]
    assert contents[1]["parts"][0]["thoughtSignature"] == "sig"
    assert contents[2]["parts"][0]["functionResponse"] == {"name": "read", "response": {"result": "x = 1"}}


def test_retries_rate_limits_and_records_every_call(tmp_path, monkeypatch):
    monkeypatch.setattr(p.time, "sleep", lambda seconds: None)
    ledger = Ledger(tmp_path / "u.db")
    ok = {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}],
          "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    transport = FakeTransport((429, {"error": {"message": "slow down"}}), (200, ok),
                              (400, {"error": {"message": "bad model"}}))
    provider = p.OpenAIProvider("router", base_url="http://r/v1", transport=transport, ledger=ledger,
                                billing="subscription", surface="test", retries=2)
    assert provider.complete(model="m", system="", messages=[p.Message("user", "hi")], role="chat").text == "hi"
    with pytest.raises(p.ProviderError, match="HTTP 400: bad model") as error:
        provider.complete(model="m", system="", messages=[p.Message("user", "hi")])
    assert not error.value.retryable
    rows = ledger.rows()
    assert [(r["outcome"], r["route"], r["billing"], r["input_tokens"]) for r in rows] == [
        ("ok", "router", "subscription", 10), ("error", "router", "subscription", None)]
    assert "authorization" not in transport.requests[0][1]      # no key configured, no header


def test_make_provider_reads_keys_without_exposing_them(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('OTHER=1\nROUTER_KEY="secret"\n')
    provider = p.make_provider("router", {"kind": "openai", "base_url": "http://r/v1", "token_file": str(env),
                                          "token_key": "ROUTER_KEY", "billing": "subscription"})
    assert provider.api_key == "secret" and provider.billing == "subscription" and not provider.cache_key
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g")
    google = p.make_provider("google", {"kind": "gemini", "api_key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]})
    assert google.api_key == "g" and google.base_url == p.DEFAULT_URLS["gemini"]
    assert p.make_provider("openai", {"kind": "openai"}).cache_key is True
    with pytest.raises(ValueError):
        p.make_provider("x", {"kind": "cohere"})


def test_call_result_usage_in_provider_reported_usage():
    # Anthropic: uncached input, output, cached, total=None; explicit 0 preserved, missing stays None.
    anth_full = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "model": "m",
                 "usage": {"input_tokens": 0, "output_tokens": 12, "cache_read_input_tokens": 0}}
    anth_partial = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "model": "m",
                    "usage": {"input_tokens": 50, "output_tokens": 10}}
    anth = p.AnthropicProvider("a", base_url="https://x",
                               transport=FakeTransport((200, anth_full), (200, anth_partial)))
    assert anth.complete(model="m", system="", messages=[p.Message("user", "hi")]).reported_usage == {
        "input": 0, "output": 12, "cached": 0, "total": None,
    }
    assert anth.complete(model="m", system="", messages=[p.Message("user", "hi")]).reported_usage == {
        "input": 50, "output": 10, "cached": None, "total": None,
    }

    # OpenAI: uncached = prompt - cached when cached_tokens present else prompt; explicit 0 preserved.
    oai_cached = {"model": "g", "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                  "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                            "prompt_tokens_details": {"cached_tokens": 0}}}
    oai_missing = {"model": "g", "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                   "usage": {"prompt_tokens": 30, "completion_tokens": 5}}
    oai = p.OpenAIProvider("o", base_url="https://x", transport=FakeTransport((200, oai_cached), (200, oai_missing)))
    assert oai.complete(model="g", system="", messages=[p.Message("user", "hi")]).reported_usage == {
        "input": 100, "output": 20, "cached": 0, "total": 120,
    }
    assert oai.complete(model="g", system="", messages=[p.Message("user", "hi")]).reported_usage == {
        "input": 30, "output": 5, "cached": None, "total": None,
    }

    # Gemini: promptTokenCount - (cached or 0), candidatesTokenCount, cachedContentTokenCount, totalTokenCount.
    gem_full = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 0,
                                  "cachedContentTokenCount": 0, "totalTokenCount": 50}}
    gem_missing = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}]}
    gem = p.GeminiProvider("g", base_url="https://x", transport=FakeTransport((200, gem_full), (200, gem_missing)))
    assert gem.complete(model="g", system="", messages=[p.Message("user", "hi")]).reported_usage == {
        "input": 50, "output": 0, "cached": 0, "total": 50,
    }
    assert gem.complete(model="g", system="", messages=[p.Message("user", "hi")]).reported_usage == {
        "input": None, "output": None, "cached": None, "total": None,
    }
