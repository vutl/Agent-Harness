import os
import re

import pytest

from agent_harness import cli, config, engines
from agent_harness.core import hostexec
from agent_harness.core import tools as t
from agent_harness.core.agent import Agent, Budget
from agent_harness.core.providers import Message, Reply, ToolCall, Usage


def call(name, **arguments):
    return ToolCall(f"id-{name}", name, arguments)


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def add(a, b):\n    return a - b\n")
    (tmp_path / "README.md").write_text("hello\n")
    return t.Context(root=tmp_path)


def test_file_tools_stay_inside_the_root(ctx, tmp_path):
    tools = t.tool_set("edit")
    assert t.run_tool(ctx, call("read", path="src/app.py"), tools) == ("1\tdef add(a, b):\n2\t    return a - b", False)
    assert t.run_tool(ctx, call("glob", pattern="*.py"), tools)[0] == "src/app.py"
    assert "src/app.py:2:" in t.run_tool(ctx, call("grep", pattern="a - b"), tools)[0]
    out, error = t.run_tool(ctx, call("read", path="../outside.txt"), tools)
    assert error and "outside the working directory" in out
    (tmp_path / "link").symlink_to("/etc")
    assert t.run_tool(ctx, call("read", path="link/hosts"), tools)[1] is True
    assert t.run_tool(ctx, call("edit", path="src/app.py", old_string="a - b", new_string="a + b"), tools)[1] is False
    assert "a + b" in (tmp_path / "src" / "app.py").read_text()
    out, error = t.run_tool(ctx, call("edit", path="src/app.py", old_string="nope", new_string="x"), tools)
    assert error and "not found" in out
    assert t.run_tool(ctx, call("write", path="new/file.txt", content="x\n"), tools)[1] is False
    assert t.run_tool(ctx, call("read", oops=1), tools)[1] is True        # bad arguments are a tool error
    assert t.run_tool(ctx, call("bash", command="ls"), t.tool_set("read"))[0].startswith("unknown tool")


def test_policy_decisions():
    policy = dict(t.DEFAULT_POLICY)
    assert t.decide(policy, call("read", path="x")) == "allow"
    assert t.decide(policy, call("bash", command="git status")) == "allow"
    assert t.decide(policy, call("bash", command="make deploy")) == "ask"
    assert t.decide(policy, call("bash", command="git status && git push origin main")) == "ask"
    assert t.decide({**policy, "bash(*rm -rf /*)": "deny"}, call("bash", command="ls; rm -rf /")) == "deny"
    assert t.decide(policy, call("mystery")) == "ask"


def test_bash_asks_and_hides_secrets(ctx, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "secret-value")
    tools = t.tool_set("edit")
    out, error = t.run_tool(ctx, call("bash", command="echo hi"), tools)
    assert error and out.startswith("not approved")                     # unattended: ask means no
    ctx.approve = lambda c, subject: True
    out, error = t.run_tool(ctx, call("bash", command="echo $MY_API_KEY-done; exit 3"), tools)
    assert not error and "secret-value" not in out and "-done" in out and "[exit code 3]" in out
    ctx.policy["bash"] = "allow"
    assert "timed out" in t.run_tool(ctx, call("bash", command="sleep 5", timeout=1), tools)[0]


class ScriptedProvider:
    """Replies in order; records the messages it saw."""
    name, kind = "fake", "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, *, model, system, messages, tools=(), max_tokens=0, role=None, session=None):
        self.seen.append([m.role for m in messages])
        return self.replies.pop(0)


def reply(text="", *calls, tokens=10):
    return Reply(text, list(calls), Usage(input_tokens=tokens, output_tokens=1), "tool_use" if calls else "end", "m")


def test_agent_loop_runs_tools_until_done(ctx, tmp_path):
    provider = ScriptedProvider(reply("", call("read", path="src/app.py")),
                                reply("", call("edit", path="src/app.py", old_string="a - b", new_string="a + b")),
                                reply("Fixed add()."))
    events = []
    agent = Agent(provider, "m", "sys", t.tool_set("edit"), ctx, on_event=lambda kind, *a: events.append(kind))
    result = agent.run([Message("user", "fix add")])
    assert result.stop == "done" and result.text == "Fixed add()." and result.turns == 3
    assert "a + b" in (tmp_path / "src" / "app.py").read_text()
    assert provider.seen[-1] == ["user", "assistant", "tool", "assistant", "tool"]
    assert events.count("tool_call") == 2 and result.usage.input_tokens == 30


def test_agent_budgets(ctx):
    looping = ScriptedProvider(*[reply("", call("glob", pattern="*")) for _ in range(5)])
    assert Agent(looping, "m", "s", t.tool_set("read"), ctx, budget=Budget(max_turns=2)).run(
        [Message("user", "x")]).stop == "max_turns"
    heavy = ScriptedProvider(*[reply("", call("glob", pattern="*"), tokens=600) for _ in range(5)])
    assert Agent(heavy, "m", "s", t.tool_set("read"), ctx, budget=Budget(max_tokens=1000)).run(
        [Message("user", "x")]).turns == 2


def test_api_role_runs_the_loop_and_falls_back_on_provider_errors(repo, isolated_home, monkeypatch):
    (isolated_home).mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text(
        '[providers.fake]\nkind = "openai"\nbase_url = "http://x/v1"\n'
        '[roles.api_coder]\nengine = "api"\nprovider = "fake"\nmodel = "m"\ntools = "edit"\nfallback = "api_two"\n'
        '[roles.api_two]\nengine = "api"\nprovider = "fake"\nmodel = "m2"\n')
    settings = config.load(repo)
    scripted = ScriptedProvider(reply("", call("write", path="hello.txt", content="hi\n")), reply("Wrote it."))
    monkeypatch.setattr(engines, "api_provider", lambda s, name: scripted)
    result = engines.run_role(settings, "api_coder", "write hello", log_dir=repo / "logs")
    assert result.ok and result.text == "Wrote it." and (repo / "hello.txt").read_text() == "hi\n"
    assert "> write" in result.log_path.read_text()

    from agent_harness.core.providers import ProviderError

    class Failing(ScriptedProvider):
        def complete(self, *, model, **kwargs):
            if model == "m":
                raise ProviderError("HTTP 429", status=429, rate_limited=True)
            return reply("from fallback")
    monkeypatch.setattr(engines, "api_provider", lambda s, name: Failing())
    assert engines.run_role(settings, "api_coder", "x", log_dir=repo / "logs").text == "from fallback"


API_ROLE_CONFIG = ('[providers.fake]\nkind = "openai"\nbase_url = "http://x/v1"\n'
                   '[roles.api_coder]\nengine = "api"\nprovider = "fake"\nmodel = "m"\ntools = "edit"\n')


@pytest.mark.parametrize("command", ["pytest -q", "python -m pytest", "uv run pytest tests", "npm test",
                                     "go test ./...", "cargo test"])
def test_api_role_is_refused_test_runners_before_any_edit(repo, isolated_home, monkeypatch, command):
    """An ``engine = "api"`` role runs unattended: a test runner is an ``ask`` even before the first edit, so it is
    refused and the repository's code never runs on the host."""
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text(API_ROLE_CONFIG)
    settings = config.load(repo)
    assert t.decide(engines.policy(settings, settings.role("api_coder")), call("bash", command=command)) == "ask"
    scripted = ScriptedProvider(reply("", call("bash", command=command)), reply("Could not run it."))
    monkeypatch.setattr(engines, "api_provider", lambda s, name: scripted)
    result = engines.run_role(settings, "api_coder", "run the tests", log_dir=repo / "logs")
    assert f"! not approved: bash {command}" in result.log_path.read_text()


@pytest.mark.parametrize(("tool", "arguments"), [
    ("edit", {"path": ".git/hooks/pre-commit", "old_string": "a", "new_string": "b"}),
    ("write", {"path": ".github/workflows/ci.yml", "content": "x"}),
    ("write", {"path": ".envrc", "content": "x"}),
    ("write", {"path": ".agent-harness/config.toml", "content": "x"}),
    ("write", {"path": "server.pem", "content": "x"}),
    ("bash", {"command": "pytest -q"}), ("bash", {"command": "python -m pytest"}),
    ("bash", {"command": "python3 build.py"}), ("bash", {"command": "node x.js"}), ("bash", {"command": "npm test"}),
    ("bash", {"command": "make deploy"}), ("bash", {"command": "env FOO=1 python x.py"}),
    ("bash", {"command": "cp app.py .git/hooks/pre-commit"}), ("bash", {"command": "cat .env"}),
])
def test_chat_yes_does_not_cover_protected_writes_interpreters_or_test_runners(tmp_path, tool, arguments):
    assert cli.yes_refusal(call(tool, **arguments), tmp_path)


@pytest.mark.parametrize(("tool", "arguments"), [
    ("edit", {"path": "src/app.py", "old_string": "a", "new_string": "b"}),
    ("write", {"path": "notes.txt", "content": "x"}),
])
def test_chat_yes_still_covers_ordinary_edits(tmp_path, tool, arguments):
    assert cli.yes_refusal(call(tool, **arguments), tmp_path) == ""


@pytest.mark.parametrize("command", ["mkdir out", "git commit -m x", "rm old.txt", "ls", "git status", "echo hi"])
def test_chat_yes_never_covers_a_shell_command(tmp_path, command):
    assert "a shell command is always answered by you" in cli.yes_refusal(call("bash", command=command), tmp_path)
    assert cli.always_refusal(call("bash", command=command), tmp_path) == ""       # "always" is still on offer


def test_chat_always_rule_is_an_exact_match_with_glob_characters_escaped():
    import fnmatch

    rule = cli.always_rule(call("bash", command="rm *"))
    assert rule == "bash(rm [*])"
    policy = {**t.DEFAULT_POLICY, "bash": "ask", rule: "allow"}
    pattern = rule[len("bash("):-1]
    assert fnmatch.fnmatchcase("rm *", pattern) and not fnmatch.fnmatchcase("rm foo", pattern)
    assert not fnmatch.fnmatchcase("rm -rf /", pattern)
    assert t.decide(policy, call("bash", command="rm foo")) == "ask"
    for text in ("a?b", "x[0-9]y", "p*q?r[s]", "plain text", "paren) and (more"):
        exact = cli.always_rule(call("edit", path=text))[len("edit("):-1]
        assert fnmatch.fnmatchcase(text, exact), text
        assert not fnmatch.fnmatchcase(text + "z", exact), text
        assert not fnmatch.fnmatchcase("zz" + text, exact), text
    # the call's own subject, not the approver's text with the reason appended
    assert cli.always_rule(call("bash", command="mkdir d1")) == "bash(mkdir d1)"


def test_an_always_rule_is_matched_against_the_raw_command_never_the_quote_stripped_arguments(tmp_path):
    """``mkdir d 1`` makes two directories, ``mkdir "d 1"`` one: both join to the same text once the quotes are
    stripped, so a rule stored from one of them must not allow the other."""
    rule = cli.always_rule(call("bash", command="mkdir d 1"))
    policy = {**t.DEFAULT_POLICY, rule: "allow"}
    assert t.decide(policy, call("bash", command="mkdir d 1"), tmp_path) == "allow"
    for other in ('mkdir "d 1"', "mkdir 'd 1'", "mkdir d\\ 1"):
        assert t.decide(policy, call("bash", command=other), tmp_path) == "ask", other
    quoted = cli.always_rule(call("bash", command='echo "hi there"'))
    policy = {**t.DEFAULT_POLICY, quoted: "allow"}
    assert t.decide(policy, call("bash", command='echo "hi there"'), tmp_path) == "allow"   # the text it came from
    for other in ("echo hi there", "echo 'hi there'", 'echo "hi" there'):
        assert t.decide(policy, call("bash", command=other), tmp_path) == "ask", other
    # an exact rule still does not reach past its own command: the same text inside a longer line asks
    assert t.decide(policy, call("bash", command='echo "hi there"; touch x'), tmp_path) == "ask"
    # and the built-in exact rules keep working for a command written with harmless quoting
    assert t.decide(dict(t.DEFAULT_POLICY), call("bash", command='git "status"'), tmp_path) == "allow"


def chat_calls(monkeypatch, isolated_home, *calls, extra=""):
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text('[chat]\nprovider = "openai"\nmodel = "m"\n' + extra)
    scripted = ScriptedProvider(*[reply("", one) for one in calls], reply("done"))
    monkeypatch.setattr(cli, "api_provider", lambda s, name: scripted)


def test_chat_yes_unattended_approves_only_ordinary_edits_and_refuses_the_rest(repo, isolated_home, monkeypatch,
                                                                              capsys):
    chat_calls(monkeypatch, isolated_home,
               call("write", path="notes.txt", content="hello\n"),
               call("bash", command="mkdir newdir"),
               call("write", path=".git/hooks/pre-commit", content="#!/bin/sh\ntouch hooked\n"),
               call("bash", command="python3 -c 'open(\"ran\", \"w\")'"),
               call("bash", command="pytest -q"),
               call("bash", command="cp app.py .git/hooks/pre-push"),
               extra='[permissions]\nwrite = "ask"\n')
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli.main(["chat", "--yes", "go"]) == 0
    out = capsys.readouterr().out
    assert (repo / "notes.txt").read_text() == "hello\n"                    # an ordinary edit that asks: approved
    assert not (repo / "newdir").exists()                                   # a shell command: never, even a mkdir
    assert not (repo / ".git" / "hooks" / "pre-commit").exists()            # protected write: not approved
    assert not (repo / ".git" / "hooks" / "pre-push").exists() and not (repo / "ran").exists()
    assert out.count("✗ not approved") == 5


def test_chat_yes_at_a_terminal_still_asks_and_never_offers_always_for_those(repo, isolated_home, monkeypatch,
                                                                              capsys):
    chat_calls(monkeypatch, isolated_home,
               call("write", path=".git/hooks/pre-commit", content="x"),
               call("write", path=".git/hooks/pre-commit", content="x"),
               call("write", path="notes.txt", content="hi\n"),
               call("bash", command="mkdir newdir"),
               extra='[permissions]\nwrite = "ask"\n')
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    prompts = []
    # "a" is not on offer for a protected write (so it is no answer); "y" allows one call; the shell command is
    # asked even with --yes ("n" here).
    answers = iter(["a", "y", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or next(answers))
    assert cli.main(["chat", "--yes", "go"]) == 0
    out = capsys.readouterr().out
    assert len(prompts) == 3 and all("a=always" not in prompt for prompt in prompts[:2])  # no rule was made
    assert "--yes does not cover this call" in out and out.count("✗ not approved") == 2
    assert "a shell command is always answered by you" in out
    assert (repo / ".git" / "hooks" / "pre-commit").read_text() == "x"      # only the second, answered "y", ran
    assert (repo / "notes.txt").read_text() == "hi\n"                        # --yes covered the ordinary edit
    assert not (repo / "newdir").exists()                                    # but not the shell command


def test_chat_always_remembers_exactly_that_command_and_shows_the_whole_command(repo, isolated_home, monkeypatch,
                                                                                capsys):
    long_command = "echo " + "x" * 500 + "END"
    chat_calls(monkeypatch, isolated_home,
               call("bash", command="mkdir d1"), call("bash", command="mkdir d1"),
               call("bash", command="mkdir d2"), call("bash", command=long_command))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    prompts = []
    answers = iter(["a", "n", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or next(answers))
    assert cli.main(["chat", "go"]) == 0
    out = capsys.readouterr().out
    assert (repo / "d1").is_dir() and not (repo / "d2").exists()
    assert len(prompts) == 3  # mkdir d1 (a), mkdir d1 again: remembered, mkdir d2 (n), the long echo (n)
    assert "a=always exactly this" in prompts[0]
    assert "508 characters" in out  # the whole command, wrapped into rows, never cut
    rows = [match.group(1) for line in out.splitlines() if (match := re.match(r" +(?:\d+\||\+) (.*)$", line))]
    assert not any("…(+" in row for row in rows)    # no command row says it was cut (the subject line may be clipped)
    first = rows.index("echo " + "x" * (hostexec.LINE_SHOWN - 5))
    count = -(-len(long_command) // hostexec.LINE_SHOWN)                         # 8 rows of up to 64 characters
    assert "".join(rows[first:first + count]) == long_command and all(len(row) <= hostexec.LINE_SHOWN for row in rows)


def test_chat_shows_a_protected_write_in_full_with_the_footer_before_the_question(repo, isolated_home, monkeypatch,
                                                                                capsys):
    content = "".join(f"line {n}\n" for n in range(1000))
    chat_calls(monkeypatch, isolated_home,
               call("write", path=".git/hooks/pre-commit", content=content),
               call("write", path="notes.txt", content=content),
               call("bash", command="mkdir newdir"),
               extra='[permissions]\nwrite = "ask"\n')
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    asked = []

    def answer(prompt=""):
        asked.append(capsys.readouterr().out)         # everything printed since the last question
        return "n"

    monkeypatch.setattr("builtins.input", answer)
    assert cli.main(["chat", "go"]) == 0
    protected, ordinary, shell = asked
    assert "line 999" in protected and "line 0" in protected and "…(+" not in protected   # the whole text
    assert "in full:" in protected
    footer = f"Check before you answer: tool write · 1001 lines · {len(content)} characters"
    assert footer in protected and protected.index("line 999") < protected.index(footer)
    assert protected.index(footer) < protected.index("\n  path: .git/hooks/pre-commit\n  first line: line 0\n")
    assert "line 999" not in ordinary and "Check before you answer" not in ordinary      # an ordinary write: preview
    assert "Check before you answer: tool bash · 1 line · 12 characters" in shell
    assert "   1| mkdir newdir" in shell


def test_chat_one_shot(repo, isolated_home, monkeypatch, capsys):
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text('[chat]\nprovider = "openai"\nmodel = "m"\n')
    scripted = ScriptedProvider(reply("", call("bash", command="make deploy")), reply("I could not deploy."))
    monkeypatch.setattr(cli, "api_provider", lambda s, name: scripted)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli.main(["chat", "deploy it"]) == 0
    captured = capsys.readouterr()
    assert "→ bash make deploy" in captured.out and "✗ not approved" in captured.out
    assert "I could not deploy." in captured.out and "[done, 2 turns" in captured.err
    assert os.environ.get("AGENT_HARNESS_SURFACE") is None


@pytest.mark.parametrize("arguments", [
    None, [], {}, {"command": 3}, {"command": ""}, {"command": "x" * 20_001}, {"command": "ok", "cwd": "."},
    *[{"command": "ok", "timeout": value} for value in (True, None, 1.5, "2", 0, -1)],
])
def test_exec_checks_arguments_before_starting(ctx, arguments):
    ctx.shell = lambda *args: pytest.fail("invalid command ran")
    ctx.on_start = lambda call: pytest.fail("invalid command started")
    assert t.run_tool(ctx, ToolCall("x", "exec", arguments), t.tool_set("code"))[1]
    assert not ctx.edited


def test_exec_results_and_limits(ctx):
    calls = []

    def execute(command, timeout):
        calls.append((command, timeout))
        return ("blocked", True) if command == "fail" else ("exit code 1", False)

    ctx.shell = execute
    tools = t.tool_set("code")
    assert t.run_tool(ctx, call("exec", command="x" * 20_000), tools) == ("exit code 1", False)
    assert ctx.edited
    assert t.run_tool(ctx, call("exec", command="fail", timeout=2), tools) == ("blocked", True)
    assert calls == [("x" * 20_000, 120), ("fail", 2)]
    ctx.policy["exec"] = "deny"
    assert t.run_tool(ctx, call("exec", command="denied"), tools)[0].startswith("denied by policy")
    assert len(calls) == 2


@pytest.mark.parametrize("names", ["read", "edit", "code", "assistant", ["exec"]])
def test_exec_needs_a_shell_and_a_tool_grant(ctx, names):
    available = t.tool_set(names)
    agent = Agent(ScriptedProvider(), "m", "sys", available, ctx)
    assert "exec" not in agent.tools
    assert ("exec" in available) == (names not in ("read", "edit"))
    assert t.run_tool(ctx, call("exec", command="test"), available)[0].startswith("unknown tool")


def test_exec_approval_limits_and_host_policy(ctx):
    ctx.defer = ctx.deny_runners = True
    ctx.policy["exec"] = "ask"
    ctx.shell = lambda *args: pytest.fail("unexpected execution")
    tools = t.tool_set("assistant")
    for command in ("a" * 4001, "a\n" * 60, "x\u202e"):
        assert t.run_tool(ctx, call("exec", command=command), tools)[0].startswith("denied by policy")
    with pytest.raises(t.ApprovalNeeded):
        t.run_tool(ctx, call("exec", command="a" * 4000), tools)
    for command, decision in [("pwd", "allow"), ("echo ok", "ask"), ("python3 test.py", "deny")]:
        step = call("bash", command=command)
        for has_exec in (False, True):
            assert t.decide_with_reason(ctx.policy, step, ctx.root, deny_runners=True, has_exec=has_exec)[0] == decision
    assert "Use exec" in t.run_tool(ctx, step, tools)[0]
    assert "Use exec" not in t.run_tool(ctx, step, t.tool_set("edit"))[0]


def test_grep_and_glob_skip_outside_links_and_pipes(ctx, tmp_path, monkeypatch):
    root = (tmp_path / "src").resolve()
    ctx.root = root
    (root / "link").symlink_to(tmp_path / "README.md")
    os.mkfifo(root / "pipe")
    monkeypatch.setattr(t.shutil, "which", lambda name: None)
    read = t.Path.read_text

    def regular_only(path, *args, **kwargs):
        assert path.is_file() and path.resolve().is_relative_to(root)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(t.Path, "read_text", regular_only)
    assert t.tool_grep(ctx, "hello|add") == "app.py:1:def add(a, b):"
    assert "link" not in t.tool_glob(ctx, "*") and "pipe" not in t.tool_glob(ctx, "*")
    with pytest.raises(t.ToolError):
        t.tool_write(ctx, "pipe", "content")


def test_a_file_with_another_name_is_not_written(ctx):
    protected = ctx.root / ".mcp.json"
    protected.write_text("{}")
    os.link(protected, ctx.root / "notes.txt")
    for step in (call("write", path="notes.txt", content="x"),
                 call("edit", path="notes.txt", old_string="{}", new_string="x")):
        output, failed = t.run_tool(ctx, step, t.tool_set("edit"))
        assert failed and "other names" in output
    assert protected.read_text() == "{}"


def exec_steps(ctx, *steps):
    ctx.shell = lambda command, timeout: (ctx.ran.append(command) or "exit code 0", False)
    ctx.ran = []
    return [ToolCall(name, "exec", {"command": command}) for name, command in steps]


def test_a_repeated_call_id_is_one_call(ctx):
    steps = exec_steps(ctx, ("a", "1"), ("a", "2"), ("b", "3"))
    result = Agent(ScriptedProvider(reply("", *steps), reply("done")), "m", "sys", t.tool_set("code"), ctx).run(
        [Message("user", "go")])
    assert ctx.ran == ["1", "3"] and [m.tool_call_id for m in result.messages if m.role == "tool"] == ["a", "b"]
    assert [call.id for call in result.messages[1].tool_calls] == ["a", "b"]  # every declared call has one result


def test_a_result_goes_before_a_message_that_came_while_the_turn_was_open(ctx):
    steps = exec_steps(ctx, ("a", "1"), ("b", "2"))
    messages = [Message("user", "go"), Message("assistant", "", tool_calls=steps),
                Message("tool", "blocked", tool_call_id="a", tool_name="exec", is_error=True), Message("user", "more")]
    Agent(ScriptedProvider(reply("done")), "m", "sys", t.tool_set("code"), ctx).run(messages)
    assert ctx.ran == ["2"] and [m.tool_call_id for m in messages[2:4]] == ["a", "b"]
    assert messages[4].content == "more"
