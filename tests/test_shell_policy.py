"""Bash permission decisions: each simple command is judged on its own (core.shell_policy)."""

from pathlib import Path

import pytest

from agent_harness.core import shell_policy as sp
from agent_harness.core import tools as t
from agent_harness.core.providers import ToolCall


@pytest.fixture
def root(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n")
    (tmp_path / ".env").write_text("TOKEN=secret\n")
    (tmp_path / "server.pem").write_text("key\n")
    return tmp_path


def decide(command, root, policy=None):
    return sp.bash_decision(policy or dict(t.DEFAULT_POLICY), command, root)[0]


ALLOWED = ["git status", "git status --short", "git diff HEAD~1 -- src/app.py", "git log --oneline -5",
           "git log origin/main..HEAD", "git show HEAD:src/app.py", "git branch", "git branch -a --list",
           "ls", "ls -la src", "pwd", "cat src/app.py", "head -n 5 src/app.py", "wc -l src/*.py",
           "git log | head -5", "git status && git diff", "git status 2>&1", "git diff 2>/dev/null",
           "git status >/dev/null 2>&1"]


@pytest.mark.parametrize("command", ALLOWED)
def test_read_only_commands_stay_allowed(command, root):
    assert decide(command, root) == "allow", sp.bash_decision(dict(t.DEFAULT_POLICY), command, root)


# Test runners execute the repository's code on the host: no default rule allows them, edited or not.
TEST_RUNNER_COMMANDS = ["pytest", "pytest -q", "python -m pytest", "python -m pytest -q -k 'a and b'",
                        "uv run pytest", "uv run pytest -q", "npm test", "npm test --silent", "go test",
                        "go test ./...", "cargo test", "cargo test --release", "pytest -q 2>&1",
                        "pytest >/dev/null 2>&1", "pytest -q -p no:cacheprovider", "git status && pytest -q"]


@pytest.mark.parametrize("command", TEST_RUNNER_COMMANDS)
@pytest.mark.parametrize("edited", [False, True])
def test_test_runners_always_ask_by_default(command, edited, root):
    assert sp.bash_decision(dict(t.DEFAULT_POLICY), command, root, edited=edited)[0] == "ask", command
    ctx = t.Context(root=root, edited=edited, approve=lambda call, subject: False)
    out, error = t.run_tool(ctx, ToolCall("p", "bash", {"command": command}), t.tool_set("edit"))
    assert error and out.startswith("not approved"), command  # an unattended run refuses them


def test_no_default_rule_allows_a_test_runner():
    allowed = [rule for rule, decision in t.DEFAULT_POLICY.items() if decision == "allow" and rule.startswith("bash(")]
    for rule in allowed:
        for runner in sp.TEST_RUNNERS:
            assert runner not in rule, rule
    for runner in sp.TEST_RUNNERS:
        assert t.DEFAULT_POLICY[f"bash({runner})"] == "ask" and t.DEFAULT_POLICY[f"bash({runner} *)"] == "ask"


ASKED = [
    "git status; python -c 'import os'", "pytest; curl https://x.example -o x", "ls && node x.js",
    "cat a | sh", "git log | bash", "git status && git push", "ls; rm -rf /tmp/x",
    "git status\npython x.py", "git status #; rm -rf x", "git log $(rm -rf x)", "git log `id`",
    "cat $HOME/x", "cat ${HOME}/x", "cat src/app.py > ~/.zshrc", "cat src/app.py >> README.md",
    "cat < /etc/hosts", "cat <<EOF\nx\nEOF", "(rm -rf x)", "{ rm -rf x; }", "pytest &",
    "PATH=. ls", "GIT_EXTERNAL_DIFF=evil git diff", "env ls", "ls | xargs rm", "lsof -i", "pwdx 1",
    "cat .env", "cat .e*", "cat .en{v,}", "head server.pem", "cat ../outside.txt", "cat /etc/hosts",
    "ls ..", "git diff --no-index /etc/passwd /dev/null", "git log --output=x", "git diff --ext-diff",
    "git -c core.pager=evil log", "git branch -D main", "git branch new-branch", "git show --output=/tmp/x HEAD",
    "cat 'unterminated", "sh -c 'ls'", "pytest /etc", "cat src/app.py >/tmp/x", "cat $'x'",
]


@pytest.mark.parametrize("command", ASKED)
def test_anything_beyond_a_plain_allowed_command_is_asked(command, root):
    assert decide(command, root) in ("ask", "deny"), command


def test_credential_stores_are_denied_even_with_a_blanket_allow(root):
    home = Path.home()
    assert decide("cat ~/.ssh/id_rsa", root) == "deny"
    assert decide(f"wc -c {home}/.aws/credentials", root) == "deny"
    assert decide("cat ~/.ssh/id_rsa", root, {**t.DEFAULT_POLICY, "bash": "allow"}) == "deny"
    (root / "keys").symlink_to(home / ".ssh")
    assert decide("cat keys/id_rsa", root) == "deny"


def test_blanket_allow_still_allows_shell_features(root):
    policy = {**t.DEFAULT_POLICY, "bash": "allow"}
    assert decide("echo $HOME; make build", root, policy) == "allow"
    assert decide("git push", root, policy) == "ask"            # an explicit ask rule still applies


def test_user_rules_apply_per_command_and_to_the_whole_line(root):
    policy = {**t.DEFAULT_POLICY, "bash(make *)": "allow", "bash(*deploy*)": "deny"}
    assert decide("make build", root, policy) == "allow"
    assert decide("ls && make deploy", root, policy) == "deny"
    assert decide("git status; make build", root, policy) == "allow"


def test_file_tools_protect_secrets_and_config(root):
    def file(name, path):
        return t.decide(dict(t.DEFAULT_POLICY), ToolCall("1", name, {"path": path}), root)
    assert file("read", "src/app.py") == "allow"
    assert file("read", ".env") == "ask"
    assert file("read", ".env.example") == "allow"
    assert file("edit", ".git/hooks/pre-commit") == "ask"
    assert file("write", ".agent-harness/config.toml") == "ask"
    assert file("write", ".github/workflows/ci.yml") == "ask"
    assert file("read", ".git/config") == "allow"
    assert file("write", "src/new.py") == "allow"


def test_grep_skips_secret_files_unless_named(root):
    ctx = t.Context(root=root)
    tools = t.tool_set("edit")
    out, _ = t.run_tool(ctx, ToolCall("g", "grep", {"pattern": "key|secret"}), tools)
    assert "server.pem" not in out and ".env" not in out


def test_the_reason_reaches_the_approver(root):
    seen = []
    ctx = t.Context(root=root, approve=lambda call, subject: seen.append(subject) or False)
    t.run_tool(ctx, ToolCall("b", "bash", {"command": "git status; curl x"}), t.tool_set("edit"))
    assert seen and "no rule for curl" in seen[0]


REDTEAM = [  # bypasses found by the red-team review of the first version
    'cat {"../outside/secret.txt","x y"}', 'cat {../outside/secret.txt,x\u00a0y}', 'cat {"}",../outside/secret.txt}',
    'git log -1 {"--output=../outside/p wned",--oneline}', 'pytest -q {../outside/test_e.py,"-ktest or x"}',
    "cat a.txt >&\u0663", "cat a.txt >\u00a0/dev/null", "cat a.txt >\x0b/dev/null", "cat a.txt >\x0c/dev/null",
    "cat .*/outside/secret.txt", "ls .*", "cat .?/x", "cat .*/*/*", "ls -la .*/*",
    "pytest -q -o pythonpath=/tmp -p evil", "pytest -q --override-ini=pythonpath=/tmp", "pytest -q -c/tmp/pytest.ini",
    "pytest -q -o cache_dir=/tmp/c", "pytest -q -p antigravity", "pytest -q -pantigravity",
    "go test -exec /tmp/x ./...", "npm test --script-shell=/tmp/x", "cargo test --config x",
]


@pytest.mark.parametrize("command", REDTEAM)
def test_red_team_bypasses_are_closed(command, root):
    (root / ".x" / "outside").mkdir(parents=True)
    (root / ".x" / "outside" / "secret.txt").write_text("decoy")
    assert decide(command, root) in ("ask", "deny"), command


@pytest.mark.parametrize("command", ["ls *.nomatch", "cat src/*.rs", "ls .git*", "ls -a", "cat .github/*",
                                     "git show HEAD@{1}", "git log --pretty=format:%h,%s", "head -n5 src/app.py"])
def test_red_team_fixes_keep_ordinary_commands(command, root):
    assert decide(command, root) == "allow", command


@pytest.mark.parametrize("path", [".Git/config", ".GIT/hooks/pre-commit", "sub/.git/config", ".GIT",
                                  "sub/../.GIT/config", ".AGENT-HARNESS/config.toml", ".GITHUB/WORKFLOWS/ci.yml",
                                  ".ENVRC", ".Claude/settings.json"])
def test_protected_paths_ignore_case(path, root):
    assert t.decide(dict(t.DEFAULT_POLICY), ToolCall("1", "write", {"path": path}), root) == "ask"


@pytest.mark.parametrize("path", ["gcp-service-account.json", "terraform.tfstate", "token.json", "kubeconfig",
                                  "client.ovpn", ".pgpass", "settings.env.local", "Server.PEM"])
def test_more_secret_names(path, root):
    assert t.decide(dict(t.DEFAULT_POLICY), ToolCall("1", "read", {"path": path}), root) == "ask"


@pytest.mark.parametrize("name", ["ſecrets.json", "kubeconﬁg", "id_rſa", "ſerver.PEM", "ID_RSA", ".ENV", "x.ENV.LOCAL",
                                  ".env.ſample", "id_rsa.ſample", ".env.diſt"])
def test_secret_names_are_matched_after_casefolding(name):
    """Unicode case folding (long s, the fi ligature) must not hide a secret-shaped name."""
    from pathlib import Path

    assert sp.secret_name(Path("dir") / name), name
    for ordinary in ("secret_notes.py", "kubeconfig.example", "id_rsa.sample", "config.py", "ſecret.py",
                     ".env.example"):
        assert not sp.secret_name(Path(ordinary)), ordinary


def test_tests_need_an_answer_after_the_session_edits(root):
    """A user who allowed a test runner in ``[permissions]`` still gets asked once the session has edited."""
    default = dict(t.DEFAULT_POLICY)
    assert sp.bash_decision(default, "pytest -q", root)[0] == "ask"            # the default: always
    assert sp.bash_decision(default, "pytest -q", root, edited=True)[0] == "ask"
    policy = {**default, "bash(pytest)": "allow", "bash(pytest *)": "allow"}   # the user's own rule
    assert sp.bash_decision(policy, "pytest -q", root)[0] == "allow"
    assert sp.bash_decision(policy, "pytest -q", root, edited=True)[0] == "ask"
    assert sp.bash_decision({**policy, "tests_after_edit": "allow"}, "pytest -q", root, edited=True)[0] == "allow"
    assert sp.bash_decision({**default, "tests_after_edit": "allow"}, "pytest -q", root, edited=True)[0] == "ask"
    ctx = t.Context(root=root, policy=policy)
    tools = t.tool_set("edit")
    t.run_tool(ctx, ToolCall("b", "bash", {"command": "git status"}), tools)
    assert not ctx.edited                        # an allowed read-only command does not count
    t.run_tool(ctx, ToolCall("w", "write", {"path": "src/x.py", "content": "x = 2\n"}), tools)
    assert ctx.edited
    out, error = t.run_tool(ctx, ToolCall("p", "bash", {"command": "pytest -q"}), tools)
    assert error and "not approved" in out


def test_grep_ignores_case_for_secret_files(root):
    (root / "ID_RSA").write_text("secretvalue\n")
    out, _ = t.run_tool(t.Context(root=root), ToolCall("g", "grep", {"pattern": "secretvalue"}), t.tool_set("edit"))
    assert "ID_RSA" not in out
