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


# Options that move git's protection against submodules (``tools.GIT_SAFE_CONFIG``): a status or diff that looks
# inside a populated submodule runs the config of a git directory a worker may have written.
SUBMODULE_GIT = [
    "git status --ignore-submodules=none", "git status --ignore-submodules", "git status --ignore-sub=untracked",
    "git diff --ignore-submodules=dirty", "git diff HEAD --ignore-submodules=none", "git log --recurse-submodules",
    "git log --recurse=yes", "git diff --recurse-submodules=on-demand", "git diff --submodule=log",
    "git diff --sub", "git show --submodule", "git submodule status", "git submodule foreach id",
    "git log -- vendor/submodule/x.c", "git status -C", "git -C sub status", "git -C sub log",
    "git -c diff.ignoreSubmodules=none status", "git -c core.fsmonitor=evil status", "git --config-env=a=B status",
    "git --git-dir=sub/.git status", "git --git-dir sub/.meta log", "git --work-tree=sub status",
    "git --exec-path=x status", "git diff --git-dir=x", "git log --work-tree=x",
]


@pytest.mark.parametrize("command", SUBMODULE_GIT)
def test_git_that_could_look_inside_a_submodule_or_change_how_is_asked_never_allowed(command, root):
    assert decide(command, root) in ("ask", "deny"), command
    # even with a blanket allow for the whole git command family
    policy = {**t.DEFAULT_POLICY, "bash(git *)": "allow"}
    assert decide(command, root, policy) in ("ask", "deny"), command


@pytest.mark.parametrize("command", ["git status", "git status --short --branch", "git diff --stat --summary",
                                     "git diff --cached", "git log --oneline --reverse -3", "git log --stat HEAD~2",
                                     "git show --stat HEAD", "git diff --ignore-space-change HEAD~1"])
def test_ordinary_read_only_git_is_still_allowed(command, root):
    assert decide(command, root) == "allow", command


# git accepts any unambiguous abbreviation of a long option, so ``--ignore-=none`` is ``--ignore-submodules=none``; and
# ``add -u`` / ``commit -a`` refresh every tracked gitlink, which starts the child ``git status`` inside a submodule.
ABBREVIATED_GIT = [
    "git status --ignore-=none", "git status --ignore-s=none", "git status --igno=all", "git status --ign=none",
    "git status --recurse-sub", "git status --sub", "git status --work-t=x", "git status --git-d=x",
    "git status --git-dir", "git diff --ext-d", "git diff --textc", "git log --outp=x", "git log --upload-p=x",
    "git stash push --ignore-s=none", "git clean --recurse-s", "git rm --ignore-sub=none x",
    "git add -u", "git add --update", "git add --upd", "git add -vu", "git commit -a", "git commit -am msg",
    "git commit --all -m msg", "git commit --al -m msg",
]


@pytest.mark.parametrize("command", ABBREVIATED_GIT)
def test_abbreviated_git_options_and_refreshing_commands_are_asked_never_allowed(command, root):
    assert decide(command, root) in ("ask", "deny"), command
    policy = {**t.DEFAULT_POLICY, "bash(git *)": "allow"}
    assert decide(command, root, policy) in ("ask", "deny"), command


@pytest.mark.parametrize("command", ["git status", "git status --short", "git log --oneline", "git diff --stat",
                                     "git log --oneline --graph --decorate -5", "git diff --name-only HEAD~1",
                                     "git show --stat --format=%s HEAD", "git status --untracked-files=no"])
def test_ordinary_git_is_not_caught_by_the_abbreviation_rule(command, root):
    assert decide(command, root) == "allow", command


# Round 4: an abbreviation counts from two characters after ``--`` (``--op`` is ``--open-files-in-pager`` in
# ``git grep``, ``--ou`` is ``--output``), and ``-O`` bundled with other short options of ``git grep`` is the
# same pager.
SHORT_ABBREVIATIONS = [
    "git grep --op less x", "git grep --ope=less x", "git grep --open-files-in-pager=less x", "git log --ou=x",
    "git diff --ou x", "git status --ig=none", "git status --su", "git log --re", "git grep -lOsh x",
    "git grep -Osh x", "git grep -nO less x", "git grep -iIOl x", "git --no-pager grep -lOsh x",
]


@pytest.mark.parametrize("command", SHORT_ABBREVIATIONS)
def test_two_character_abbreviations_and_a_bundled_pager_option_are_asked_never_allowed(command, root):
    assert decide(command, root) in ("ask", "deny"), command
    policy = {**t.DEFAULT_POLICY, "bash(git *)": "allow"}  # even when the whole git family is allowed
    assert decide(command, root, policy) in ("ask", "deny"), command


def test_the_option_helpers_for_round_4():
    assert sp.git_option_risky("--op") and sp.git_option_risky("--ou") and sp.git_option_risky("--ou=x")
    assert not sp.git_option_risky("--o") and not sp.git_option_risky("--oneline")  # too short / not a prefix
    assert sp.git_grep_opens_pager(["-lOsh", "x"]) and sp.git_grep_opens_pager(["-O"])
    assert not sp.git_grep_opens_pager(["-n", "x"]) and not sp.git_grep_opens_pager(["-l", "--", "-lOsh"])
    assert not sp.git_grep_opens_pager(["x", "--count", "--", "-O"])


@pytest.mark.parametrize("command", ["git grep -n pattern", "git grep -l --count pattern", "git grep -i -e pattern",
                                     "git grep -nI pattern -- src"])
def test_ordinary_git_grep_is_still_allowed_when_a_user_allows_it(command, root):
    policy = {**t.DEFAULT_POLICY, "bash(git grep*)": "allow"}
    assert decide(command, root, policy) == "allow", command


@pytest.mark.parametrize("command", ["git status", "git diff --stat HEAD~1", "git log --oneline --reverse -3",
                                     "git show --stat HEAD", "git diff --name-only", "git log --graph --decorate"])
def test_ordinary_read_only_git_is_allowed_with_two_character_abbreviations_checked(command, root):
    assert decide(command, root) == "allow", command


def test_gitmodules_is_a_protected_write_that_needs_a_terminal(root):
    assert ".gitmodules" in sp.PROTECTED_WRITE
    for path in (".gitmodules", ".GitModules"):  # at the root, like every other entry of ``PROTECTED_WRITE``
        for tool, arguments in (("write", {"path": path, "content": "x"}),
                                ("edit", {"path": path, "old_string": "a", "new_string": "b"})):
            call = ToolCall("1", tool, arguments)
            assert t.decide(dict(t.DEFAULT_POLICY), call, root) == "ask", (tool, path)
            assert t.needs_terminal(call, root), (tool, path)


def test_the_refresh_rule_looks_only_at_options_of_add_and_commit(root):
    for argv in (["git", "commit", "-m", "fix a bug"], ["git", "commit", "--amend", "-m", "x"],
                 ["git", "add", "app.py"], ["git", "add", "--", "-u"], ["git", "status", "-uno"],
                 ["git", "log", "--all", "--oneline"]):
        assert sp.guard_arguments(argv, None)[0] == "allow", argv
    for argv in (["git", "add", "-u"], ["git", "commit", "-a"], ["git", "commit", "-qam", "x"]):
        assert sp.guard_arguments(argv, None)[0] == "ask", argv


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


HIDDEN = ["git status\x1bP; id", "git status\x1b]0;x\x07; id", "git status\x1b_x\x1b\\; id", "git status\x1b^x\x1b\\",
          "git status\x1bXx\x1b\\", "git status\x1b[2K", "git status \u202e; id", "git status\u200b; id", "ls\r",
          "ls\x9b31m", "ls\u00a0-la", "ls\u2028id", "ls\x7f", "ls\x00", "ls\ufeff", "ls\u00ad", "ls\U000e0041"]


@pytest.mark.parametrize("command", HIDDEN)
def test_a_command_with_hidden_characters_is_denied_whatever_the_rules_say(command, root):
    assert sp.unusual_characters(command)
    assert decide(command, root) == "deny"
    assert decide(command, root, {**t.DEFAULT_POLICY, "bash": "allow"}) == "deny"          # not even a blanket allow
    assert decide(command, root, {**t.DEFAULT_POLICY, "bash(git status*)": "allow", "bash(ls*)": "allow"}) == "deny"
    decision, reason = t.decide_with_reason(dict(t.DEFAULT_POLICY), ToolCall("1", "bash", {"command": command}), root)
    assert (decision, reason) == ("deny", sp.HIDDEN_COMMAND_REASON)
    assert t.decide_with_reason(dict(t.DEFAULT_POLICY), ToolCall("1", "bash", {"command": command}), root,
                                deny_runners=True)[0] == "deny"


def test_newlines_and_tabs_are_not_hidden_characters():
    assert not sp.unusual_characters("git status\n\tls -la")
    assert sp.unusual_characters("git status\r\n")                       # a carriage return is


@pytest.mark.parametrize("path", [".github/actions/setup/action.yml", ".husky/pre-commit", ".pre-commit-config.yaml",
                                  ".vscode/settings.json", "CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS",
                                  ".GITHUB/ACTIONS/x.yml", ".Husky/pre-push", ".vscode/Settings.json"])
def test_more_protected_paths_ask_before_a_write(path, root):
    for tool in ("write", "edit"):
        assert t.decide(dict(t.DEFAULT_POLICY), ToolCall("1", tool, {"path": path}), root) == "ask", (tool, path)
        assert t.needs_terminal(ToolCall("1", tool, {"path": path}), root)
    assert t.decide(dict(t.DEFAULT_POLICY), ToolCall("1", "read", {"path": path}), root) == "allow"


@pytest.mark.parametrize("path", [".github/dependabot.yml", "docs/README.md", ".vscode/launch.json",
                                  "src/CODEOWNERS.py", ".github/actionsx/a.yml"])
def test_the_new_protected_paths_do_not_catch_their_neighbours(path, root):
    assert t.decide(dict(t.DEFAULT_POLICY), ToolCall("1", "write", {"path": path}), root) == "allow"


def test_exact_rules_match_the_raw_command_and_wildcard_rules_match_the_joined_arguments():
    assert sp.exact_pattern("mkdir d1") == "mkdir d1"
    assert sp.exact_pattern("rm [*]") == "rm *" and sp.exact_pattern("a[?]b[[]c") == "a?b[c"
    assert sp.exact_pattern("rm *") is None and sp.exact_pattern("git log [a-z]*") is None
    assert sp.rule_matches("git status *", ["git", "status", "-s"], "git status -s")   # wildcard: the joined arguments
    assert sp.rule_matches("echo hi", ["echo", "hi"], None)                      # nothing quoted: join is faithful
    assert not sp.rule_matches("mkdir d 1", ["mkdir", "d 1"], 'mkdir "d 1"')
    assert sp.rule_matches('mkdir "d 1"', ["mkdir", "d 1"], 'mkdir "d 1"')


@pytest.mark.parametrize("command", ["ls *.nomatch", "cat src/*.rs", "ls .git*", "ls -a", "cat .github/*",
                                     "git show HEAD@{1}", "git log --pretty=format:%h,%s", "head -n5 src/app.py"])
def test_red_team_fixes_keep_ordinary_commands(command, root):
    assert decide(command, root) == "allow", command


@pytest.mark.parametrize("path", [".Git/config", ".GIT/hooks/pre-commit", "sub/.git/config", ".GIT",
                                  "sub/../.GIT/config", ".AGENT-HARNESS/config.toml", ".GITHUB/WORKFLOWS/ci.yml",
                                  ".ENVRC", ".Claude/settings.json", ".mcp.json", ".MCP.json", ".Mcp.JSON"])
def test_protected_paths_ignore_case(path, root):
    assert t.decide(dict(t.DEFAULT_POLICY), ToolCall("1", "write", {"path": path}), root) == "ask"


def test_which_calls_need_a_terminal(root):
    """Only a person at a terminal may approve a shell command or a write to a protected path or secret."""
    def needs(tool, **arguments):  # not `name`: memory_write takes a `name` argument
        return t.needs_terminal(ToolCall("1", tool, arguments), root)
    assert needs("bash", command="touch x")
    for path in (".mcp.json", ".MCP.JSON", ".claude/settings.json", ".github/workflows/ci.yml", ".git/hooks/x",
                 ".agent-harness/config.toml", ".envrc", ".env", "keys/server.pem"):
        assert needs("write", path=path, content="x") and needs("edit", path=path, old_string="a", new_string="b"), path
    assert not needs("write", path="src/new.py", content="x") and not needs("edit", path="README.md")
    assert not needs("read", path=".env") and not needs("memory_write", name="x")   # reading and notes: unchanged


def test_call_hash_binds_the_tool_and_the_arguments():
    first = ToolCall("1", "bash", {"command": "ls", "timeout": 5})
    assert t.call_hash(first) == t.call_hash(ToolCall("other-id", "bash", {"timeout": 5, "command": "ls"}))
    assert t.call_hash(first) != t.call_hash(ToolCall("1", "bash", {"command": "ls -a", "timeout": 5}))
    assert t.call_hash(first) != t.call_hash(ToolCall("1", "write", {"command": "ls", "timeout": 5}))
    assert len(t.call_hash(first)) == 64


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


@pytest.mark.parametrize("command,runner", [
    ("pytest -q", "pytest"), ("python3 -c 'print(1)'", "python3"), ("/usr/bin/python3.12 x.py", "python3.12"),
    ("./node build.js", "node"), ("uv run pytest", "uv"), ("npm test", "npm"), ("npx vitest", "npx"),
    ("yarn test", "yarn"), ("pnpm run x", "pnpm"), ("bash -c 'echo hi'", "bash"), ("sh -c true", "sh"),
    ("zsh -c true", "zsh"), ("go test ./...", "go test"), ("go run main.go", "go run"),
    ("cargo test", "cargo test"), ("cargo run", "cargo run"), ("make test", "make"), ("ruby x.rb", "ruby"),
    ("perl -e 1", "perl"), ("php x.php", "php"), ("deno run x.ts", "deno"), ("bun test", "bun"),
    ("env FOO=1 python x.py", "python"), ("nohup python x.py", "python"), ("timeout 5 pytest", "pytest"),
    ("time -p node x.js", "node"), ("ls && python x.py", "python"), ("cat x | sh", "sh"),
    ("git status; pytest", "pytest"), ("(python x.py)", "python"),
])
def test_runners_and_interpreters_are_found_wherever_the_command_starts_them(command, runner):
    assert sp.runner_in_command(command) == runner


@pytest.mark.parametrize("command", [
    "ls", "cat python.txt", "grep -rn pytest src", "git log --oneline", "git diff", "rg make src",
    "head -5 package.json", "wc -l go.mod", "cat Makefile", "ls cargo-notes", "go version", "cargo --version",
    "echo python", "find . -name '*.py'", "sed -n 1,5p x.py",
])
def test_reading_commands_are_not_runners(command):
    assert sp.runner_in_command(command) == ""


def test_code_runner_judges_the_program_by_its_base_name_only():
    assert sp.code_runner([]) == "" and sp.code_runner(["", ""]) == ""
    assert sp.code_runner(["/opt/x/python3", "-V"]) == "python3"
    assert sp.code_runner(["pythonista"]) == "" and sp.code_runner(["python.txt"]) == ""
    assert sp.code_runner(["go", "list"]) == "" and sp.code_runner(["go", "test", "./..."]) == "go test"


def test_deny_runners_denies_even_what_the_policy_allows_and_leaves_other_commands_alone(root):
    for command in ("pytest -q", "python3 x.py", "uv run pytest", "sh -c true", "go test ./...", "env X=1 node a.js"):
        call = ToolCall("a", "bash", {"command": command})
        for policy in ({"bash": "allow"}, {"bash": "ask"}):
            decision, reason = t.decide_with_reason(policy, call, root, deny_runners=True)
            assert decision == "deny" and "runs code on the host" in reason, (command, policy)
            assert t.decide(policy, call, root, deny_runners=True) == "deny"
    for command in ("ls", "cat src/app.py", "git log --oneline", "touch new.txt"):
        call = ToolCall("a", "bash", {"command": command})
        for policy in ({"bash": "allow"}, {"bash": "ask"}):
            assert t.decide(policy, call, root, deny_runners=True) == t.decide(policy, call, root)


def test_grep_ignores_case_for_secret_files(root):
    (root / "ID_RSA").write_text("secretvalue\n")
    out, _ = t.run_tool(t.Context(root=root), ToolCall("g", "grep", {"pattern": "secretvalue"}), t.tool_set("edit"))
    assert "ID_RSA" not in out
