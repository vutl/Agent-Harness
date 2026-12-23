"""Permission decisions for shell commands and protected paths.

The old check matched a glob against the whole command string, so an allowed prefix let anything after
it through (``git status; python -c ...``). Here a command is parsed first, and each simple command in
it is judged on its own executable and arguments:

1. Parse with ``shlex`` (stdlib only). The parse is deliberately stricter than the shell: ``#`` is not a
   comment, so ``git status #; rm x`` is judged as two commands.
2. Shell features that can change what runs, or where output goes, turn an automatic allow into
   ``ask``: command or process substitution, variable expansion, redirection (other than to
   ``/dev/null`` or another descriptor), here-docs, subshells and groups, background jobs, environment
   assignments before a command, newlines, and text that does not parse.
3. Each simple command is matched against the ``bash(...)`` rules; the strictest decision wins across
   commands. Rules that never matched leave the tool-wide default (``ask``).
4. Commands allowed by a rule have their arguments checked: a path outside the working directory is
   ``ask``; a secret-looking file is ``ask``; a credential store (``~/.ssh``, ``~/.aws``...) is ``deny``.
   Some subcommands are only allowed in their read-only form (``git branch`` lists, never deletes).
5. ``ask``/``deny`` rules are also matched against the whole command, so patterns that span operators
   (``*curl*|*sh*``) keep working.

Allowed commands run in a shell after this check. That is safe because every shell feature that could
make the shell do something other than what was judged forces a human answer first.
"""

from __future__ import annotations

import fnmatch
import glob as globlib
import os
import re
import shlex
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ORDER = {"allow": 0, "ask": 1, "deny": 2}

SEPARATORS = {";", "&&", "||", "|", "|&", ";;", "&"}
# Redirections that cannot write a file or read one: dropped before parsing.
# ASCII digits and blanks only: bash treats \v, \f, NBSP and non-ASCII digits as part of a file name.
HARMLESS_REDIRECT = re.compile(r"(?<![\w>&|])(?:[0-9]?>>?|&>>?)[ \t]*/dev/null(?=[ \t;&|()]|$)"
                               r"|(?<![\w>&])[0-9]?>&[0-9](?=[ \t;&|()]|$)")
SUBSTITUTION = re.compile(r"\$\(|`|<\(|>\(|\$\{|\$[A-Za-z_0-9@*#?!$'\"-]")
BRACE = re.compile(r"\{[^{]*?(,|\.\.)[^{]*?\}", re.S)
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

# Programs that run another program from their arguments: never allowed by a prefix rule.
WRAPPERS = {"env", "xargs", "sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh", "eval", "exec", "source", ".",
            "nohup", "time", "command", "builtin", "sudo", "doas", "su", "nice", "ionice", "timeout", "watch",
            "parallel", "script", "stdbuf", "chroot", "unbuffer", "caffeinate", "launchctl", "osascript"}

# git options that write files or run programs, on any subcommand.
#
# Also the options that move git's own submodule protection (``GIT_SAFE_CONFIG``: git never looks inside a
# submodule, because that starts a child ``git status`` that runs the config of a git directory a worker may have
# written): ``-c`` / ``--config-env`` set config, ``-C`` / ``--git-dir`` / ``--work-tree`` pick another repository,
# ``--ignore-submodules``, ``--recurse-submodules`` and ``--submodule`` choose how git treats one. Their
# abbreviations are caught by ``git_option_risky``. An argument that mentions a submodule anywhere
# (``git submodule ...``) is asked about too.
GIT_RISKY = re.compile(r"^(--output(=|$)|--ext-diff$|--textconv$|-c$|-C$|--config-env|--exec-path|--upload-pack"
                       r"|--receive-pack|--git-dir|--work-tree|--open-files-in-pager|-O"
                       r"|--ignore-su|--rec|--sub)")
# git accepts any unambiguous abbreviation of a long option on a parse-options command (``status``, ``add``,
# ``commit``, ``rm``, ``stash``, ``clean``, ``grep`` ...): ``--ignore-=none`` is ``--ignore-submodules=none`` and
# ``--op`` is ``--open-files-in-pager`` in ``git grep``. So a long option whose name (the part before ``=``) is a
# prefix, two characters or longer after ``--``, of one of these is risky.
GIT_RISKY_LONG = ("--ignore-submodules", "--recurse-submodules", "--submodule", "--output", "--ext-diff",
                  "--textconv", "--config-env", "--exec-path", "--upload-pack", "--receive-pack", "--git-dir",
                  "--work-tree", "--open-files-in-pager")
# ``git add -u`` and ``git commit -a`` refresh every tracked gitlink in the work tree: that is what starts the child
# ``git status`` inside a populated submodule, whatever the configuration says.
GIT_REFRESHING = {"add": ("u", "--update"), "commit": ("a", "--all")}


def git_option_risky(arg: str) -> bool:
    """Is ``arg`` a git option that could undo ``GIT_SAFE_CONFIG`` or run a program, spelled in full or abbreviated?"""
    if GIT_RISKY.match(arg):
        return True
    if not arg.startswith("--"):
        return False
    name = arg.split("=", 1)[0]
    return len(name) >= 4 and any(option.startswith(name) for option in GIT_RISKY_LONG)


def git_grep_opens_pager(args: list[str]) -> bool:
    """``git grep -O`` / ``--open-files-in-pager`` runs a program on the matching files. The long form is caught by
    ``git_option_risky``; this is the short one bundled with others (``-lOsh``). Only arguments before ``--`` count."""
    for arg in args:
        if arg == "--":
            break
        if arg.startswith("-") and not arg.startswith("--") and "O" in arg[1:]:
            return True
    return False


def git_refreshes_gitlinks(args: list[str], sub: str) -> bool:
    """``git add -u|--update`` and ``git commit -a|--all`` (a bundle of short flags such as ``-am``, or an
    abbreviation of the long name, counts). Only the arguments before a ``--`` are options."""
    flag, long_name = GIT_REFRESHING.get(sub, ("", ""))
    if not flag:
        return False
    for arg in args:
        if arg == "--":
            break
        if arg.startswith("--"):
            name = arg.split("=", 1)[0]
            if len(name) >= 3 and long_name.startswith(name):
                return True
        elif arg.startswith("-") and flag in arg[1:]:
            return True
    return False
# git branch is allowed only as a listing.
GIT_BRANCH_LIST_FLAGS = re.compile(r"^(-a|-r|-l|-v|-vv|--all|--remotes|--list|--verbose|--show-current|--color.*"
                                   r"|--no-color|--column.*|--no-column|--sort=.*|--format=.*|--contains.*"
                                   r"|--no-contains.*|--merged.*|--no-merged.*|--points-at.*|-i|--ignore-case)$")

SECRET_NAMES = ("*.pem", "*.key", "*.p12", "*.pfx", "*.keystore", "*.jks", "id_rsa*", "id_dsa*", "id_ecdsa*",
                "id_ed25519*", ".netrc", ".npmrc", ".pypirc", ".git-credentials", "credentials", "credentials.*",
                "*.kdbx", "auth.json", "secrets.*", ".htpasswd", ".pgpass", "*.ovpn", "*.tfstate", "*.tfstate.*",
                "kubeconfig", "token.json", "*service-account*.json", "*serviceaccount*.json", "*.env.local")
SECRET_EXAMPLES = (".example", ".sample", ".template", ".dist")
CREDENTIAL_STORES = (".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", ".config/gcloud", ".config/gh",
                     ".password-store", "library/keychains", ".codex", ".claude", ".9router")
# Paths inside the working directory that change what runs later or what is permitted. Compared
# case-insensitively (macOS and Windows file systems are); a ".git" component at any depth counts.
PROTECTED_WRITE = (".agent-harness", ".claude", ".codex", ".github/workflows", ".github/actions", ".envrc",
                   ".gitmodules", ".mcp.json", ".vscode/tasks.json", ".vscode/settings.json", ".husky",
                   ".pre-commit-config.yaml", "CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS")
# Test runners execute code from the repository. Before the session edits anything that is the user's
# code; after an edit it is code the agent wrote, so the allow rule turns into ask (``tests_after_edit``).
TEST_RUNNERS = ("python -m pytest", "pytest", "uv run pytest", "npm test", "go test", "cargo test")
# pytest options that load code or configuration from elsewhere or write outside the run.
PYTEST_RISKY = re.compile(r"^(-o|--override-ini|-c|--config-file|--rootdir|--confcutdir|--basetemp|--pyargs"
                          r"|--import-mode|--cache-dir|-p|--plugins?"
                          r"|-exec|--exec|-toolexec|--toolexec|-overlay|--config|-Z|--script-shell|--prefix"
                          r"|--userconfig|--globalconfig|--node-options)(=.*)?$")
UNUSUAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u0085\u00a0\u115f\u1160\u1680\u2000-\u200f\u2028-\u202f"
                     r"\u205f-\u206f\u2800\u3000\u3164\ufeff\uffa0]")
# Characters an approval prompt cannot show as themselves (``hostexec.printable`` writes them as escapes): control
# characters (C0, DEL, C1), format characters (zero-width, bidi controls, tag characters, soft hyphen), line and
# paragraph separators, lone surrogates.
HIDDEN_CATEGORIES = frozenset(("Cc", "Cf", "Zl", "Zp", "Cs"))
# Letters and symbols that draw as blank space (Hangul fillers, the blank Braille pattern): they are not "hidden"
# by category, so they are named. ``printable`` escapes them and ``unusual_characters`` counts them.
BLANK_LOOKING = frozenset("\u115f\u1160\u2800\u3164\uffa0")
# A bash command a person cannot read to the end in an approval is never asked about, only denied.
MAX_COMMAND_CHARS = 4000
MAX_COMMAND_LINES = 60


HIDDEN_COMMAND_REASON = ("control, invisible or format characters in the command (an escape sequence, a zero-width "
                         "or bidi character, a blank-looking filler): what an approval shows would not be what runs")


def command_too_long(command: str) -> str:
    """Why ``command`` is denied for its size ("" when it is not): over ``MAX_COMMAND_CHARS`` characters or
    ``MAX_COMMAND_LINES`` lines, a person cannot review it in an approval, so it is never asked about."""
    lines = command.count("\n") + 1
    if len(command) > MAX_COMMAND_CHARS or lines > MAX_COMMAND_LINES:
        return (f"the command is too long to review safely ({len(command)} characters, {lines} lines; the limit is "
                f"{MAX_COMMAND_CHARS} characters and {MAX_COMMAND_LINES} lines)")
    return ""


def unusual_characters(text: str) -> bool:
    """True when ``text`` holds a control, invisible, look-alike-space or format character (anything ``UNUSUAL``
    names, any other control or format character, a carriage return); a newline or a tab alone does not count."""
    return bool(UNUSUAL.search(text)) or any(
        char not in "\n\t" and unicodedata.category(char) in HIDDEN_CATEGORIES for char in text)


# Interpreters, script runners, package scripts and test runners: programs that run repository code or code the
# agent just wrote. An unattended session (``ah serve``) is denied all of them until the sandbox (S3) exists.
_RUNNER_PROGRAMS = re.compile(
    r"^(python[0-9.]*|pypy[0-9]*|ipython[0-9.]*|node|nodejs|deno|bun|ruby|perl|php|lua|pytest|py\.test|tox|nox|"
    r"npm|npx|yarn|pnpm|uv|uvx|make|gmake|cmake|sh|bash|zsh|dash|ksh|fish|csh|tcsh|rake|bundle|tsx|ts-node|"
    r"jest|vitest|mocha|mvn|gradle|gradlew)$", re.IGNORECASE)
_RUNNER_SUBCOMMANDS = {"go": ("run", "test", "generate", "vet", "build", "install", "get"),
                       "cargo": ("run", "test", "bench", "build", "check", "clippy", "install")}
_TRANSPARENT = {"env", "command", "builtin", "exec", "nohup", "time", "nice", "ionice", "timeout", "sudo", "doas",
                "xargs", "stdbuf", "caffeinate", "watch", "unbuffer", "script", "chroot", "parallel"}


def code_runner(argv: list[str]) -> str:
    """The name of the interpreter, script runner or test runner ``argv`` starts ("" when it starts none).

    The program is matched by its base name (``/usr/bin/python3.12``, ``./node``), so a path does not hide it, and
    a program that starts another one (``env``, ``nohup``, ``timeout``, ``xargs``...) is judged by what it starts:
    every later word that is not an option is looked at."""
    words = [word for word in argv if word]
    if not words:
        return ""
    first = os.path.basename(words[0])
    # A program that starts another one: every later word may be the program (``timeout 5 python x``).
    candidates = range(len(words)) if first in _TRANSPARENT else range(1)
    for index in candidates:
        word = words[index]
        if index and word.startswith("-"):
            continue
        name = os.path.basename(word)
        if _RUNNER_PROGRAMS.match(name):
            return name
        for program, subcommands in _RUNNER_SUBCOMMANDS.items():
            if name == program:
                sub = next((arg for arg in words[index + 1:index + 3] if arg in subcommands), "")
                if sub:
                    return f"{program} {sub}"
    return ""


def runner_in_command(command: str) -> str:
    """``code_runner`` over every simple command of ``command`` ("" when none starts one). A command that cannot be
    parsed counts as starting one if its text names a runner program at all."""
    parsed = parse(command)
    for argv in parsed.commands:
        if name := code_runner(argv):
            return name
    if any(risk.startswith("unparsed") for risk in parsed.risks):
        for word in re.split(r"[\s;&|()<>`'\"]+", command):
            if _RUNNER_PROGRAMS.match(os.path.basename(word)):
                return os.path.basename(word)
    return ""


@dataclass
class Parsed:
    commands: list[list[str]] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)


def strictest(decisions) -> str:
    return max(decisions, key=lambda decision: ORDER.get(decision, 1), default="allow")


def parse(command: str) -> Parsed:
    """Simple commands (argv lists) plus the shell features that make the parse untrustworthy."""
    result = Parsed()
    if "\n" in command or "\r" in command:
        result.risks.append("newline")
    if unusual_characters(command):
        result.risks.append("control or invisible characters")
    text = HARMLESS_REDIRECT.sub(" ", command)
    if SUBSTITUTION.search(text):
        result.risks.append("substitution or expansion")
    if BRACE.search(text):
        result.risks.append("brace expansion")
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError as error:
        result.risks.append(f"unparsed ({error})")
        return result
    current: list[str] = []
    for token in tokens:
        if token and set(token) <= set(";&|<>()"):
            if token in SEPARATORS:
                if token == "&":
                    result.risks.append("background job")
                if current:
                    result.commands.append(current)
                current = []
            elif "<" in token or ">" in token:
                result.risks.append("redirection")
                current.append(token)
            else:
                result.risks.append("subshell or group")
                if current:
                    result.commands.append(current)
                current = []
            continue
        if not current and ASSIGNMENT.match(token):
            result.risks.append("environment assignment")
            continue
        if not current and token in ("{", "}", "!"):
            result.risks.append("subshell or group")
            continue
        current.append(token)
    if current:
        result.commands.append(current)
    return result


def secret_name(path: Path) -> bool:
    # Both foldings: casefold() sees "ſecrets.json" and "kubeconﬁg" as the plain names, while lower() leaves
    # ".env.ſample" alone. A name is secret when either folding matches; it is an example only when both
    # foldings end in an example suffix, so a look-alike suffix never turns a secret into an example.
    names = {path.name.lower(), path.name.casefold()}
    if all(name.endswith(SECRET_EXAMPLES) for name in names):
        return False
    return any(name == ".env" or name.startswith(".env.") or name.endswith(".env")
               or any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_NAMES) for name in names)


def credential_store(path: Path) -> bool:
    home = Path.home().resolve()
    try:
        inner = path.relative_to(home)
    except ValueError:
        return False
    text = inner.as_posix().casefold()
    return any(text == store or text.startswith(store + "/") for store in CREDENTIAL_STORES)


def _resolve(value: str, root: Path) -> Path:
    candidate = Path(os.path.expanduser(value))
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


def path_decision(value: str, root: Path) -> tuple[str, str]:
    """For one argument that may be a path (globs are expanded inside the root)."""
    root = root.resolve()
    if any(char in value for char in "*?["):
        # The shell may expand a dot-glob to "." or "..", which Python's glob never returns.
        for part in value.split("/"):
            if part.startswith(".") and any(char in part for char in "*?[") and (
                    fnmatch.fnmatchcase(".", part) or fnmatch.fnmatchcase("..", part)):
                return "ask", f"glob can reach the parent directory: {value}"
        base = value if Path(os.path.expanduser(value)).is_absolute() else str(root / value)
        matches = globlib.glob(os.path.expanduser(base), recursive=True)
        if len(matches) > 500:
            return "ask", f"glob matches too many paths: {value}"
        decisions = [_literal_decision(match, root) for match in matches] or [_literal_decision(base, root)]
        return max(decisions, key=lambda pair: ORDER[pair[0]])
    return _literal_decision(value, root)


def _literal_decision(value: str, root: Path) -> tuple[str, str]:
    path = _resolve(value, root)
    if credential_store(path):
        return "deny", f"credential store {value}"
    if secret_name(path):
        return "ask", f"secret-looking file {value}"
    if not path.is_relative_to(root):
        return "ask", f"outside the working directory: {value}"
    return "allow", ""


def _argument_values(argv: list[str]) -> list[str]:
    """Every piece of an argument that could name a path: the argument, each text after an "=", and the
    value glued to a short option (-c/path)."""
    values = []
    for arg in argv[1:]:
        pieces = arg.split("=")
        values += pieces[1:]
        if not arg.startswith("-"):
            values.append(arg)
            values.append(pieces[0])
        elif not arg.startswith("--") and len(pieces[0]) > 2:
            values.append(pieces[0][2:])
    return list(dict.fromkeys(value for value in values if value))


def guard_arguments(argv: list[str], root: Path | None) -> tuple[str, str]:
    """Extra checks for a command a rule allowed: risky options and, given a root, paths in its arguments."""
    program = os.path.basename(argv[0])
    if program in WRAPPERS:
        return "ask", f"{program} runs another program"
    if _is_test_runner(argv):
        for index, arg in enumerate(argv):
            match = PYTEST_RISKY.match(arg)
            glued = arg.startswith("-p") and len(arg) > 2 and not arg.startswith("--")
            if match or glued:
                value = arg[2:] if glued else (arg.split("=", 1)[1] if "=" in arg else
                                               (argv[index + 1] if index + 1 < len(argv) else ""))
                if arg.startswith("-p") and not arg.startswith("--") and value.startswith("no:"):
                    continue
                return "ask", f"test option {arg}"
    if program == "git":
        args = argv[1:]
        for arg in args:
            if git_option_risky(arg):
                return "ask", f"git option {arg}"
            if "submodule" in arg.casefold():
                return "ask", f"git command that involves a submodule: {arg}"
        sub = next((arg for arg in args if not arg.startswith("-")), "")
        if git_refreshes_gitlinks(args[args.index(sub) + 1:] if sub else [], sub):
            return "ask", f"git {sub} that refreshes every tracked submodule"
        if sub == "grep" and git_grep_opens_pager(args[args.index(sub) + 1:]):
            return "ask", "git grep -O runs a program on the matching files"
        if sub == "branch":
            rest = args[args.index("branch") + 1:]
            if any(not GIT_BRANCH_LIST_FLAGS.match(arg) for arg in rest):
                return "ask", "git branch that changes branches"
    worst = ("allow", "")
    if root is None:
        return worst
    for value in _argument_values(argv):
        decision = path_decision(value, root)
        if ORDER[decision[0]] > ORDER[worst[0]]:
            worst = decision
    return worst


def _is_test_runner(argv: list[str]) -> bool:
    text = " ".join(argv)
    return any(text == runner or text.startswith(runner + " ") for runner in TEST_RUNNERS)


_ESCAPED_GLOB = re.compile(r"\[([*?\[])\]")


def exact_pattern(pattern: str) -> str | None:
    """The one text ``pattern`` matches, when it has no wildcard (glob characters written ``[*]``, ``[?]``, ``[[]``
    are literal: that is how ``ah chat``'s "always" stores a command); ``None`` for a pattern with a real wildcard."""
    if re.search(r"[*?\[]", _ESCAPED_GLOB.sub("", pattern)):
        return None
    return _ESCAPED_GLOB.sub(r"\1", pattern)


def rule_matches(pattern: str, argv: list[str], raw: str | None) -> bool:
    """Does the ``bash(...)`` rule ``pattern`` cover this simple command?

    A rule with a wildcard is matched against the arguments joined with spaces. An exact rule is matched against the
    text it was made from: the raw command (``raw``, given when the line is one simple command), never the arguments
    joined back together after the shell's quoting was stripped (``mkdir "d 1"`` and ``mkdir d 1`` are different
    commands that join to the same text). The join counts only when quoting changed nothing."""
    literal = exact_pattern(pattern)
    text = " ".join(argv)
    if literal is None:
        return fnmatch.fnmatchcase(text, pattern)
    return (raw is not None and raw == literal) or shlex.join(argv) == text == literal


def bash_decision(policy: dict[str, str], command: str, root: Path | None, *,
                  edited: bool = False) -> tuple[str, str]:
    """(decision, reason) for one bash command. ``edited``: the session has already changed files.

    A command with control, invisible or format characters is denied, whatever the rules say: what a person is
    shown for it (``hostexec.printable``) must be what runs, and those characters are how it would not be."""
    if unusual_characters(command):
        return "deny", HIDDEN_COMMAND_REASON
    if too_long := command_too_long(command):
        return "deny", too_long
    default = policy.get("bash", "ask")
    rules = [(rule[5:-1], decision) for rule, decision in policy.items()
             if rule.startswith("bash(") and rule.endswith(")")]
    found: list[tuple[str, str]] = []
    whole = [decision for pattern, decision in rules if decision != "allow" and fnmatch.fnmatchcase(command, pattern)]
    if whole:
        found.append((strictest(whole), "rule on the whole command"))
    parsed = parse(command)
    raw = command.strip() if len(parsed.commands) == 1 else None
    by_rule = False
    for argv in parsed.commands:
        matched = [decision for pattern, decision in rules if rule_matches(pattern, argv, raw)]
        if not matched:
            found.append((default, f"no rule for {argv[0]}" if default != "allow" else ""))
            continue
        decision = strictest(matched)
        trusted_tests = policy.get("tests_after_edit", "ask") == "allow"
        if decision == "allow" and edited and _is_test_runner(argv) and not trusted_tests:
            found.append(("ask", "tests run code this session changed (set tests_after_edit = \"allow\" to trust it)"))
        elif decision == "allow":
            by_rule = True
            found.append(guard_arguments(argv, root))
        else:
            found.append((decision, f"rule for {argv[0]}"))
    if root is not None and default == "allow":
        # A blanket allow still never reads credential stores.
        for argv in parsed.commands:
            for value in _argument_values(argv):
                if credential_store(_resolve(value, root.resolve())):
                    found.append(("deny", f"credential store {value}"))
    if not parsed.commands and not found:
        found.append((default, "empty command" if default != "allow" else ""))
    decision = strictest(decision for decision, _reason in found) if found else default
    reasons = [reason for d, reason in found if d == decision and reason]
    if decision == "allow" and parsed.risks and by_rule and default != "allow":
        return "ask", "shell feature: " + ", ".join(dict.fromkeys(parsed.risks))
    return decision, "; ".join(dict.fromkeys(reasons))


def protected_path_in_command(command: str, root: Path | None) -> str:
    """Why an argument of any simple command of ``command`` names a path a write must be asked about (a secret-looking
    file, a credential store, git hooks and config, the harness's and the agents' own config, CI workflows), or
    ``""`` when none does. Only arguments are looked at: this is a check for an auto-approval, not a sandbox."""
    if root is None:
        return ""
    for argv in parse(command).commands:
        for value in _argument_values(argv):
            try:
                decision, reason = file_decision("edit", value, root)
            except (OSError, ValueError):
                return f"cannot resolve the path argument {value[:60]!r}"
            if decision != "allow":
                return reason
    return ""


def file_decision(tool: str, value: str, root: Path | None) -> tuple[str, str]:
    """Protected paths for the file tools: secrets are asked about; edits to files that change what runs
    or what is permitted (git hooks and config, the harness's own config) are asked about."""
    if root is None or not value:
        return "allow", ""
    root = root.resolve()
    path = _resolve(value, root)
    if credential_store(path):
        return "deny", f"credential store {value}"
    if secret_name(path):
        return "ask", f"secret-looking file {value}"
    if tool in ("edit", "write") and path.is_relative_to(root):
        inner = path.relative_to(root).as_posix()
        folded = inner.casefold()
        if ".git" in folded.split("/"):
            return "ask", f"protected path {inner}"
        for protected in (entry.casefold() for entry in PROTECTED_WRITE):
            if folded == protected or folded.startswith(protected + "/"):
                return "ask", f"protected path {inner}"
    return "allow", ""
