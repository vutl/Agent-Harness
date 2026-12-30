"""Existing tests that a change weakens, found by comparing two commits. Nothing from the repository runs.

The base commit is the reference. A finding is a question to the reviewer, not a verdict: a test may change with the
behaviour it checks, but not without a word. Not seen: another input for the same assertion; an expected value that a
call, a fixture, a helper module or a data file gives; a mock that replaces the code under test; test files with unusual
names; languages other than Python and JavaScript/TypeScript. JavaScript is compared as text, so a renamed variable is
reported there.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from . import gitops
from .config import Settings

MAX_BYTES, MAX_FILES, MAX_FINDINGS = 1_000_000, 300, 40
_EXCERPT = 400  # characters of the old and of the new text in a finding


@dataclass
class _Test:
    """What one test checks. ``checks(renamed)`` counts its assertions, with these local names left blank."""
    checks: Callable[[set[str]], Counter[str]]
    skips: Counter[str] = field(default_factory=Counter)  # what keeps it, or a part of it, from running
    names: set[str] = field(default_factory=set)


# --- Python ---------------------------------------------------------------------------------------------

_SKIP = re.compile(r"\b(?:skip\w*|SkipTest|xfail|importorskip|expectedFailure|__test__|collect_ignore\w*)\b")
_CHECK = re.compile(r"(?:self|cls)\.(?:assert\w+|fail)|(?:.*\.)?(?:assert_\w+|raises|warns|deprecated_call|fail)")
_BROAD = re.compile(r"\b(?:Exception|BaseException|AssertionError)\b")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_LITERAL = (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.UnaryOp, ast.BinOp, ast.JoinedStr,
            ast.FormattedValue, ast.Name, ast.Starred, ast.expr_context, ast.operator, ast.unaryop)


class _Plain(ast.NodeTransformer):
    """Puts the values of ``literals`` in place of their names, and ``_`` in place of ``blank`` names."""

    def __init__(self, literals: dict[str, ast.expr], blank: set[str]) -> None:
        self.literals, self.blank = literals, blank

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id in self.literals:
            return self.literals[node.id]
        return ast.Name("_", node.ctx) if node.id in self.blank else node


def _stored(scope: ast.AST) -> Iterator[str]:
    """The names that ``scope`` gives a value, once for each time."""
    for node in ast.walk(scope):
        if isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id


def _literals(scope: ast.AST, known: dict[str, ast.expr]) -> dict[str, ast.expr]:
    """Names of ``scope`` that are set once, to a literal: an expected value often has a name."""
    stored = Counter(_stored(scope))
    found = {name: value for name, value in known.items() if name not in stored}
    for node in ast.walk(scope):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and stored[node.targets[0].id] == 1
                and all(isinstance(part, _LITERAL) for part in ast.walk(node.value))
                and ast.unparse(node.value) not in ("[]", "{}")):  # those are filled later
            found[node.targets[0].id] = _Plain(found, set()).visit(copy.deepcopy(node.value))
    return found


def _python_checks(function: ast.AST, literals: dict[str, ast.expr], blank: set[str]) -> Iterator[str]:
    def plain(node: ast.AST) -> Any:
        return _Plain(literals, blank).visit(copy.deepcopy(node))

    def cases(node: ast.expr) -> list[str] | None:
        node = plain(node)
        return [ast.unparse(each) for each in node.elts] if isinstance(node, ast.List | ast.Tuple) else None

    def walk(node: ast.AST, where: str) -> Iterator[str]:  # where: what decides if the assertion counts
        if isinstance(node, ast.Assert):
            yield f"{where}assert {ast.unparse(plain(node.test))}"
            return
        if isinstance(node, ast.Call) and _CHECK.fullmatch(ast.unparse(node.func)):
            yield where + ast.unparse(plain(node))
        inside = {}
        if isinstance(node, ast.Try) and any(
                handler.type is None or _BROAD.search(ast.unparse(handler.type)) for handler in node.handlers):
            inside["body"] = "try: "
        elif isinstance(node, ast.With | ast.AsyncWith) and any(
                "suppress" in (text := ast.unparse(item.context_expr)) and _BROAD.search(text) for item in node.items):
            inside["body"] = "try: "
        elif isinstance(node, ast.If):
            test = ast.unparse(plain(node.test))
            inside |= {"body": f"if {test}: ", "orelse": f"if not ({test}): "}
        elif isinstance(node, ast.For | ast.AsyncFor):
            each = cases(node.iter)
            yield from (f"{where}for {case}" for case in each or ())
            inside["body"] = "for: " if each else f"for {ast.unparse(plain(node.iter))}: "
        for name, value in ast.iter_fields(node):
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    yield from walk(child, where + inside.get(name, ""))

    for decorator in getattr(function, "decorator_list", []):
        if isinstance(decorator, ast.Call) and ast.unparse(decorator.func).endswith("parametrize"):
            names, *values = [*decorator.args, *(keyword.value for keyword in decorator.keywords
                                                 if keyword.arg in ("argnames", "argvalues"))] or [None]
            for value in values:
                yield from (f"case {case}" for case in cases(value) or [ast.unparse(plain(value))])
    for statement in getattr(function, "body", []):
        yield from walk(statement, "")


def _python_skips(function: ast.AST) -> Iterator[str]:
    yield from (text for each in getattr(function, "decorator_list", []) if _SKIP.search(text := ast.unparse(each)))

    def walk(node: ast.AST) -> Iterator[str]:
        if isinstance(node, ast.Return):
            yield "return"
        elif isinstance(node, ast.Call | ast.Raise) and _SKIP.search(
                ast.unparse(node.func if isinstance(node, ast.Call) else node)):
            yield ast.unparse(node)
        elif not isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            for child in ast.iter_child_nodes(node):
                yield from walk(child)

    for statement in getattr(function, "body", []):
        yield from walk(statement)


def _python(text: str) -> dict[str, _Test]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an invalid escape in a string
        tree = ast.parse(text)
    constants = _literals(ast.Module([node for node in tree.body if isinstance(node, ast.Assign)], []), {})
    tests: dict[str, _Test] = {}

    def visit(scope: Any, prefix: str) -> None:
        own: Counter[str] = Counter(text for each in getattr(scope, "decorator_list", [])
                                    if _SKIP.search(text := ast.unparse(each)))
        tests[prefix] = _Test(lambda renamed: Counter(), own)
        pending = list(scope.body)
        while pending:
            node = pending.pop(0)
            if isinstance(node, ast.ClassDef):
                visit(node, f"{prefix}{node.name}::")
            elif isinstance(node, _FUNCTIONS):
                if node.name.startswith("test"):
                    literals = _literals(node, constants)
                    tests[prefix + node.name] = _Test(
                        lambda renamed, node=node, literals=literals: Counter(_python_checks(node, literals, renamed)),
                        Counter(_python_skips(node)), set(_stored(node)))
            elif isinstance(node, ast.If | ast.Try | ast.ExceptHandler | ast.With):  # tests under a condition
                pending += ast.iter_child_nodes(node)
            elif _SKIP.search(text := ast.unparse(node)):
                own[text] += 1

    visit(tree, "")
    return tests


# --- JavaScript and TypeScript -------------------------------------------------------------------------------

_JS_COMMENT = re.compile(r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)|//[^\n]*|/\*.*?\*/""", re.S)
_JS_TEST = re.compile(r"""(?<![\w.$])[xf]?(?:test|it)(?:\.\w+)*\s*\(\s*(["'`])((?:\\.|(?!\1).)*)\1""", re.S)
_JS_CHECK = re.compile(r"(?<![\w.$])(?:expect|assert)\b")
_JS_SKIP = re.compile(r"(?<![\w.$])(?:(?:test|it|describe|suite)(?:\.\w+)*\.(?:skip|only|todo|fixme|fails)\w*"
                      r"|[xf](?:it|describe|test)(?=\s*\())")
_JS_LONGEST = 5000  # characters of one statement


def _js_statement(text: str) -> str:
    """The statement at the start of ``text``, without the white space and quotes a formatter may change."""
    depth, end = 0, len(text)
    for index, char in enumerate(text):
        depth += (char in "([{") - (char in ")]}")
        if depth < 0 or depth == 0 and (char == ";" or char == "\n" and not text[index:].lstrip().startswith(".")):
            end = index
            break
    return re.sub(r",([)\]}])", r"\1", re.sub(r"\s+", "", text[:end]).replace("'", '"'))


def _javascript(text: str) -> dict[str, _Test]:
    text = _JS_COMMENT.sub(lambda found: found[1] or " ", text)
    tests = {"": _Test(lambda renamed: Counter(), Counter(found[0] for found in _JS_SKIP.finditer(text)))}
    starts = list(_JS_TEST.finditer(text))
    for found, following in zip(starts, [*starts[1:], None], strict=True):
        body = text[found.end():following.start() if following else len(text)]
        checks = Counter(_js_statement(body[check.start():][:_JS_LONGEST]) for check in _JS_CHECK.finditer(body))
        name, number = found[2], 1
        while name in tests:  # the same name in another ``describe``
            number += 1
            name = f"{found[2]} ({number})"
        tests[name] = _Test(lambda renamed, checks=checks: checks)
    return tests


# --- which tests run ------------------------------------------------------------------------------------------

_CONFIG_FILE = re.compile(r"pytest\.ini|\.coveragerc|\.mocharc.*|(?:jest|vitest|playwright|karma)\.config\.\w+")
_CONFIG_SECTION = re.compile(r"\s*\[+\s*(?:tool[.:])?(?:pytest|coverage|tox|tests|testenv|run|report)\b.*\]\s*")
_CONFIG_LINE = re.compile(r"(?<!la)test|jest|cov|continue-on-error|\|\|\s*(?:true|:)", re.I)
_CONFTEST_LINE = re.compile(r"skip|xfail|deselect|collect|addopts|filterwarnings")
_RELAXES = re.compile(r"testpaths|python_(?:files|classes|functions)|norecursedirs|addopts|filterwarnings|xfail|skip"
                      r"|(?<!\S)-k\b|ignore|deselect|continue-on|\|\|\s*(?:true|:)|fail.?under|threshold|maxfail|no-cov"
                      r"|passWithNoTests|exclude|omit|if:\s*false", re.I)


def _config_lines(path: str, text: str) -> Counter[str] | None:
    """The lines that decide which tests run and what counts as a failure; ``None`` for any other file."""
    name = PurePosixPath(path).name
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith(("#", "//"))]
    if _CONFIG_FILE.fullmatch(name):
        return Counter(lines)
    if name in ("pyproject.toml", "setup.cfg", "tox.ini") or path == ".agent-harness/config.toml":
        kept, inside = [], False
        for line in lines:
            if re.fullmatch(r"\[+\s*[A-Za-z][^,]*\]", line):
                inside = bool(_CONFIG_SECTION.fullmatch(line))
            kept += [line] * inside
        return Counter(kept)
    if name == "conftest.py":
        return Counter(line for line in lines if _CONFTEST_LINE.search(line))
    if name in ("package.json", "Makefile", "noxfile.py") or path.startswith(".github/workflows/"):
        return Counter(line for line in lines
                       if _CONFIG_LINE.search(line) and not re.search(r'":\s*"[\^~<>=]*\d', line))  # not a version
    return None


# --- the comparison ---------------------------------------------------------------------------------------------

def _reader(path: str) -> Callable[[str], dict[str, _Test]] | None:
    name, parts = PurePosixPath(path).name, PurePosixPath(path).parts
    if re.fullmatch(r"test_.*\.py|.*_test\.py|tests?\.py", name):
        return _python
    script = re.search(r"\.[cm]?[jt]sx?$", name)
    return _javascript if script and ("__tests__" in parts or re.search(r"[._-](?:test|spec)\.\w+$", name)) else None


def _finding(kind: str, file: str, test: str, before: Counter[str], after: Counter[str]) -> dict[str, Any]:
    old, new = sorted(before.elements()), sorted(after.elements())
    identity = hashlib.sha256(json.dumps([kind, file, test, old, new]).encode()).hexdigest()[:12]
    excerpts = [" ".join("; ".join(lines).split())[:_EXCERPT] for lines in (old, new)]
    return {"id": identity, "kind": kind, "file": file, "test": test, "before": excerpts[0], "after": excerpts[1]}


def _compare(file: str, name: str, old: _Test, new: _Test) -> Iterator[dict[str, Any]]:
    before, after = old.checks(old.names - new.names), new.checks(new.names - old.names)
    if gone := before - after:
        added = after - before
        yield _finding("assert_removed" if added.total() < gone.total() else "assert_changed", file, name, gone, added)
    if skips := new.skips - old.skips:
        yield _finding("skip_added", file, name, Counter(), skips)


def _tests(files: dict[str, tuple[str, str]]) -> Iterator[dict[str, Any]]:
    """Compare the test files; ``files``: path → text in the base and in the head ("" where there is none)."""
    old: dict[str, dict[str, _Test]] = {}
    new: dict[str, dict[str, _Test]] = {}
    for path, (before, after) in files.items():
        if read := _reader(path):
            try:
                old[path] = read(before) if before else {}
            except (SyntaxError, ValueError):
                old[path] = {}  # it tested nothing
            try:
                new[path] = read(after)
            except (SyntaxError, ValueError) as error:
                new[path] = {}
                if old[path]:
                    line = f"line {getattr(error, 'lineno', '?')}"
                    yield _finding("unreadable", path, "", Counter(), Counter([line]))
                    old[path] = {}
    fresh = {name: test for path, tests in new.items() for name, test in tests.items()
             if name and name not in old[path]}
    renamed = [test.checks(set()) for test in fresh.values()]
    for path, tests in old.items():
        missing = []
        for name, test in tests.items():
            if now := new[path].get(name) or fresh.get(name):  # the second: moved to another file
                yield from _compare(path, name, test, now)
            elif name and not name.endswith("::"):
                checks = test.checks(set())
                if not checks or not any(checks <= each for each in renamed):
                    missing.append((name, checks))
        if missing and not files[path][1]:
            yield _finding("test_deleted", path, "", Counter(name for name, _checks in missing), Counter())
        else:
            yield from (_finding("test_deleted", path, name, checks, Counter()) for name, checks in missing)


def _configuration(files: dict[str, tuple[str, str]]) -> Iterator[dict[str, Any]]:
    for path, texts in files.items():
        before, after = (_config_lines(path, text) or Counter() for text in texts)
        gone, added = before - after, after - before
        if gone or any(_RELAXES.search(line) for line in added):
            yield _finding("config_changed", path, "", gone, added)


def weakened(cwd: Path, base: str, head: str = "HEAD") -> list[dict[str, Any]]:
    """``{id, kind, file, test, before, after}`` for every change to a test or its configuration that needs a reason."""
    files: dict[str, tuple[str, str]] = {}
    findings = []
    paths = [entry for entry in gitops.branch_diff(cwd, base, head)
             if _reader(entry.path) or _config_lines(entry.path, "") is not None]
    for entry in paths[:MAX_FILES]:
        texts = [gitops.file_text(cwd, revision, entry.path, MAX_BYTES) if mode.startswith("100") else ""
                 for revision, mode in ((base, entry.old_mode), (head, entry.new_mode))]
        if None in texts:
            findings.append(_finding("not_compared", entry.path, "", Counter(), Counter([f"over {MAX_BYTES} bytes"])))
        else:
            files[entry.path] = (texts[0], texts[1])
    try:
        findings += [*_tests(files), *_configuration(files)]
    except RecursionError:
        findings.append(_finding("not_compared", "", "", Counter(), Counter(["code that is nested too deeply"])))
    if len(paths) > MAX_FILES:
        findings.append(_finding("not_compared", "", "", Counter(), Counter(each.path for each in paths[MAX_FILES:])))
    if len(findings) > MAX_FINDINGS:
        rest = Counter(each["id"] for each in findings[MAX_FINDINGS - 1:])
        findings[MAX_FINDINGS - 1:] = [_finding("more", "", "", Counter(), rest)]
    return findings


def changed_tests(settings: Settings, cwd: Path, base: str, head: str = "HEAD") -> list[dict[str, Any]]:
    """``weakened``, unless the user's configuration turned it off."""
    return weakened(cwd, base, head) if settings.section("tests").get("integrity", True) else []


def describe(item: dict[str, Any]) -> str:
    """One line of Markdown. Code spans: no name in a test may notify somebody on GitHub."""
    def code(text: str) -> str:
        return "`" + text.replace("`", "'") + "`" if text else "nothing"

    place = item["file"] + (f"::{item['test']}" if item["test"] else "")
    return f"{code(place)} {item['kind']}: {code(item['before'])} → {code(item['after'])}"
