"""Existing tests that a change weakens, found by comparing two commits. Nothing from the repository runs.

The base commit is the reference. A finding is a question to the reviewer, not a verdict: a test may change with the
behaviour it checks, but not without a word.

Compared are the functions of a test file that check something, helpers and fixtures included, the constants they read,
and what keeps a test from running. Not seen: another input for the same assertion; a value that a call, a fixture or
another file gives; a mock that replaces the code under test; helpers outside the test directories; languages other than
Python and JavaScript/TypeScript. A renamed helper or constant is a finding in each test that uses it. JavaScript is
compared as text, so a renamed variable is reported there, and an early ``return`` or an ``if`` around an assertion is
not.

The files are an agent's work and may be hostile: no step takes the square of a file's size, and a file that cannot be
read is a finding of its own that hides nothing in the others.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import json
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from . import gitops
from .config import Settings

MAX_BYTES, MAX_FILES, MAX_FINDINGS = 300_000, 300, 40
_EXCERPT = 400  # characters of the old and of the new text in a finding
_LONGEST = 500  # characters of one fact; what is cut is still compared, by its hash
_MANY = 50  # lines of a module or a class that can skip, and characters of a class name; the rest counts as a hash
_UNREADABLE = (SyntaxError, ValueError, RecursionError, MemoryError)  # what Python raises for code it cannot parse


@dataclass
class _Part:
    """A function, a class or a constant of a test file, or what its other statements do (name ``""``)."""
    facts: Counter[str] = field(default_factory=Counter)  # what it checks
    skips: Counter[str] = field(default_factory=Counter)  # what keeps it, or a part of it, from running
    outer: list[Counter[str]] = field(default_factory=list)  # the skips of its module and classes
    test: bool = False
    setup: bool = False  # runs before tests that do not name it
    body: str = ""       # a hash of all of it but its name
    reads: set[str] = field(default_factory=set)  # names that its checks use


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _short(text: str, longest: int = _LONGEST) -> str:
    return text if len(text) <= longest else f"{text[:longest]}… {_hash(text)[:12]}"


def _few(lines: Counter[str]) -> Counter[str]:
    """``lines``, with one line in place of all after the first ``_MANY``: they are compared for every test inside."""
    rest = list(lines.items())[_MANY:]
    return Counter(dict([*list(lines.items())[:_MANY], (f"… {_hash(repr(rest))[:12]}", 1)])) if rest else lines


# --- Python ---------------------------------------------------------------------------------------------

_CHECK = re.compile(r"_*assert\w*|raises|warns|deprecated_call|fail|expect")
_SKIPS = {"skip", "skipif", "skipIf", "skipUnless", "skipTest", "SkipTest", "xfail", "importorskip", "expectedFailure"}
_SETTINGS = {"__test__", "collect_ignore", "collect_ignore_glob"}
_HARMLESS_MARKS = {"parametrize", "usefixtures", "asyncio", "anyio"}
_BROAD = {"Exception", "BaseException", "AssertionError"}
_SETUP = re.compile(r"setup\w*|setUp\w*|asyncSetUp")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SEVERAL = (ast.List, ast.Tuple, ast.Set)
_LITERAL = (ast.Constant, *_SEVERAL, ast.Dict, ast.UnaryOp, ast.BinOp, ast.JoinedStr, ast.FormattedValue, ast.Name,
            ast.Attribute, ast.Starred, ast.expr_context, ast.operator, ast.unaryop)


class _Blank(ast.NodeTransformer):
    """Puts ``_`` in place of ``names``."""

    def __init__(self, names: set[str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return ast.Name("_", node.ctx) if node.id in self.names else node


def _words(node: ast.AST) -> set[str]:
    return {each.id if isinstance(each, ast.Name) else each.attr for each in ast.walk(node)
            if isinstance(each, ast.Name | ast.Attribute)}


def _last(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _stored(scope: ast.AST) -> set[str]:
    """The names that ``scope`` gives a value, its arguments included."""
    return {each.arg if isinstance(each, ast.arg) else each.id for each in ast.walk(scope)
            if isinstance(each, ast.arg) or isinstance(each, ast.Name) and isinstance(each.ctx, ast.Store)}


def _named(node: ast.AST) -> str:
    """The name that the assignment ``node`` gives a value, if it is one name."""
    target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else (
        node.target if isinstance(node, ast.AnnAssign) and node.value else None)
    return target.id if isinstance(target, ast.Name) else ""


def _skipping(node: ast.AST) -> bool:
    """A decorator or a statement outside functions that can keep tests from running."""
    return any(isinstance(each, ast.Name) and (each.id in _SETTINGS
                                               or each.id in _SKIPS and isinstance(each.ctx, ast.Load))
               or isinstance(each, ast.Attribute) and (each.attr in _SKIPS or _last(each.value) == "mark"
                                                       and each.attr not in _HARMLESS_MARKS)
               for each in ast.walk(node))


def _ends(node: ast.AST, raised: bool) -> bool:
    """An expression that skips the test when it is evaluated, or ``raised``."""
    return any(isinstance(each, ast.Call) and _last(each.func) in _SKIPS or raised and _last(each) in _SKIPS
               for each in ast.walk(node))


def _cases(decorators: list[ast.expr]) -> Iterator[ast.expr]:
    """What parametrizes a test: the lists of cases in its decorators."""
    for each in decorators:
        if isinstance(each, ast.Call) and (name := _last(each.func)) in ("parametrize", "expand", "fixture"):
            yield from each.args[1:2] if name == "parametrize" else each.args[:1]
            yield from (keyword.value for keyword in each.keywords if keyword.arg in ("argvalues", "params"))


class _Checks:
    """The facts of one function: its assertions, each with what decides if it counts, its cases, and its literals.
    The same for what ends it early."""

    def __init__(self, decorators: list[ast.expr], body: list[ast.stmt], helpers: set[str], blank: set[str],
                 test: bool = False) -> None:
        self.helpers, self.blank, self.test = helpers, blank, test
        self.inner = 0  # how many functions inside this one we are in
        self.facts: Counter[str] = Counter()
        self.skips = Counter(self.text(each) for each in decorators if _skipping(each))
        self.found = 0
        self.reads: set[str] = set()   # names whose whole value counts
        self.loops: set[str] = set()   # names of lists of cases
        self.values: list[tuple[str, ast.expr]] = []
        for case in _cases(decorators):
            self.several(case, "case ")
        self.walk(body, "")
        values: dict[str, list[ast.expr]] = {}
        for name, value in self.values:
            values.setdefault(name, []).append(value)
        stored = Counter(each.id for statement in body for each in ast.walk(statement)
                         if isinstance(each, ast.Name) and isinstance(each.ctx, ast.Store))
        pending, seen = [*self.reads, *self.loops], set()
        while pending:
            if (name := pending.pop()) in seen:
                continue
            seen.add(name)
            shown, given = "_" if name in blank else name, values.get(name, ())
            if stored[name] > len(given):  # a literal in its place would be the answer instead of the question
                self.facts[f"with {shown} computed"] += 1
            for value in given:
                if name in self.reads or not isinstance(value, _SEVERAL):
                    self.fact(f"{shown} = ", value)
                else:
                    self.several(value, f"{shown}: ")
                pending += _words(value)

    def text(self, node: ast.AST) -> str:
        return _short(ast.unparse(_Blank(self.blank).visit(copy.deepcopy(node)) if self.blank else node))

    def fact(self, where: str, node: ast.AST, *, read: bool = True) -> None:
        self.facts[_short(where + self.text(node))] += 1
        self.found += 1
        if read:
            self.reads |= _words(node)

    def several(self, node: ast.expr, where: str) -> None:
        """One fact for each case; a name is followed to its value."""
        for each in node.elts if isinstance(node, _SEVERAL) else [node]:
            self.fact(where, each, read=not isinstance(node, ast.Name))
        if isinstance(node, ast.Name):
            self.loops.add(node.id)

    def checks(self, node: ast.AST) -> bool:
        for each in ast.walk(node):
            if (name := _last(each)) and (_CHECK.fullmatch(name) or name in self.helpers and (
                    isinstance(each, ast.Name) or _last(each.value) in ("self", "cls"))):  # type: ignore[attr-defined]
                return True
        return False

    def conditions(self, node: ast.stmt) -> dict[str, str]:
        """What decides if the statements inside ``node`` count, by the field that holds them."""
        if isinstance(node, ast.If | ast.While):
            test = self.text(node.test)
            return {"body": f"if {test}: ", "orelse": f"if not ({test}): "}
        if isinstance(node, ast.Try | ast.TryStar) and any(
                each.type is None or _words(each.type) & _BROAD for each in node.handlers):
            return {"body": "try: "}
        if isinstance(node, ast.With | ast.AsyncWith) and any(
                (words := _words(item.context_expr)) & {"suppress", "raises"} and words & _BROAD
                for item in node.items):
            return {"body": "try: "}
        return {}

    def walk(self, statements: list[ast.stmt], where: str) -> None:
        for node in statements:
            if isinstance(node, ast.Assert):
                self.fact(f"{where}assert ", node.test)
            elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
                self.inner += 1
                self.walk(node.body, where)
                self.inner -= 1
            elif isinstance(node, ast.For | ast.AsyncFor):
                before = self.found
                followed = isinstance(node.iter, (*_SEVERAL, ast.Name))
                self.walk(node.body, _short(where + ("for: " if followed else f"for {self.text(node.iter)}: ")))
                if self.found > before and followed:  # without a check inside, the cases are only an input
                    self.several(node.iter, f"{where}for ")
                elif self.found > before:
                    self.loops |= _words(node.iter)
                self.walk(node.orelse, where)
            else:
                if (name := _named(node)) and all(isinstance(each, _LITERAL) for each in ast.walk(node.value)):
                    self.values.append((name, node.value))  # type: ignore[attr-defined]
                if isinstance(node, ast.Return) and self.test and not self.inner:
                    self.skips[_short(f"{where}return")] += 1
                inside = self.conditions(node)
                for part, value in ast.iter_fields(node):
                    children = value if isinstance(value, list) else [value]
                    for child in children:
                        if isinstance(child, ast.expr | ast.withitem):
                            if self.checks(child):
                                self.fact(where, child)
                            if not self.inner and _ends(child, isinstance(node, ast.Raise)):
                                self.skips[_short(where + self.text(child))] += 1
                        elif isinstance(child, ast.ExceptHandler | ast.match_case):
                            self.walk(child.body, _short(where + "except: "))
                    self.walk([child for child in children if isinstance(child, ast.stmt)],
                              _short(where + inside.get(part, "")))


def _parse(text: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an invalid escape in a string
        return ast.parse(text.removeprefix("\ufeff"))


class _Module:
    """The functions, the classes and the constants of a Python test file."""

    def __init__(self, text: str) -> None:
        self.tree = _parse(text)
        self.functions: dict[str, Any] = {}
        self.around: dict[str, list[str]] = {}  # why pytest may not run a function that is there
        self.classes: dict[str, list[ast.expr]] = {"": []}  # with their decorators
        self.skips: dict[str, Counter[str]] = {"": Counter()}
        self.constants: dict[str, ast.expr] = {}
        self.visit(self.tree.body, "", [])
        self.skips = {name: _few(lines) for name, lines in self.skips.items()}

    def visit(self, statements: Iterable[ast.stmt], prefix: str, around: list[str]) -> None:
        for node in statements:
            if isinstance(node, _FUNCTIONS):
                self.functions[prefix + node.name], self.around[prefix + node.name] = node, around
            elif isinstance(node, ast.ClassDef):
                name = f"{prefix}{_short(node.name, _MANY)}::"
                self.classes[name] = node.decorator_list
                self.skips[name] = Counter(ast.unparse(each) for each in node.decorator_list if _skipping(each))
                hidden = not (node.name.startswith("Test") or node.bases) or any(
                    isinstance(each, _FUNCTIONS) and each.name == "__init__" for each in node.body)
                self.visit(node.body, name, [*around, *[f"class {_short(node.name)} is not collected"] * hidden])
            elif isinstance(node, ast.If):
                test = _short(ast.unparse(node.test))
                self.visit(node.body, prefix, [*around, f"if {test}"])
                self.visit(node.orelse, prefix, [*around, f"if not ({test})"])
            elif isinstance(node, ast.Try | ast.With):
                for each in (node.body, getattr(node, "orelse", []), getattr(node, "finalbody", []),
                             *(handler.body for handler in getattr(node, "handlers", []))):
                    self.visit(each, prefix, around)
            else:
                if name := _named(node):
                    self.constants[prefix + name] = node.value  # type: ignore[attr-defined]
                if _skipping(node):
                    self.skips[prefix][_short(ast.unparse(node))] += 1

    def helpers(self) -> set[str]:
        """The functions that are no tests and check something, themselves or through another one."""
        users: dict[str, list[str]] = {}
        found = []
        todo: list[tuple[ast.AST, int]] = [(self.tree, 0)]
        while todo:
            node, depth = todo.pop()
            todo += [(each, depth + isinstance(node, _FUNCTIONS)) for each in ast.iter_child_nodes(node)]
            if isinstance(node, _FUNCTIONS) and depth < 3:  # what is deeper counts for the ones around it
                words = _words(node) - _stored(node)
                if any(isinstance(each, ast.Assert) for each in ast.walk(node)) or any(map(_CHECK.fullmatch, words)):
                    found.append(node.name)
                for word in words:
                    users.setdefault(word, []).append(node.name)
        seen: set[str] = set()
        while found:
            if (name := found.pop()) not in seen:
                seen.add(name)
                found += users.get(name, ())
        return {name for name in seen if not name.startswith("test")}

    def parts(self, other: _Module, helpers: set[str]) -> dict[str, _Part]:
        """Its functions and classes. A local name that the same function of ``other`` does not have is left blank."""
        found = {}
        for name, node in self.functions.items():
            local, same, short = _stored(node), other.functions.get(name), name.rpartition("::")[2]
            test, blank = short.startswith("test"), local - _stored(same) if same else set()
            checks = _Checks(node.decorator_list, node.body, helpers - local, blank, test)
            around = Counter(self.around[name] if test else ())
            part = _Part(checks.facts, checks.skips + around, [self.skips[name[:end]] for end in _prefixes(name)],
                         test, reads=checks.reads | checks.loops)
            part.setup = bool(_SETUP.fullmatch(short)) or any("autouse" in ast.unparse(each)
                                                              for each in node.decorator_list)
            if not same:
                unnamed = copy.copy(node)
                unnamed.name, unnamed.args = "_", copy.copy(node.args)
                if unnamed.args.args and unnamed.args.args[0].arg == "self":  # it can move into a class
                    unnamed.args.args = unnamed.args.args[1:]
                part.body = _hash(ast.unparse(unnamed))
            found[name] = part
        for name, decorators in self.classes.items():
            checks = _Checks(decorators, [], helpers, set())
            found[name] = _Part(checks.facts, self.skips[name], reads=checks.reads | checks.loops)
        return found

    def values(self, reads: set[str]) -> dict[str, _Part]:
        """Its constants. One that no assertion reads as a whole, only cases, counts case by case."""
        found = {}
        for name, value in self.constants.items():
            whole = name.rpartition("::")[2] in reads or not isinstance(value, _SEVERAL)
            facts = Counter(_short(ast.unparse(each)) for each in ([value] if whole else value.elts))
            found[name] = _Part(facts, body=_hash(ast.unparse(value)), reads=_words(value))
        return found


def _prefixes(name: str) -> list[int]:
    """Where the names of the module and of the classes around ``name`` end in it."""
    return [0, *(found.end() for found in re.finditer("::", name))]


def _python(before: str, after: str) -> tuple[dict[str, _Part], dict[str, _Part]]:
    old, new = _Module(before), _Module(after)
    helpers = old.helpers() | new.helpers()
    was, now = old.parts(new, helpers), new.parts(old, helpers)
    reads: set[str] = set()  # the constants that the old checks read, also through another constant
    pending = [word for part in was.values() for word in part.reads]
    by_name: dict[str, list[ast.expr]] = {}
    for name, value in old.constants.items():
        by_name.setdefault(name.rpartition("::")[2], []).append(value)
    while pending:
        if (word := pending.pop()) not in reads:
            reads.add(word)
            pending += [each for value in by_name.get(word, ()) for each in _words(value)]
    whole = {word for name, node in old.functions.items() for word in _whole(node, helpers)}
    was |= {name: part for name, part in old.values(whole).items() if name.rpartition("::")[2] in reads}
    return was, now | new.values(whole)


def _whole(function: Any, helpers: set[str]) -> set[str]:
    """The names that an assertion of ``function`` reads, not only its lists of cases."""
    return _Checks([], function.body, helpers - _stored(function), set()).reads


# --- JavaScript and TypeScript -------------------------------------------------------------------------------

# A string or a comment that is not closed ends with its line or with the file, so nothing is read twice.
_JS_STRING = r"""("(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?|`(?:\\.|[^`\\])*`?)"""
_JS_COMMENT = re.compile(_JS_STRING + r"|//[^\n]*|/\*.*?(?:\*/|\Z)", re.S)
_JS_TOKEN = re.compile(_JS_STRING + r"|([(\[{])|([)\]}])|;|\n", re.S)
_JS_COMMA = re.compile(_JS_STRING + r"|([(\[{])|([)\]}])|,", re.S)
_JS_GOES_ON = re.compile(r"\s*\??\.")
_JS_TEST = re.compile(r"(?<![\w.$])[xf]?(?:test|it)((?:\.\w+)*)\s*(?=[(`])")
_JS_NAME = re.compile(r"""\s*\(\s*(?:(["'`])((?:\\.|(?!\1).)*)\1|([\w.$]+))""", re.S)
_JS_CHECK = re.compile(r"(?<![\w.$])(?:expect|assert)\b(?=\s*[(.])")
_JS_VALUE = re.compile(r"""(?<![\w.$])(?:const|let|var)\s+([\w$]+)\s*=\s*(?=["'`\d\[{-]|(?:true|false|null)\b)""")
_JS_SKIP = re.compile(r"(?<![\w.$])(?:(?:test|it|describe|suite)(?:\.\w+)*\.(?:(?:skip|run)If\s*\([^()\n]{0,200}"
                      r"|(?:skip|only|todo|fixme|fails|failing)\w*)|[xf](?:it|describe|test)(?=\s*\()|this\.skip\b)")
_JS_FIRST = re.compile(r"\.(?:each|for|skipIf|runIf)\b")  # takes something before the title
_JS_WORD = re.compile(r"[\w$]+")
_JS_LONGEST = 5000  # characters of one statement


def _js_end(text: str, start: int, *, group: bool = False) -> int:
    """Where the statement that starts at ``start`` ends, or with ``group`` the brackets or the template there."""
    depth = 0
    for token in _JS_TOKEN.finditer(text, start, len(text) if group else min(len(text), start + _JS_LONGEST)):
        depth += bool(token[2]) - bool(token[3])
        if group:
            if depth <= 0:
                return token.end()
        elif depth < 0 or not depth and (token[0] == ";" or token[0] == "\n"
                                         and not _JS_GOES_ON.match(text, token.end())):
            return token.start()
    return len(text) if group else min(len(text), start + _JS_LONGEST)


def _js_plain(text: str) -> str:
    """Without the white space, quotes and commas that a formatter may change."""
    return re.sub(r",([)\]}])", r"\1", re.sub(r"\s+", "", text).replace("'", '"'))


def _js_statements(pattern: re.Pattern[str], text: str) -> Iterator[tuple[re.Match[str], str]]:
    at = 0
    while found := pattern.search(text, at):
        at = max(_js_end(text, found.start()), found.end())
        yield found, text[found.start():at]


def _js_rows(table: str) -> list[str]:
    """The cases of a table: the lines of a template, or the elements of the first array."""
    if table.startswith("`"):
        return table.splitlines()[1:]
    rows, depth, at = [], 0, table.find("[") + 1
    for token in _JS_COMMA.finditer(table, at - 1) if at else ():
        depth += bool(token[2]) - bool(token[3])
        if depth < 1 or depth == 1 and token[0] == ",":
            rows.append(table[at:token.start()])
            at = token.end()
        if depth < 1:
            break
    return rows


@dataclass
class _Script:
    parts: dict[str, _Part]
    reads: set[str] = field(default_factory=set)   # names that its checks use
    tables: set[str] = field(default_factory=set)  # names that its tables of cases use
    values: list[tuple[str, str, str, list[str]]] = field(default_factory=list)  # test, constant, statement, elements


def _js_parts(text: str) -> _Script:
    text = _JS_COMMENT.sub(lambda found: found[1] or " ", text)
    parts = {"": _Part(skips=_few(Counter(_js_plain(found[0]) for found in _JS_SKIP.finditer(text))))}
    script = _Script(parts)
    starts, bodies, names, at = [], {}, Counter(), 0
    for found in _JS_TEST.finditer(text):
        if found.start() < at:  # inside the table of the one before
            continue
        at = _js_end(text, found.end(), group=True) if _JS_FIRST.search(found[1]) else found.end()
        title = _JS_NAME.match(text, at)
        name = _short(" ".join((title[2] or title[3] or "").split()), 200) if title else "?"
        names[name] += 1  # the same name in another ``describe``
        starts.append((found.start(), text[found.end():at], at, title.end() if title else at,
                       f"{name} ({names[name]})" if names[name] > 1 or not name else name))
    for (_start, table, begin, titled, name), following in zip(starts, [*starts[1:], (len(text),)], strict=False):
        rows = Counter(f"case {_short(row)}" for each in _js_rows(table) if (row := _js_plain(each)))
        parts[name] = _Part(rows, outer=[parts[""].skips], test=True,
                            body=_hash(_js_plain(table + text[titled:following[0]])))
        bodies[name] = text[begin:following[0]]
        script.tables |= set(_JS_WORD.findall(table))
    bodies[""] = text[:starts[0][0]] if starts else text
    for name, body in bodies.items():
        for _found, statement in _js_statements(_JS_CHECK, body):
            parts[name].facts[_short(_js_plain(statement))] += 1
            script.reads |= set(_JS_WORD.findall(statement))
        for found, statement in _js_statements(_JS_VALUE, body):
            value = statement[found.end() - found.start():]
            script.values.append((name, found[1], _short(_js_plain(statement)),
                                  [f"{found[1]}: {_short(_js_plain(each))}" for each in _js_rows(value)]
                                  if value.startswith("[") else []))
    return script


def _javascript(before: str, after: str) -> tuple[dict[str, _Part], dict[str, _Part]]:
    old, new = _js_parts(before), _js_parts(after)
    reads, tables = old.reads | new.reads, old.tables | new.tables
    for script in (old, new):
        for test, name, statement, elements in script.values:
            if name in reads or name in tables and not elements:
                script.parts[test].facts[statement] += 1
            elif name in tables:  # only a list of cases: one more is no finding
                script.parts[test].facts.update(elements)
    return old.parts, new.parts


# --- which tests run ------------------------------------------------------------------------------------------

_CONFIG_FILE = re.compile(r"pytest\.ini|\.coveragerc|\.mocharc.*|(?:jest|vitest|playwright|karma)\.config\.\w+")
_CONFIG_SECTION = re.compile(r"\s*\[+\s*(?:tool[.:])?(?:pytest|coverage|tox|tests|testenv|run|report)\b.*\]\s*")
_CONFIG_LINE = re.compile(r"(?<!la)test|jest|cov|continue-on-error|\|\|\s*(?:true|:)|if:\s*false|\bexit\s+0\b", re.I)
_RELAXES = re.compile(r"testpaths|python_(?:files|classes|functions)|norecursedirs|addopts|filterwarnings|xfail|skip"
                      r"|(?<![\w-])-k\b|\s-m\s+[\"']?not\b|[\"']-m[\"'](?!\s*,\s*[\"'](?:pytest|unittest))"
                      r"|ignore|deselect|collection_modifyitems|continue-on|\|\|\s*(?:true|:)|\bexit\s+0\b"
                      r"|exitstatus|fail.?under|threshold|maxfail|no-cov|passWithNoTests|exclude|omit"
                      r"|if:\s*false", re.I)


def _hooks(text: str) -> Iterator[str]:
    """The pytest hooks of a ``conftest.py``, whole: any line of one can drop a test. Its fixtures are compared like
    those of a test file, and that also reports a file that cannot be read."""
    with contextlib.suppress(*_UNREADABLE):
        yield from (_short(ast.unparse(node), 2000) for node in _parse(text).body
                    if isinstance(node, _FUNCTIONS) and node.name.startswith("pytest_"))


def _config_lines(path: str, text: str) -> Counter[str] | None:
    """The lines that decide which tests run and what counts as a failure; ``None`` for any other file."""
    name = PurePosixPath(path).name
    lines = [_short(line.strip(), 2000) for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith(("#", "//"))]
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
        return Counter(_hooks(text))
    if name in ("package.json", "Makefile", "noxfile.py") or path.startswith(".github/workflows/"):
        return Counter(line for line in lines if _CONFIG_LINE.search(line)  # not the version of a package or an action
                       and not re.search(r'":\s*"[\^~<>=]*\d', line) and not re.match(r"(?:-\s*)?uses:", line))
    return None


# --- the comparison ---------------------------------------------------------------------------------------------

_Reader = Callable[[str, str], tuple[dict[str, _Part], dict[str, _Part]]]
_COLLECTED = re.compile(r"test_.*\.py|.*_test\.py|tests?\.py")


def _reader(path: str) -> _Reader | None:
    name, parts = PurePosixPath(path).name, PurePosixPath(path).parts
    if _COLLECTED.fullmatch(name) or name == "conftest.py" or (
            name.endswith(".py") and {"test", "tests"} & set(parts)):
        return _python
    script = re.search(r"\.[cm]?[jt]sx?$", name)
    return _javascript if script and ("__tests__" in parts or re.search(r"[._-](?:test|spec)\.\w+$", name)) else None


def _finding(kind: str, file: str, test: str, before: Counter[str], after: Counter[str], *, of: Any = None
             ) -> dict[str, Any]:
    """``of``: what the finding is about when its text does not say all of it. Another content is another id."""
    old, new = sorted(before.elements()), sorted(after.elements())
    identity = _hash(json.dumps([kind, file, test, old, new, of]))[:12]
    excerpts = [" ".join("; ".join(lines).split())[:_EXCERPT] for lines in (old, new)]
    return {"id": identity, "kind": kind, "file": file, "test": test, "before": excerpts[0], "after": excerpts[1]}


def _differences(file: str, name: str, old: _Part, new: _Part) -> Iterator[dict[str, Any]]:
    if gone := old.facts - new.facts:
        added = new.facts - old.facts
        yield _finding("assert_removed" if added.total() < gone.total() else "assert_changed", file, name, gone, added)
    if skips := new.skips - old.skips:
        yield _finding("skip_added", file, name, Counter(), skips)


def _tests(files: dict[str, tuple[str, str]]) -> Iterator[dict[str, Any]]:
    """Compare the test files; ``files``: path → text in the base and in the head ("" where there is none)."""
    missing: dict[tuple[str, str], _Part] = {}
    fresh: dict[tuple[str, str], _Part] = {}
    reads: set[str] = set()
    for path, texts in files.items():
        if not (read := _reader(path)):
            continue
        try:
            old, new = read(*texts)
        except _UNREADABLE as error:
            line = f"{type(error).__name__}, line {getattr(error, 'lineno', None) or '?'}"
            yield _finding("unreadable", path, "", Counter(), Counter([line]), of=[_hash(text) for text in texts])
            continue
        name = PurePosixPath(path).name
        collected = not name.endswith(".py") or bool(_COLLECTED.fullmatch(name))
        for part in () if collected else (*old.values(), *new.values()):
            if part.test:
                part.skips["pytest does not collect this file"] += 1
        # A new test file can say when it runs. A new conftest.py says it for the tests that were there.
        old, new = old if texts[0] or name == "conftest.py" else {}, new if texts[1] else {}
        for name, part in old.items():
            if name in new:
                yield from _differences(path, name, part, new[name])
            else:
                missing[path, name] = part
        for name, part in new.items():
            reads |= part.reads
            if name not in old:
                fresh[path, name] = part
                if part.setup and part.skips and (texts[0] or not collected):  # it runs before tests that were there
                    yield _finding("skip_added", path, name, Counter(), part.skips)
    yield from _missing(files, missing, fresh, reads)


def _missing(files: dict[str, tuple[str, str]], missing: dict[tuple[str, str], _Part],
             fresh: dict[tuple[str, str], _Part], reads: set[str]) -> Iterator[dict[str, Any]]:
    """The tests that are not where they were. One that was only moved or renamed is there with the same body; each new
    test stands for one old one."""
    same: dict[tuple[str, bool], list[tuple[str, str]]] = {}
    for place, part in reversed(fresh.items()):
        same.setdefault((part.body, part.test), []).append(place)
    left = []
    for (path, name), part in missing.items():
        if part.body and (places := same.get((part.body, part.test))):
            place = places.pop() if part.test else places[-1]
            if skips := sum(fresh[place].outer, fresh[place].skips) - sum(part.outer, part.skips):
                yield _finding("skip_added", *place, Counter(), skips)
            fresh[place] = _Part()
        else:
            left.append((path, name, part))
    named = {name: (path, part) for (path, name), part in fresh.items() if part.body}
    deleted: dict[str, list[str]] = {}
    for path, name, part in left:
        if not part.test and name.rpartition("::")[2] not in reads:
            continue  # the tests that used it were compared
        if name in named:
            place, now = named[name]
            yield _finding("test_moved", place, name, part.facts - now.facts + Counter([f"moved from {path}"]),
                           now.facts - part.facts or Counter(["other code, the same checks"]), of=now.body)
        elif part.test and not files[path][1]:
            deleted.setdefault(path, []).append(name)
        else:
            yield _finding("test_deleted", path, name, part.facts, Counter())
    yield from (_finding("test_deleted", path, "", Counter(names), Counter()) for path, names in deleted.items())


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
            findings.append(_finding("not_compared", entry.path, "", Counter(), Counter([f"over {MAX_BYTES} bytes"]),
                                     of=[entry.old, entry.new]))
        else:
            files[entry.path] = (texts[0], texts[1])
    findings += [*_tests(files), *_configuration(files)]
    if len(paths) > MAX_FILES:
        rest = paths[MAX_FILES:]
        findings.append(_finding("not_compared", "", "", Counter(), Counter(each.path for each in rest),
                                 of=[each.new for each in rest]))
    if len(findings) > MAX_FINDINGS:
        more = findings[MAX_FINDINGS - 1:]
        places = Counter(f"{each['file']}::{each['test']}" for each in more)
        findings[MAX_FINDINGS - 1:] = [_finding("more", "", "", Counter(), places, of=[each["id"] for each in more])]
    return findings


def changed_tests(settings: Settings, cwd: Path, base: str, head: str = "HEAD") -> list[dict[str, Any]]:
    """``weakened``, unless the user's configuration turned it off."""
    return weakened(cwd, base, head) if settings.section("tests").get("integrity", True) else []


def describe(item: dict[str, Any]) -> str:
    """One line of Markdown. Code spans: no name in a test may notify somebody on GitHub."""
    def code(text: str) -> str:
        return "`" + _short(" ".join(text.replace("`", "'").split()), _EXCERPT) + "`" if text.strip() else "nothing"

    place = item["file"] + (f"::{item['test']}" if item["test"] else "")
    return f"{code(place)} {item['kind']}: {code(item['before'])} → {code(item['after'])}"
