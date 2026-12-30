"""Task graphs: validation, write-set safety, overlap edges and the approval hash.

``validate_graph`` is the single gate between a graph (written by a person today, by a planner in
S2) and the supervisor. It rejects everything unsafe or ambiguous and collects *all* problems in
``GraphError.errors``.

Write sets are checked before any agent runs, from the raw text. A glob is judged by what it can
reach, not by what it matches today, so a graph cannot name a protected path indirectly.

Glob semantics (also used for overlap): ``*``, ``?`` and ``[]`` match inside one path component;
a whole-component ``**`` matches zero or more components. Consequence: write sets must name
explicit directories. ``*``, ``**`` and any glob that could reach ``.git``, a protected path, a
credential store or a secret-shaped file name are rejected.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import heapq
import json
import os
import re
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

from . import budget, gitops
from .backends import get_backend
from .config import PACKAGE_DIR, ConfigError, Settings
from .core import shell_policy
from .core.graph import GraphError
from .pipeline import _check_schema, _validate

GRAPH_SCHEMA = PACKAGE_DIR / "schemas" / "task_graph.json"
ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,23}$")
GLOB_CHARS = "*?["
STRIPPED = ("status", "attempt", "budget", "result", "replaces")  # set by the supervisor, never by a model
DEFAULT_BACKEND = {"code": "coding", "read": "research", "synthesize": "research"}
MAX_GLOB_MATCHES = 2000
FIXED_SECRET_PROBES = (".env", ".env.local", "x.env", "x.pem", "x.key", "x.p12", "id_rsa", "id_rsa.pub",
                       "credentials.json")


def is_glob(entry: str) -> bool:
    return any(char in entry for char in GLOB_CHARS)


def _components(entry: str) -> list[str]:
    return [part for part in entry.strip("/").casefold().split("/") if part and part != "."]


# --- glob matching -----------------------------------------------------------

def glob_reaches(glob: list[str], path: list[str]) -> bool:
    """True when the glob can match ``path``, an ancestor of it, or something under it.

    Both are lists of casefolded components; a ``**`` component matches zero or more components.
    """
    def reach(gi: int, pi: int) -> bool:
        if pi == len(path) or gi == len(glob):
            return True  # the glob matched ``path`` itself, an ancestor of it, or is free below it
        if glob[gi] == "**":
            return reach(gi + 1, pi) or reach(gi, pi + 1)
        return fnmatch.fnmatchcase(path[pi], glob[gi]) and reach(gi + 1, pi + 1)

    return reach(0, 0)


def _component_overlap(first: str, second: str) -> bool:
    if first == second:
        return True
    first_glob, second_glob = is_glob(first), is_glob(second)
    if first_glob and second_glob:
        return True  # two patterns: assume a common match (conservative)
    if first_glob:
        return fnmatch.fnmatchcase(second, first)
    if second_glob:
        return fnmatch.fnmatchcase(first, second)
    return False


def parts_overlap(first: list[str], second: list[str]) -> bool:
    """Could one path be matched by both entries, or lie under what the other matches (directory containment)?"""
    if not first or not second:
        return True
    if first[0] == "**":
        return parts_overlap(first[1:], second) or parts_overlap(first, second[1:])
    if second[0] == "**":
        return parts_overlap(first, second[1:]) or parts_overlap(first[1:], second)
    return _component_overlap(first[0], second[0]) and parts_overlap(first[1:], second[1:])


def entries_overlap(first: str, second: str) -> bool:
    return parts_overlap(_components(first), _components(second))


# --- write-set rules ------------------------------------------------------------

def _brackets_balanced(part: str) -> bool:
    """Every ``[`` opens a class that closes, and no ``]`` stands alone (fnmatch's reading of a class)."""
    index = 0
    while index < len(part):
        char = part[index]
        if char == "[":
            end = index + 1
            if end < len(part) and part[end] in "!^":
                end += 1
            if end < len(part) and part[end] == "]":
                end += 1  # a leading ']' is a member of the class
            while end < len(part) and part[end] != "]":
                end += 1
            if end >= len(part):
                return False
            index = end + 1
        elif char == "]":
            return False
        else:
            index += 1
    return True


def _normalize(entry: Any) -> tuple[str | None, str | None]:
    """Raw-text rules first, then collapse ``.`` and ``//``. Returns (normalised, error)."""
    if not isinstance(entry, str) or not entry.strip():
        return None, "empty path"
    if "\0" in entry:
        return None, "NUL in path"
    if "\\" in entry:
        return None, "backslash in path"
    if entry.startswith(("/", "~")) or os.path.isabs(entry):
        return None, "absolute or home path"
    raw = entry.split("/")
    if ".." in raw:
        return None, "'..' component"
    if any(part.casefold() == ".git" for part in raw):
        return None, "'.git' component"
    if not all(_brackets_balanced(part) for part in raw):
        return None, "unbalanced '[' or ']' in a path component"  # '[/]' could be read as a class matching '/'
    parts = [part for part in raw if part not in ("", ".")]
    if not parts:
        return None, "empty path"
    return "/".join(parts), None


def _symlink_error(root: Path, parts: list[str]) -> str | None:
    """Every existing literal prefix (a dangling symlink counts) must resolve inside the repository."""
    root_resolved = root.resolve()
    current = root
    for part in parts:
        if is_glob(part):
            break
        current = current / part
        if current.is_symlink() or current.exists():
            try:
                target = current.resolve()
            except (OSError, RuntimeError):
                return f"{current.relative_to(root).as_posix()}: cannot be resolved"
            if not target.is_relative_to(root_resolved):
                return f"{current.relative_to(root).as_posix()}: resolves outside the repository"
        else:
            break
    return None


def _links(settings: Settings) -> list[str]:
    return [item.strip("/") for item in settings.section("worktree").get("link") or [] if item.strip("/")]


def _literal_errors(settings: Settings, path: str) -> list[str]:
    problems = gitops.protected_violations(settings, [path])
    parts = _components(path)
    links = {tuple(_components(link)) for link in _links(settings)}
    protect = settings.protect()
    for protected in _protected_set(settings):
        # a directory that contains a protected path would hand that path to the node (".github", ".config"); not
        # when the protected path's file name is protected at any depth (`CODEOWNERS`): staging refuses that file in
        # every directory, so "docs" hands nothing over by containing docs/CODEOWNERS
        if len(protected) > 1 and gitops.is_protected(protected[-1], protect):
            continue
        if tuple(protected) not in links and len(parts) < len(protected) and protected[:len(parts)] == parts:
            problems.append(f"{path}: covers protected path {'/'.join(protected)}")
            break
    folded = path.casefold()
    for link in _links(settings):
        link_folded = link.casefold()
        if folded == link_folded or folded.startswith(link_folded + "/") or link_folded.startswith(folded + "/"):
            problems.append(f"{path}: equal to, under or covering the linked runtime input {link}")
    return problems


def _protected_set(settings: Settings) -> list[list[str]]:
    literal_protect = [entry for entry in settings.protect() if not is_glob(entry)]
    items = [".git", *shell_policy.PROTECTED_WRITE, *shell_policy.CREDENTIAL_STORES, *_links(settings),
             *literal_protect]
    return [_components(item) for item in items if _components(item)]


def _secret_probes(settings: Settings) -> tuple[list[str], list[str]]:
    """(probes, final-component patterns of wildcard protect entries), casefolded."""
    wildcard = [entry.strip("/").split("/")[-1].casefold() for entry in settings.protect() if is_glob(entry)]
    probes = [name.casefold() for name in shell_policy.SECRET_NAMES if not is_glob(name)]
    probes += [name.casefold() for name in FIXED_SECRET_PROBES]
    probes += [pattern.replace("*", "x").replace("?", "x") for pattern in wildcard]
    return list(dict.fromkeys(probes)), wildcard


def _glob_errors(settings: Settings, entry: str) -> list[str]:
    parts = _components(entry)
    problems = []
    for part in parts:
        if part != "**" and fnmatch.fnmatchcase(".git", part):
            problems.append(f"{entry}: component {part!r} can match .git")
    for protected in _protected_set(settings):
        if glob_reaches(parts, protected):
            problems.append(f"{entry}: can reach protected path {'/'.join(protected)}")
            break
    probes, wildcard = _secret_probes(settings)
    final = parts[-1]
    if any(fnmatch.fnmatchcase(probe, final) for probe in probes):
        problems.append(f"{entry}: its file name pattern can match secret-shaped names")
    elif any(fnmatch.fnmatchcase(probe, pattern) and fnmatch.fnmatchcase(probe, final)
             for pattern in wildcard for probe in probes):
        problems.append(f"{entry}: its file name pattern overlaps a protected pattern")
    return problems


def _prefix_symlink_errors(root: Path, entry: str, parts: list[str]) -> list[str]:
    """Fail closed: a glob may not pass through a symlink.

    Each directory level in front of the last component is expanded (literal levels as they are, glob
    levels with ``root.glob``) and any match that is a symlink, a dangling one included, rejects the
    entry: what ``elin[k]/x.py`` or ``ci/w*/x.yml`` reach through the link is not what its text says.
    """
    for depth in range(1, len(parts)):
        prefix = "/".join(parts[:depth])
        if is_glob(prefix):
            try:
                matches = list(islice(root.glob(prefix), MAX_GLOB_MATCHES + 1))
            except (ValueError, NotImplementedError, OSError) as exc:
                return [f"{entry}: invalid glob ({exc})"]
            if len(matches) > MAX_GLOB_MATCHES:
                return [f"{entry}: prefix {prefix!r} matches more than {MAX_GLOB_MATCHES} paths"]
        else:
            matches = [root / prefix]
        for match in matches:
            if match.is_symlink():
                return [f"{entry}: glob passes through the symlink {match.relative_to(root).as_posix()}"]
    return []


def check_write_entry(settings: Settings, entry: Any) -> tuple[str | None, list[str]]:
    """Validate one ``write_set`` entry; returns (normalised entry, problems)."""
    normalized, error = _normalize(entry)
    if error or normalized is None:
        return None, [f"{entry!r}: {error}"]
    root = settings.root
    if root is None:
        return None, [f"{normalized}: not inside a git repository"]
    parts = normalized.split("/")
    problem = _symlink_error(root, parts)
    if problem:
        return normalized, [problem]
    if not is_glob(normalized):
        problems = _literal_errors(settings, normalized) + _resolved_errors(settings, root, normalized)
        return normalized, problems
    problems = _glob_errors(settings, normalized) or _prefix_symlink_errors(root, normalized, parts)
    if problems:
        return normalized, problems
    try:
        matches = list(islice(root.glob(normalized), MAX_GLOB_MATCHES + 1))
    except (ValueError, NotImplementedError, OSError) as exc:
        return normalized, [f"{normalized}: invalid glob ({exc})"]
    if len(matches) > MAX_GLOB_MATCHES:
        return normalized, [f"{normalized}: matches more than {MAX_GLOB_MATCHES} paths"]
    for match in matches:
        relative = match.relative_to(root).as_posix()
        problem = _symlink_error(root, relative.split("/"))
        if problem:
            problems.append(problem)
        problems += _literal_errors(settings, relative) + _resolved_errors(settings, root, relative)
    return normalized, list(dict.fromkeys(problems))


def _resolved_errors(settings: Settings, root: Path, relative: str) -> list[str]:
    """A symlink inside the repository must not lead to a protected path either."""
    try:
        target = (root / relative).resolve().relative_to(root.resolve()).as_posix()
    except (OSError, RuntimeError, ValueError):
        return []
    if target in (".", relative):
        return []
    return [f"{relative} (via {target}): {problem}" for problem in _literal_errors(settings, target)]


# --- the graph ----------------------------------------------------------------------

@dataclass
class ValidatedGraph:
    graph: dict[str, Any]
    nodes: list[dict[str, Any]]
    dep_edges: list[tuple[str, str]]       # (dependency, dependent)
    overlap_edges: list[tuple[str, str]]   # (earlier, later) in the topological order
    order: list[str]
    graph_hash: str
    limits: dict[str, Any] = field(default_factory=dict)


def _topological(ids: list[str], edges: list[tuple[str, str]]) -> list[str] | None:
    """Kahn with ties broken by declaration index; ``None`` when there is a cycle."""
    index = {node_id: position for position, node_id in enumerate(ids)}
    pending = {node_id: 0 for node_id in ids}
    following: dict[str, list[str]] = {node_id: [] for node_id in ids}
    for src, dst in set(edges):
        pending[dst] += 1
        following[src].append(dst)
    heap = [(index[node_id], node_id) for node_id, count in pending.items() if count == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _, node_id = heapq.heappop(heap)
        order.append(node_id)
        for follower in following[node_id]:
            pending[follower] -= 1
            if pending[follower] == 0:
                heapq.heappush(heap, (index[follower], follower))
    return order if len(order) == len(ids) else None


def overlap_edges(nodes: list[dict[str, Any]], dep_edges: list[tuple[str, str]], order: list[str]
                  ) -> list[tuple[str, str]]:
    """Serialise code nodes whose write sets overlap, from the earlier to the later in ``order``.

    ``order`` is one topological order of the dependency edges, so the added edges cannot form a cycle.
    """
    deps: dict[str, set[str]] = {node["id"]: set() for node in nodes}
    for src, dst in dep_edges:
        deps[dst].add(src)
    ancestors: dict[str, set[str]] = {}

    def closure(node_id: str) -> set[str]:
        if node_id not in ancestors:
            found: set[str] = set()
            for dep in deps[node_id]:
                found |= {dep} | closure(dep)
            ancestors[node_id] = found
        return ancestors[node_id]

    by_id = {node["id"]: node for node in nodes}
    coders = [node_id for node_id in order if by_id[node_id]["kind"] == "code"]
    edges = []
    for position, first in enumerate(coders):
        for second in coders[position + 1:]:
            if first in closure(second) or second in closure(first):
                continue
            if any(entries_overlap(a, b) for a in by_id[first]["params"]["write_set"]
                   for b in by_id[second]["params"]["write_set"]):
                edges.append((first, second))
    return edges


def graph_hash(graph: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of the normalised graph (derived overlap edges are not part of it)."""
    return hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# The first one that ``[models] allowed`` permits is the default.
DEFAULT_ALLOWED_ROLES = {"code": ["executor", "coder"], "read": ["scout", "researcher"],
                         "synthesize": ["researcher", "scout"]}


def allowed_roles(settings: Settings, kind: str) -> list[str]:
    """Roles a node of ``kind`` may use: ``[supervisor] allowed_roles.<kind>`` (user layer), else the default.

    A graph picks the role, so it must not pick a role the user never meant for code nodes (a reviewer or
    planner role has a different sandbox). Fallback hops of an allowed role are not listed: each hop is
    checked against ``[models] allowed`` by ``run_role``. Note that Claude-engine roles are not given
    ``add_dirs``, so ``write_git=False`` relies on their permission mode there.
    """
    configured = settings.section("supervisor").get("allowed_roles")
    if configured is None:
        table = DEFAULT_ALLOWED_ROLES
    elif isinstance(configured, dict):
        table = {**DEFAULT_ALLOWED_ROLES, **configured}
    else:
        table = {}  # not a table: nothing is allowed
    entry = table.get(kind) or []
    return [str(role) for role in entry] if isinstance(entry, list) else []


def _model(settings: Settings, role: str) -> Any:
    with contextlib.suppress(ConfigError):
        return settings.role(role).get("model")
    return None


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise GraphError(f"duplicate JSON key {key!r}: a parser would silently keep only one of them")
        found[key] = value
    return found


def parse_graph(text: str) -> Any:
    """``json.loads`` for a graph file; a duplicate key (``task`` twice, say) is an error, never last-one-wins."""
    try:
        return json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise GraphError(f"not valid JSON: {exc}") from exc


def validate_graph(graph: Any, settings: Settings) -> ValidatedGraph:
    if not isinstance(graph, dict):
        raise GraphError("graph must be a JSON object")
    graph = json.loads(json.dumps(graph))
    for key in STRIPPED:
        graph.pop(key, None)
    for node in graph.get("nodes") if isinstance(graph.get("nodes"), list) else []:
        if isinstance(node, dict):
            for key in STRIPPED:
                node.pop(key, None)
    schema = json.loads(GRAPH_SCHEMA.read_text(encoding="utf-8"))
    _check_schema(schema)
    try:
        _validate(graph, schema, "graph")
    except ValueError as exc:
        raise GraphError(str(exc)) from exc

    limit = budget.limits(settings)
    errors: list[str] = []
    allowed = settings.section("models").get("allowed")
    if not allowed:
        errors.append("[models] allowed is empty: configure the model allowlist in the user config")
    raw_nodes = graph["nodes"]
    if not raw_nodes:
        errors.append("graph has no nodes")
    if len(raw_nodes) > limit["max_subtasks"]:
        errors.append(f"{len(raw_nodes)} nodes exceed max_subtasks {limit['max_subtasks']}")

    ids = [node["id"] for node in raw_nodes]
    for node_id in ids:
        if not ID_PATTERN.match(node_id):
            errors.append(f"node id {node_id!r} does not match {ID_PATTERN.pattern}")
    for node_id in sorted({node_id for node_id in ids if ids.count(node_id) > 1}):
        errors.append(f"duplicate node id {node_id!r}")

    nodes: list[dict[str, Any]] = []
    dep_edges: list[tuple[str, str]] = []
    for raw in raw_nodes:
        node_id = raw["id"]
        deps = list(dict.fromkeys(raw.get("deps") or []))
        for dep in deps:
            if dep == node_id:
                errors.append(f"{node_id}: depends on itself")
            elif dep not in ids:
                errors.append(f"{node_id}: unknown dependency {dep!r}")
            else:
                dep_edges.append((dep, node_id))
        backend_name = raw.get("backend") or DEFAULT_BACKEND[raw["kind"]]
        permitted = allowed_roles(settings, raw["kind"])
        role = raw.get("role") or next((each for each in permitted if _model(settings, each) in (allowed or [])),
                                       permitted[0] if permitted else "")
        for unused in ("inputs", "verify"):  # S1a does not read them; they are validated when a slice uses them
            if raw.get(unused):
                errors.append(f"{node_id}: {unused} is not supported yet: leave it empty")
        if role not in permitted:
            errors.append(f"{node_id}: role {role!r} is not allowed for kind {raw['kind']!r} "
                          f"([supervisor] allowed_roles; allowed: {', '.join(permitted) or 'none'})")
        params = raw.get("params") or {}
        write_set: list[str] = []
        try:
            backend = get_backend(backend_name)
        except GraphError as exc:
            errors.append(f"{node_id}: {exc}")
        else:
            if raw["kind"] not in backend.kinds:
                errors.append(f"{node_id}: backend {backend_name!r} does not accept kind {raw['kind']!r}")
            try:
                _check_schema(backend.params_schema)
                _validate(params, backend.params_schema, f"{node_id}.params")
            except ValueError as exc:
                errors.append(str(exc))
            else:
                entries = params.get("write_set") or []
                if raw["kind"] == "synthesize" and not deps:
                    errors.append(f"{node_id}: synthesize needs the reports of the nodes in deps")
                if not entries and backend.commits:
                    errors.append(f"{node_id}: write_set must not be empty")
                for entry in entries:
                    normalized, problems = check_write_entry(settings, entry)
                    errors += [f"{node_id}: write_set {problem}" for problem in problems]
                    if normalized is not None and not problems and normalized not in write_set:
                        write_set.append(normalized)
        try:
            model = settings.role(role).get("model")
        except ConfigError as exc:
            errors.append(f"{node_id}: {exc}")
        else:
            if allowed and model not in allowed:
                errors.append(f"{node_id}: role {role!r} uses model {model!r}, outside [models] allowed")
        nodes.append({
            "id": node_id, "kind": raw["kind"], "backend": backend_name, "role": role, "task": raw["task"],
            "done_when": raw.get("done_when", ""), "deps": deps, "inputs": list(raw.get("inputs") or []),
            "params": {"write_set": write_set} if "write_set" in params else {},
            "verify": list(raw.get("verify") or []), "size": raw.get("size", "m"),
        })

    shared: list[str] = []
    for entry in graph.get("shared_files") or []:
        normalized, problems = check_write_entry(settings, entry)
        errors += [f"shared_files {problem}" for problem in problems]
        if normalized is not None and not problems:
            shared.append(normalized)

    structural = len(set(ids)) != len(ids) or any("unknown dependency" in error for error in errors)
    order = None if structural else _topological(ids, dep_edges)
    if order is None:
        if not structural:
            errors.append("dependency cycle")
        raise GraphError(errors)
    by_id = {node["id"]: node for node in nodes}
    depth: dict[str, int] = {}
    for node_id in order:
        depth[node_id] = 1 + max((depth[dep] for dep in by_id[node_id]["deps"] if dep in depth), default=0)
    if max(depth.values(), default=0) > limit["max_depth"]:
        errors.append(f"dependency depth {max(depth.values())} exceeds max_depth {limit['max_depth']}")
    for node_id in ids:
        fanout = sum(1 for src, _dst in set(dep_edges) if src == node_id)
        if fanout > limit["max_fanout"]:
            errors.append(f"{node_id}: {fanout} dependents exceed max_fanout {limit['max_fanout']}")
    if errors:
        raise GraphError(errors)

    extra = overlap_edges(nodes, dep_edges, order)
    if _topological(ids, dep_edges + extra) is None:  # cannot happen: ``order`` is topological
        raise GraphError("overlap edges create a cycle")
    normalised = {
        "goal_summary": graph["goal_summary"], "contract": graph.get("contract", ""),
        "acceptance": list(graph.get("acceptance") or []), "shared_files": shared, "nodes": nodes,
    }
    return ValidatedGraph(graph=normalised, nodes=nodes, dep_edges=sorted(set(dep_edges)), overlap_edges=extra,
                          order=order, graph_hash=graph_hash(normalised), limits=limit)

