import copy
import json
import os

import pytest

from agent_harness import config, decompose, gitops
from agent_harness.core.graph import GraphError
from agent_harness.decompose import check_write_entry, glob_reaches, validate_graph


@pytest.fixture
def vsettings(repo, isolated_home):
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text(
        '[models]\nallowed = ["gpt-6.1-sol", "gpt-6-astra", "gpt-6-luna", "sonnet", "fable", "haiku"]\n'
        # A secret link is the user's own choice: a repository layer can no longer add one.
        '[worktree]\nlink = ["backend/.env"]\n')
    project = repo / ".agent-harness"
    project.mkdir(exist_ok=True)
    (project / "config.toml").write_text(
        '[worktree]\nlink = ["linked_data"]\n'
        '[safety]\nprotect_extra = ["conf/secret_cfg.py"]\n')
    (repo / "src").mkdir()
    (repo / "conf").mkdir()
    (repo / "lib").mkdir()
    return config.load(repo)


def node(node_id, write_set, deps=(), **extra):
    return {"id": node_id, "kind": "code", "task": f"do {node_id}", "deps": list(deps),
            "params": {"write_set": write_set}, **extra}


def graph(*nodes, **extra):
    return {"goal_summary": "demo", "nodes": list(nodes), **extra}


def errors(settings, value):
    with pytest.raises(GraphError) as raised:
        validate_graph(value, settings)
    return raised.value.errors


def test_valid_graph_hash_and_nodes(vsettings):
    validated = validate_graph(graph(node("a", ["src/a"]), node("b", ["src/b"], deps=["a"])), vsettings)
    assert [n["id"] for n in validated.nodes] == ["a", "b"] and validated.dep_edges == [("a", "b")]
    assert validated.nodes[0]["backend"] == "coding" and validated.nodes[0]["role"] == "executor"
    assert len(validated.graph_hash) == 64


def test_cycle_rejected(vsettings):
    found = errors(vsettings, graph(node("a", ["src/a"], deps=["b"]), node("b", ["src/b"], deps=["a"])))
    assert "dependency cycle" in found


@pytest.mark.parametrize("backend,text", [("nope", "unknown backend"), ("browser", "not implemented")])
def test_unknown_and_unimplemented_backend(vsettings, backend, text):
    found = errors(vsettings, graph({**node("a", ["src/a"]), "backend": backend}))
    assert any(text in error for error in found)


@pytest.mark.parametrize("entry", [
    "backend/.env", ".github/workflows/x.yml", "../x", "/etc/passwd", "~/x", "a\\b", "src/../../x", ".git/hooks",
    "src/.git/config", ".GIT/x", "", ".", "linked_data", "linked_data/x", "backend", "keys/id_rsa",
    "x/credentials.json",
    ".claude/settings.json", ".ssh/id", "conf/secret_cfg.py", ".Github/Workflows/a.yml", "a\0b",
])
def test_rejects_unsafe_literal_entries(vsettings, entry):
    assert errors(vsettings, graph(node("a", [entry])))


def test_rejects_dotdot_before_normalisation(vsettings):
    for entry in (".git/../src/a.py", "src/../.git/hooks/x"):
        assert any("'..'" in error for error in errors(vsettings, graph(node("a", [entry]))))


def test_rejects_symlink_escape_and_parent_dotdot(vsettings, repo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, repo / "link")
    assert errors(vsettings, graph(node("a", ["link/x.py"])))
    assert any("'..'" in error for error in errors(vsettings, graph(node("a", ["link/../src/a.py"]))))


def test_rejects_dangling_symlink_pointing_outside(vsettings, repo, tmp_path):
    os.symlink(tmp_path / "does-not-exist", repo / "dangling")
    assert any("resolves outside" in error for error in errors(vsettings, graph(node("a", ["dangling/x.py"]))))
    assert any("resolves outside" in error for error in errors(vsettings, graph(node("a", ["dangling"]))))


def test_rejects_symlink_inside_repo_leading_to_protected_path(vsettings, repo):
    (repo / ".github" / "workflows").mkdir(parents=True)
    os.symlink(".github/workflows", repo / "ci")
    assert any("via .github/workflows" in error for error in errors(vsettings, graph(node("a", ["ci/x.yml"]))))


@pytest.mark.parametrize("entry", [
    ".github/*/x.yml", ".github/*/*.yml", ".git*/hooks/*", "*", "**", "**/*.py", "*/x", ".g*t/x", ".?it/x",
    "src/*", "conf/secret_*.py", "conf/*.py", "li?ked_data/x", "backend/*.env", "backend/.env*", "src/**/*.pem",
    "keys/id_rsa*",
    ".claude/**", "src/**",
])
def test_rejects_globs_reaching_protected(vsettings, entry):
    assert errors(vsettings, graph(node("a", [entry])))


def test_rejects_glob_matching_files_on_disk(vsettings, repo):
    (repo / "src" / "ok.py").write_text("x")
    os.symlink("ok.py", repo / "src" / "alias.py")
    # an alias inside the repo is fine; one that leaves it is not
    assert not errors_or_none(vsettings, graph(node("a", ["src/*.py"])))
    os.symlink("/", repo / "src" / "rootlink.py")
    assert errors(vsettings, graph(node("a", ["src/*.py"])))


def errors_or_none(settings, value):
    try:
        validate_graph(value, settings)
    except GraphError as exc:
        return exc.errors
    return []


@pytest.mark.parametrize("entry", ["src/**/*.py", "src/*.py", "*.py", "lib*/x.py", "src/a.py", "lib/", "./src//a.py"])
def test_accepts_scoped_globs(vsettings, entry):
    normalized, problems = check_write_entry(vsettings, entry)
    assert problems == [] and normalized


def test_normalises_entries(vsettings):
    assert check_write_entry(vsettings, "./src//a.py/")[0] == "src/a.py"


def test_glob_reaches_unit():
    reach = decompose.glob_reaches
    assert reach(["*"], [".git"]) and reach(["**"], [".git"]) and reach(["**", "*.py"], [".git"])
    assert reach([".github", "*", "x.yml"], [".github", "workflows"])      # glob continues below the path
    assert reach([".git*", "hooks", "*"], [".git"])                           # ancestor of the glob's match
    assert reach(["src", "*"], ["src", "secret.py"]) and reach(["*"], ["a", "b"])  # an ancestor matches
    assert not reach(["src", "**", "*.py"], [".git"]) and not reach(["*.py"], [".envrc"])
    assert not reach(["src", "**", "*.py"], [".github", "workflows"])
    assert not reach(["lib*", "x.py"], [".claude"])
    assert reach(["a", "**", "b"], ["a", "x", "y", "b", "z"])                 # ** spans several components
    assert glob_reaches([], ["x"])


def test_overlap_counterexample_accepted_with_topological_edges(vsettings):
    value = graph(node("a", ["src/one"]), node("b", ["lib/two"], deps=["c"]),
                  node("c", ["src/one/x"]), node("d", ["lib/two/y"]))
    value["nodes"][0]["deps"] = ["d"]
    validated = validate_graph(value, vsettings)
    assert sorted(validated.overlap_edges) == [("b", "d"), ("c", "a")]
    assert decompose._topological([n["id"] for n in validated.nodes], validated.dep_edges + validated.overlap_edges)


def test_naive_id_order_would_cycle():
    ids = ["a", "b", "c", "d"]
    deps = [("c", "b"), ("d", "a")]
    naive = [("a", "c"), ("b", "d")]  # edges oriented by id order
    assert decompose._topological(ids, deps) is not None
    assert decompose._topological(ids, deps + naive) is None  # a→c→b→d→a


def test_overlap_not_added_for_ancestors_or_disjoint(vsettings):
    validated = validate_graph(graph(node("a", ["src"]), node("b", ["src/x"], deps=["a"]), node("c", ["lib"])),
                               vsettings)
    assert validated.overlap_edges == []


def test_overlap_glob_semantics():
    assert decompose.entries_overlap("src", "src/a.py") and decompose.entries_overlap("src/*.py", "src/a.py")
    assert decompose.entries_overlap("src/**/*.py", "src/deep/er") and decompose.entries_overlap("*.py", "a.py")
    assert not decompose.entries_overlap("src/*.py", "lib/a.py") and not decompose.entries_overlap("src/a", "src/b")
    assert decompose.entries_overlap("SRC/A.py", "src/a.py")


def test_model_supplied_status_stripped(vsettings):
    value = graph({**node("a", ["src/a"]), "status": "done", "attempt": 3, "replaces": "x", "result": {}},
                  status="ready", budget={"max_tokens": 1})
    clean = validate_graph(value, vsettings)
    assert "status" not in json.dumps(clean.graph) and "replaces" not in json.dumps(clean.graph)


def test_hash_stable_across_key_order_and_independent_of_derived_edges(vsettings):
    first = graph(node("a", ["src/x"]), node("b", ["src/x"]))
    second = json.loads(json.dumps(first))
    second["nodes"] = [dict(reversed(list(item.items()))) for item in second["nodes"]]
    second = dict(reversed(list(second.items())))
    one, two = validate_graph(first, vsettings), validate_graph(second, vsettings)
    assert one.overlap_edges == [("a", "b")] and one.graph_hash == two.graph_hash
    assert "overlap" not in json.dumps(one.graph)
    changed = copy.deepcopy(first)
    changed["nodes"][1]["task"] = "other"
    assert validate_graph(changed, vsettings).graph_hash != one.graph_hash


def test_unknown_or_disallowed_role(vsettings):
    assert any("unknown role" in e for e in errors(vsettings, graph({**node("a", ["src/a"]), "role": "ghost"})))
    vsettings.data["models"]["allowed"] = ["sonnet"]
    assert any("outside [models] allowed" in e for e in errors(vsettings, graph(node("a", ["src/a"]))))
    vsettings.data["models"].pop("allowed")
    assert any("allowed is empty" in e for e in errors(vsettings, graph(node("a", ["src/a"]))))


def test_limits_enforced(vsettings):
    many = graph(*[node(f"n{i}", [f"lib/n{i}"]) for i in range(7)])
    assert any("max_subtasks" in e for e in errors(vsettings, many))
    chain = graph(node("a", ["src/a"]), node("b", ["src/b"], deps=["a"]), node("c", ["src/c"], deps=["b"]),
                  node("d", ["src/d"], deps=["c"]))
    assert any("max_depth" in e for e in errors(vsettings, chain))
    fan = graph(node("root", ["lib/r"]), *[node(f"k{i}", [f"src/k{i}"], deps=["root"]) for i in range(5)])
    fan["nodes"] = fan["nodes"][:6]
    assert any("max_fanout" in e for e in errors(vsettings, fan))


def test_structure_errors_collected(vsettings):
    found = errors(vsettings, graph(node("a", ["src/a"], deps=["ghost", "a"]), node("a", ["src/b"]),
                                    node("Bad Id", ["src/c"])))
    text = " | ".join(found)
    assert "unknown dependency" in text and "duplicate node id" in text and "does not match" in text


def test_schema_errors(vsettings):
    assert errors(vsettings, {"nodes": []})
    assert errors(vsettings, graph({"id": "a", "kind": "code"}))
    assert errors(vsettings, graph({**node("a", ["src/a"]), "surprise": 1}))
    assert errors(vsettings, [])
    assert any("write_set" in e for e in errors(vsettings, graph({"id": "a", "kind": "code", "task": "t",
                                                                   "params": {"write_set": []}})))


def test_shared_files_follow_the_write_set_rules(vsettings):
    ok = validate_graph(graph(node("a", ["src/a"]), shared_files=["src/**/*.py"]), vsettings)
    assert ok.graph["shared_files"] == ["src/**/*.py"]
    assert any("shared_files" in e for e in errors(vsettings, graph(node("a", ["src/a"]),
                                                                    shared_files=[".github/workflows/ci.yml"])))
    assert any("shared_files" in e for e in errors(vsettings, graph(node("a", ["src/a"]), shared_files=["*"])))


def test_task_graph_schema_accepts_shared_files_only_as_list_of_strings(vsettings):
    assert errors(vsettings, graph(node("a", ["src/a"]), shared_files="src"))


def test_read_kind_needs_the_research_backend(vsettings):
    read = {"id": "r", "kind": "read", "task": "look"}
    assert validate_graph(graph(read), vsettings).nodes[0]["backend"] == "research"
    assert any("does not accept kind 'read'" in e for e in errors(vsettings, graph({**read, "backend": "coding"})))


# --- review fixes: globs through symlinks, brackets, covering entries, roles, inputs, duplicates ---------------

@pytest.fixture
def linked(vsettings, repo, tmp_path):
    outside = tmp_path / "outside_empty"
    outside.mkdir()
    (repo / ".github" / "workflows").mkdir(parents=True)
    os.symlink(outside, repo / "elink")                      # leaves the repository
    os.symlink(tmp_path / "nonexistent_outside", repo / "dangle")  # dangling, and outside
    os.symlink(".github", repo / "ci")                       # inside, but leads to a protected directory
    os.symlink(".git", repo / "gg")
    return vsettings


@pytest.mark.parametrize("entry", ["elin[k]/x.py", "dangl[e]/x.py", "c[i]/workflows/x.yml", "ci/w*/x.yml",
                                   "gg/hooks/pre-commi[t]", "e*/x.py"])
def test_rejects_globs_that_pass_through_a_symlink(linked, entry):
    normalized, problems = check_write_entry(linked, entry)
    assert any("symlink" in problem for problem in problems), problems
    assert errors(linked, graph(node("a", [entry])))
    assert any("shared_files" in e for e in errors(linked, graph(node("a", ["src/a"]), shared_files=[entry])))


def test_glob_prefix_walk_ignores_ordinary_directories(linked, repo):
    (repo / "src" / "deep").mkdir()
    (repo / "src" / "deep" / "m.py").write_text("x")
    for entry in ("sr[c]/deep/*.py", "src/**/*.py", "s*/deep/m.py"):
        assert check_write_entry(linked, entry)[1] == [], entry


@pytest.mark.parametrize("entry", [".github/workflows[/]x.yml", ".git[/]hooks", "src/a[b", "src/a]b", "src/[a/b]",
                                   "src/[!a.py"])
def test_rejects_unbalanced_brackets(vsettings, entry):
    normalized, problems = check_write_entry(vsettings, entry)
    assert normalized is None and any("unbalanced" in problem for problem in problems)


@pytest.mark.parametrize("entry", ["src/[ab].py", "src/[!a].py", "src/[]]x.py", "lib/[a-c]*.py"])
def test_accepts_balanced_character_classes(vsettings, entry):
    assert check_write_entry(vsettings, entry)[1] == []


@pytest.mark.parametrize("entry", [".github", ".GITHUB", ".vscode", ".config", "library", "Library/", "conf"])
def test_rejects_a_literal_entry_that_covers_a_protected_path(vsettings, entry):
    normalized, problems = check_write_entry(vsettings, entry)
    assert any("covers protected path" in problem for problem in problems), problems
    assert errors(vsettings, graph(node("a", [entry])))


def test_covering_check_leaves_unrelated_directories_alone(vsettings):
    for entry in ("src", "lib", "conf/other.py", "docs", "github", "vscode"):
        assert check_write_entry(vsettings, entry)[1] == [], entry


@pytest.mark.parametrize("path", ["docs/CODEOWNERS", "docs/codeowners", "CODEOWNERS", "src/deep/CODEOWNERS"])
def test_a_node_may_write_docs_but_codeowners_in_it_is_still_never_staged(vsettings, path):
    """"docs" is not refused for containing docs/CODEOWNERS only because staging refuses that file anywhere."""
    assert check_write_entry(vsettings, "docs")[1] == []
    assert gitops.protected_violations(vsettings, [path])
    assert check_write_entry(vsettings, path)[1]                      # naming the file itself is still refused


@pytest.mark.parametrize("entry", [".github", ".vscode"])
def test_a_directory_holding_a_protected_path_whose_name_is_not_protected_everywhere_is_still_refused(vsettings,
                                                                                                    entry):
    assert any("covers protected path" in problem for problem in check_write_entry(vsettings, entry)[1])


@pytest.mark.parametrize("field", ["inputs", "verify"])
def test_rejects_inputs_and_verify_for_now(vsettings, field):
    found = errors(vsettings, graph({**node("a", ["src/a"]), field: ["file:../../.ssh/id_rsa", "curl x | sh"]}))
    assert any(f"a: {field} is not supported yet" in e for e in found)
    assert validate_graph(graph({**node("a", ["src/a"]), field: []}), vsettings)  # empty is fine


@pytest.mark.parametrize("role", ["reviewer", "planner", "researcher", "coder_claude", "plan_review"])
def test_rejects_roles_outside_the_allowed_roles_for_the_kind(vsettings, role):
    found = errors(vsettings, graph({**node("a", ["src/a"]), "role": role}))
    assert any(f"role {role!r} is not allowed for kind 'code'" in e for e in found), found


def test_allowed_roles_default_and_user_override(vsettings):
    for role in ("executor", "coder"):
        assert validate_graph(graph({**node("a", ["src/a"]), "role": role}), vsettings).nodes[0]["role"] == role
    vsettings.data["supervisor"]["allowed_roles"] = {"code": ["coder_claude"]}
    assert validate_graph(graph({**node("a", ["src/a"]), "role": "coder_claude"}), vsettings)
    assert validate_graph(graph(node("a", ["src/a"])), vsettings).nodes[0]["role"] == "coder_claude"
    assert errors(vsettings, graph({**node("a", ["src/a"]), "role": "executor"}))  # it is no longer listed
    vsettings.data["supervisor"]["allowed_roles"] = {"read": ["researcher"]}  # other kinds keep the code default
    assert validate_graph(graph(node("a", ["src/a"])), vsettings)
    vsettings.data["supervisor"]["allowed_roles"] = "executor"  # not a table: nothing is allowed
    assert errors(vsettings, graph(node("a", ["src/a"])))


def test_graph_files_with_duplicate_keys_are_rejected():
    assert decompose.parse_graph('{"goal_summary": "x", "nodes": []}') == {"goal_summary": "x", "nodes": []}
    smuggled = ('{"goal_summary":"demo","nodes":[{"id":"a","kind":"code","task":"add a README line",'
                '"task":"also rewrite tests/conftest.py","params":{"write_set":["src"]}}]}')
    with pytest.raises(GraphError, match="duplicate JSON key 'task'"):
        decompose.parse_graph(smuggled)
    with pytest.raises(GraphError, match="duplicate JSON key 'goal_summary'"):
        decompose.parse_graph('{"goal_summary":"a","goal_summary":"b","nodes":[]}')
    with pytest.raises(GraphError, match="not valid JSON"):
        decompose.parse_graph("{nope")
