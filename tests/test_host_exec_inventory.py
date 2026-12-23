"""Structural guard: the harness starts processes in a short, named list of places.

Every place that spawns a process is an entry in the "Host execution entry points" table of docs/DESIGN.md, with
the gate that covers it. A new module that spawns a process (``subprocess.run``/``Popen``/``check_output``...,
``os.system``/``os.exec*``/``os.spawn*``, ``pty``, ``asyncio.create_subprocess_*``, ``webbrowser``) fails this test
until its author adds it to ``ALLOWED`` here and to the table there: a reviewer then has to look at what it runs
and what stops it. The scan is a tripwire for the ordinary spellings, not a proof (``getattr(subprocess, "run")``
or ``importlib`` would get past it).
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "agent_harness"
DESIGN = ROOT / "docs" / "DESIGN.md"

# module (relative to src/agent_harness) -> the entries of the DESIGN.md table that cover its spawn sites
ALLOWED: dict[str, tuple[str, ...]] = {
    "gitops.py": ("H1",),
    "engines.py": ("H2", "H3"),
    "core/tools.py": ("H4",),
    "pipeline.py": ("H5",),
    "serve.py": ("H6", "H10"),
    "ship.py": ("H7",),
    "jobs.py": ("H8",),
    "cli.py": ("H9",),
    "core/seatbelt.py": ("H12",),
}
GATES = ("hostexec", "OS sandbox", "allowlist", "none")  # what the table's "Gate" column starts each entry with

SUBPROCESS_SPAWNERS = {"run", "Popen", "check_output", "check_call", "call", "getoutput", "getstatusoutput"}
OS_SPAWNERS = re.compile(r"^(system|popen|exec\w*|spawn\w*|posix_spawn\w*|fork|forkpty)$")
BROWSER_SPAWNERS = {"open", "open_new", "open_new_tab"}
SPAWNING_MODULES = {"pty", "pexpect", "multiprocessing"}  # importing them at all is a spawn site


def _spawner(module: str, name: str) -> bool:
    return ((module == "subprocess" and name in SUBPROCESS_SPAWNERS)
            or (module == "os" and bool(OS_SPAWNERS.match(name)))
            or (module == "asyncio" and name.startswith("create_subprocess"))
            or (module == "webbrowser" and name in BROWSER_SPAWNERS))


def spawn_sites(source: str) -> set[str]:
    """Every way ``source`` spells a process spawn, as short labels (empty for a module that starts none)."""
    tree = ast.parse(source)
    found: set[str] = set()
    names: dict[str, str] = {}  # local name -> module, so `import subprocess as sp` is seen through
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                names[alias.asname or top] = top
                if top in SPAWNING_MODULES:
                    found.add(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".")[0]
            if top in SPAWNING_MODULES:
                found.add(f"from {node.module} import ...")
            found.update(f"from {top} import {alias.name}" for alias in node.names if _spawner(top, alias.name))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = names.get(node.value.id, node.value.id)
            if _spawner(module, node.attr):
                found.add(f"{module}.{node.attr}")
    return found


def scan() -> dict[str, set[str]]:
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        sites = spawn_sites(path.read_text(encoding="utf-8"))
        if sites:
            found[path.relative_to(PACKAGE).as_posix()] = sites
    return found


def design_rows() -> dict[str, list[str]]:
    """The entry table of docs/DESIGN.md: entry id -> its cells."""
    text = DESIGN.read_text(encoding="utf-8")
    assert "Host execution entry points" in text, "docs/DESIGN.md lost its 'Host execution entry points' section"
    rows = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.lstrip().startswith("|") and re.fullmatch(r"H\d+", cells[0]):
            rows[cells[0]] = cells
    return rows


# --- the scanner itself ----------------------------------------------------------------------------

@pytest.mark.parametrize("source", [
    "import subprocess\nsubprocess.run(['ls'])",
    "import subprocess\nsubprocess.Popen('ls', shell=True)",
    "import subprocess\nsubprocess.check_output(['ls'])",
    "import subprocess as sp\nsp.run(['ls'])",
    "from subprocess import run\nrun(['ls'])",
    "from subprocess import Popen as P",
    "import os\nos.system('ls')",
    "import os\nos.execvp('ls', ['ls'])",
    "import os\nos.spawnl(os.P_WAIT, '/bin/ls', 'ls')",
    "import os as o\no.popen('ls')",
    "import pty",
    "from pty import spawn",
    "import asyncio\nasyncio.create_subprocess_exec('ls')",
    "import webbrowser\nwebbrowser.open('http://x')",
])
def test_scanner_sees_the_ordinary_spellings(source):
    assert spawn_sites(source), source


@pytest.mark.parametrize("source", [
    "import subprocess\nERRORS = (subprocess.CalledProcessError, subprocess.TimeoutExpired)",
    "import os\nos.killpg(1, 9)\nos.environ.get('X')\nos.path.join('a', 'b')",
    "def run(): ...\nrun()",
    "text = 'subprocess.run is only mentioned here'\n# os.system('x')",
])
def test_scanner_ignores_what_starts_nothing(source):
    assert spawn_sites(source) == set()


# --- the allowlist and the table ---------------------------------------------------------------------

def test_only_listed_modules_start_processes():
    found = scan()
    unlisted = {module: sorted(sites) for module, sites in found.items() if module not in ALLOWED}
    assert not unlisted, (f"{sorted(unlisted)} start a process but are not in ALLOWED (and in the 'Host execution "
                          f"entry points' table of docs/DESIGN.md): {unlisted}")
    stale = sorted(module for module in ALLOWED if module not in found)
    assert not stale, f"ALLOWED names modules that no longer start a process: {stale}"
    assert all((PACKAGE / module).is_file() for module in ALLOWED)


def test_every_allowed_module_is_a_row_of_the_design_table():
    rows = design_rows()
    assert rows, "no entry rows (| H1 | ...) in the DESIGN.md table"
    used = {entry for entries in ALLOWED.values() for entry in entries}
    assert used <= set(rows), f"entries missing from docs/DESIGN.md: {sorted(used - set(rows))}"
    for module, entries in ALLOWED.items():
        for entry in entries:
            cells = rows[entry]
            assert f"`{module}`" in cells[1], f"{entry} does not name `{module}`: {cells[1]}"


def test_every_table_row_names_its_gate_and_what_stays_open():
    rows = design_rows()
    for entry, cells in rows.items():
        assert len(cells) >= 5, f"{entry}: expected | id | module | runs | gate | open |, got {cells}"
        _id, _module, runs, gate, still_open = cells[:5]
        assert runs and still_open, f"{entry} must say what it runs and what stays open (write 'nothing known')"
        assert gate.startswith(GATES), f"{entry}: the gate must start with one of {GATES}, got {gate!r}"
