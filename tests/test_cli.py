import json

import pytest

from agent_harness import cli, config


def test_doctor_warns_about_ignored_governance(repo, monkeypatch, capsys):
    import shutil
    from pathlib import Path

    (repo / "AGENTS.md").write_text("rules")
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness/config.toml").write_text(
        '[tests]\ncommand = "true"\n[models]\nallowed = ["m"]\n[supervisor]\napprove_plan = "risk_based"\n'
        '[projects.example.tests]\nunsandboxed = true\nnetwork = true\n')
    monkeypatch.setattr(cli, "_used_providers", lambda settings: set())
    monkeypatch.setattr(cli, "binary", lambda *args: "/bin/tool")
    monkeypatch.setattr(cli, "_version", lambda path: "1.0")
    monkeypatch.setattr(cli, "accounts", lambda settings: [{"name": "example"}])
    monkeypatch.setattr(cli, "gh_ready", lambda root: (True, "ready"))
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(Path, "home", lambda: repo)
    skill = repo / ".claude/skills/agent-harness/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("installed")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    for key in ("models.allowed", "supervisor", 'projects."example".tests.unsandboxed',
                'projects."example".tests.network'):
        assert f"warning: ignored repository {key}" in out


@pytest.mark.host_gate
def test_doctor_shows_host_test_policy(repo, isolated_home, monkeypatch, capsys):
    import shutil
    from pathlib import Path

    (repo / "AGENTS.md").write_text("rules")
    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness/config.toml").write_text(
        '[tests]\ncommand = "true"\n[permissions]\nbash = "allow"\n[binaries]\ncodex = "/tmp/x"\n'
        '[chat]\ntools = "assistant"\n[roles.executor]\nsandbox = "danger-full-access"\n')
    monkeypatch.setattr(cli, "_used_providers", lambda settings: set())
    monkeypatch.setattr(cli, "binary", lambda *args: "/bin/tool")
    monkeypatch.setattr(cli, "_version", lambda path: "1.0")
    monkeypatch.setattr(cli, "accounts", lambda settings: [{"name": "example"}])
    monkeypatch.setattr(cli, "gh_ready", lambda root: (True, "ready"))
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(Path, "home", lambda: repo)
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert f"host tests [{repo.resolve()}]: blocked by default" in out
    assert "tests and exec use the macOS sandbox by default. bash and host tests run outside it." in out
    for key in ("permissions.bash", "binaries.codex", "chat.tools", "roles.executor.sandbox"):
        assert out.count(f"warning: ignored repository {key};") == 1  # listed once, not per call
    isolated_home.mkdir(parents=True, exist_ok=True)
    (isolated_home / "config.toml").write_text(
        f"[projects.{json.dumps(str(repo.resolve()))}.tests]\nunsandboxed = true\n")
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "user opt-in" in out
    # the opt-in is bound to the command, and doctor says where the first-use record lives (the user config dir)
    assert "bound to the test command" in out and str(isolated_home / "host-tests-optin") in out


def test_init_writes_config_gitignore_agents_and_ci(repo, capsys):
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n")
    assert cli.main(["init", "--ci", "--project"]) == 0
    text = (repo / ".agent-harness" / "config.toml").read_text()
    assert 'command = "python -m pytest -q"' in text and f'name = "{repo.name}"' in text
    assert "/.agent-harness/state/" in (repo / ".gitignore").read_text()
    assert (repo / "AGENTS.md").exists()
    assert "pytest" in (repo / ".github" / "workflows" / "ci.yml").read_text()
    assert config.load(repo).section("tests")["command"] == "python -m pytest -q"


def test_detect_tests(tmp_path):
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "vitest"}}))
    assert cli.detect_tests(tmp_path) == ("npm test --silent", "node")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.detect_tests(empty) == ("", "generic")


def test_skills_install_project(repo):
    assert cli.main(["skills", "install", "--project"]) == 0
    skill = repo / ".claude" / "skills" / "agent-harness" / "SKILL.md"
    assert skill.read_text().startswith("---\nname: agent-harness")


def test_help_lists_commands(capsys):
    try:
        cli.main(["--help"])
    except SystemExit:
        pass
    out = capsys.readouterr().out
    for command in ("init", "doctor", "research", "do", "ship", "review", "merge", "clean"):
        assert command in out


def test_plugin_files_are_valid_and_the_skill_copy_is_current():
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    plugin = json.loads((repo / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((repo / ".claude-plugin" / "marketplace.json").read_text())
    assert market["plugins"][0]["name"] == plugin["name"] and market["plugins"][0]["source"] == "./"
    assert plugin["mcpServers"]["agent-harness"]["args"] == ["${CLAUDE_PLUGIN_ROOT}/scripts/mcp.sh"]
    assert (repo / "scripts" / "mcp.sh").stat().st_mode & 0o111
    template = repo / "src" / "agent_harness" / "templates" / "SKILL.md"
    assert (repo / "skills" / "agent-harness" / "SKILL.md").read_text() == template.read_text()
    for skill in (repo / "skills").glob("*/SKILL.md"):
        assert skill.read_text().startswith("---\n") and "description:" in skill.read_text().split("---")[1]


def test_local_review_rejects_failed_call(settings, monkeypatch):
    from argparse import Namespace

    from agent_harness import engines

    monkeypatch.setattr(cli, "run_role", lambda *a, **k: engines.CallResult(
        False, '{"verdict":"approve","issues":[]}', "reviewer", "f", "t", 0, None))
    assert cli.cmd_review(Namespace(run_id="local-review", pr=None, base="main", post=False), settings) == 1


def test_no_skill_pre_approves_git_or_another_command_that_can_run_code():
    """``git -C . -c alias.x='!sh ...' x`` runs a shell with no prompt if ``Bash(git -C:*)`` is auto-allowed."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    skills = [*(root / "skills").glob("*/SKILL.md"), root / "src" / "agent_harness" / "templates" / "SKILL.md"]
    assert len(skills) >= 6
    interpreters = {"git", "sh", "bash", "zsh", "python", "python3", "node", "env", "xargs", "find", "make", "uv",
                    "npx", "npm", "perl", "ruby"}
    for skill in skills:
        text = skill.read_text(encoding="utf-8")
        for entry in re.findall(r"^allowed-tools:\s*(.*)$", text.split("---")[1], flags=re.M):
            commands = {command.rsplit("/", 1)[-1] for command in re.findall(r"Bash\(([^\s:)]+)", entry)}
            assert not commands & interpreters, (skill, entry)
        for line in text.splitlines():
            if "git -C" in line and "diff" in line:  # a documented diff read must not run repository-named programs
                assert "--no-ext-diff" in line and "--no-textconv" in line, (skill, line)
    assert "git" not in (root / "skills" / "ship" / "SKILL.md").read_text(encoding="utf-8").split("---")[1]


@pytest.mark.parametrize("where", ["config", "flag"])
def test_local_review_refuses_a_base_that_looks_like_an_option(repo, settings, monkeypatch, capsys, where):
    from argparse import Namespace

    from agent_harness import engines

    calls = []
    monkeypatch.setattr(cli, "run_role", lambda *a, **k: calls.append(a) or engines.CallResult(
        True, '{"verdict":"approve","issues":[]}', "reviewer", "f", "t", 0, None))
    if where == "config":
        settings.data["git"]["base"] = "--output=x"
    base = "--output=x" if where == "flag" else None
    assert cli.cmd_review(Namespace(run_id="bad-base", pr=None, base=base, post=False), settings) == 1
    err = capsys.readouterr().err
    assert "ah review" in err and "refusing" in err and "--output=x" in err
    assert calls == [] and not (repo / "x").exists()  # no model call, and git never read it as an option


def test_local_review_survives_a_non_utf8_file(repo, settings, monkeypatch):
    from argparse import Namespace

    from agent_harness import engines

    (repo / "app.py").write_bytes("caf\xe9\n".encode("latin-1"))
    seen = []
    monkeypatch.setattr(cli, "run_role", lambda s, role, text, **k: seen.append(text) or engines.CallResult(
        True, '{"verdict":"approve","issues":[]}', "reviewer", "f", "t", 0, None))
    assert cli.cmd_review(Namespace(run_id="latin1", pr=None, base="main", post=False), settings) == 0
    assert "caf" in seen[0] and "\ufffd" in seen[0]


def test_status_and_runs_show_test_configuration(settings, monkeypatch, capsys):
    from argparse import Namespace

    from agent_harness.pipeline import Run

    monkeypatch.setattr(cli, "accounts", lambda settings: [])
    settings.data["tests"] = {"command": ""}
    cli.cmd_status(Namespace(), settings)
    assert "tests: not configured" in capsys.readouterr().out
    settings.data["tests"]["command"] = "true"
    cli.cmd_status(Namespace(), settings)
    assert "tests: configured (true)" in capsys.readouterr().out
    Run.new(settings, "old").meta(id="old", status="ready")
    Run.new(settings, "new").meta(id="new", status="ready", tests_status="not configured")
    cli.cmd_runs(Namespace(limit=10), settings)
    out = capsys.readouterr().out
    assert "tests: unknown" in out and "tests: not configured" in out


def test_ah_do_toy_smoke(repo, tty, monkeypatch, capsys):
    from agent_harness import engines, pipeline
    from conftest import git

    (repo / ".agent-harness").mkdir()
    (repo / ".agent-harness" / "config.toml").write_text('[tests]\ncommand = "test -f feature.py"\n')
    git(repo, "add", ".agent-harness/config.toml")
    git(repo, "commit", "-q", "-m", "add config")
    main_before = git(repo, "rev-parse", "main")

    def fake_run_role(settings, role, prompt, *, cwd=None, **kwargs):
        if role == "planner":
            text = "# Plan\nCreate feature.py"
        elif role in ("plan_review", "reviewer"):
            text = json.dumps({"verdict": "approve", "issues": []})
        else:
            (cwd / "feature.py").write_text("value = 42\n")
            text = "implemented"
        return engines.CallResult(ok=True, text=text, role=role, model="fake", account="t", seconds=0, log_path=None)

    monkeypatch.setattr(pipeline, "run_role", fake_run_role)
    code = cli.main(["do", "--host-tests", "--run-id", "toy-smoke", "Add feature.py"])
    out = capsys.readouterr().out
    assert code == 0
    assert "run toy-smoke: ready" in out

    settings = config.load(repo)
    run_dir = settings.state_dir / "runs" / "toy-smoke"
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["status"] == "ready"
    assert (run_dir / "report.md").is_file()
    assert git(repo, "rev-parse", "main") == main_before
    assert git(repo, "diff", "--name-only", f"{meta['base']}..{meta['branch']}").split() == ["feature.py"]
