"""The git settings that make git never look inside a submodule, shared by every program the harness starts git through.

Standard library only and imports nothing of the package, so ``gitops`` (the pipeline's git) and ``core.shell_policy``
/ ``core.tools`` (the chat tool's git) can both use one list.

What these settings are for: when the index or HEAD has a gitlink at ``sub/`` and ``sub/.git`` exists, git starts a
child ``git status`` inside ``sub/`` that follows ``sub/.git`` (a file a worker may have written) and runs the
``filter.*`` of the git directory it points at. They go through ``GIT_CONFIG_COUNT`` / ``GIT_CONFIG_KEY_n`` /
``GIT_CONFIG_VALUE_n``, which beat every config file, so a program that runs git for us (``gh``, a chat session's
shell) gets them too.

They do not beat a ``submodule.<name>.ignore`` in the work tree's ``.gitmodules`` (``ignore = none`` makes
``git status`` and ``git diff`` look inside the submodule whatever ``diff.ignoreSubmodules`` says); only
``--ignore-submodules`` on the command line does. So a worktree with a populated gitlink is never given to such a
program (``gitops.git_environment`` raises).
"""

from __future__ import annotations

# git never looks inside a submodule, no hook or fsmonitor program runs, nothing is pushed or fetched recursively.
GIT_SAFE_CONFIG = (
    ("diff.ignoreSubmodules", "all"), ("submodule.recurse", "false"), ("status.submoduleSummary", "false"),
    ("core.fsmonitor", ""), ("core.hooksPath", "/dev/null"),
    ("push.recurseSubmodules", "no"), ("fetch.recurseSubmodules", "no"),
    # git never discovers a bare repository a worker wrote into a subdirectory (``cd sub && git status``).
    ("safe.bareRepository", "explicit"),
)


def git_config_env(env: dict[str, str]) -> dict[str, str]:
    """``env`` plus ``GIT_CONFIG_COUNT`` / ``GIT_CONFIG_KEY_n`` / ``GIT_CONFIG_VALUE_n`` for ``GIT_SAFE_CONFIG``; any
    ``GIT_CONFIG_COUNT`` / ``GIT_CONFIG_KEY_n`` / ``GIT_CONFIG_VALUE_n`` / ``GIT_CONFIG_PARAMETERS`` already in it is
    replaced."""
    clean = {key: value for key, value in env.items()
             if key not in ("GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS")
             and not key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))}
    clean["GIT_CONFIG_COUNT"] = str(len(GIT_SAFE_CONFIG))
    for index, (key, value) in enumerate(GIT_SAFE_CONFIG):
        clean[f"GIT_CONFIG_KEY_{index}"] = key
        clean[f"GIT_CONFIG_VALUE_{index}"] = value
    return clean
