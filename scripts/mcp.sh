#!/bin/sh
# Starts the agent-harness MCP server for the Claude Code plugin.
#
# Which `ah` runs: the uv tool install (~/.local/bin/ah, `uv tool install ...`) first, because it is a fixed place in
# your home directory; then uv's other bin directory; then the first `ah` on PATH (any directory on PATH, including
# one a project's tooling prepended); without any of them, uvx runs the commit named by AH_REF below.
#
# AH_REF pins the uvx fallback to a release tag or a full commit SHA, never to the repository's moving default
# branch (whatever lands there would run on this machine the next time the plugin starts). It is the full commit SHA
# of the v0.4.0 release: a tag can be moved, a commit cannot. Bump it with each release of the plugin, to the
# 40-character commit SHA of the new tag.
#
# TODO(release): v0.4.0 PREDATES the host-execution hotfix (one host-execution policy for every entry point,
# approvals for the repository's test command, isolated Claude workers). Until AH_REF names the first release that
# contains the hotfix, the uvx fallback runs the old, unfixed code. Bump it when that release is tagged; do not
# point it at `main`, `master` or `HEAD` in the meantime (tests/test_mcp.py fails if it is a moving name).
AH_REF="1eee6fdf5ee4aef218fa4a40a93e3ecd1116f94f"

# What this script does to the environment of the process it starts, and nothing more: it unsets every PYTHON*
# variable (modules, a startup script, another home or user base, ...) and sets PYTHONSAFEPATH=1, which keeps the
# current directory off sys.path of the Python that runs `ah` (3.11+). For the uvx fallback it also unsets every UV_*
# variable and passes `--no-config --isolated`, so no uv configuration file or variable chooses the index, the
# Python or the tool environment. It does not constrain what a process running as you can change on disk.
for name in $(env | sed -n 's/^\(PYTHON[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$name"; done
export PYTHONSAFEPATH=1

[ -x "$HOME/.local/bin/ah" ] && exec "$HOME/.local/bin/ah" mcp
[ -n "${XDG_BIN_HOME:-}" ] && [ -x "$XDG_BIN_HOME/ah" ] && exec "$XDG_BIN_HOME/ah" mcp
if command -v ah >/dev/null 2>&1; then exec ah mcp; fi
for name in $(env | sed -n 's/^\(UV_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$name"; done
for uvx in "$(command -v uvx 2>/dev/null)" "$HOME/.local/bin/uvx" /opt/homebrew/bin/uvx /usr/local/bin/uvx; do
  [ -n "$uvx" ] && [ -x "$uvx" ] && exec "$uvx" --no-config --isolated \
    --from "git+https://github.com/vutl/Agent-Harness@$AH_REF" ah mcp
done
echo "agent-harness: 'ah' not found. Install it: uv tool install git+https://github.com/vutl/Agent-Harness" >&2
exit 127
