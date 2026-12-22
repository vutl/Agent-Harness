#!/bin/sh
# Starts the agent-harness MCP server for the Claude Code plugin.
#
# Which `ah` runs: the uv tool install (~/.local/bin/ah, `uv tool install ...`) first, because it is a fixed place in
# your home directory; then uv's other bin directory; then the first `ah` on PATH (any directory on PATH, including
# one a project's tooling prepended); without any of them, uvx runs the release named by AH_REF below.
#
# AH_REF pins the uvx fallback to a release tag or a full commit SHA, never to the repository's moving default
# branch (whatever lands there would run on this machine the next time the plugin starts). Bump it with each release
# of the plugin: a tag such as v0.4.0, or a 40-character commit SHA.
#
# TODO(release): v0.4.0 PREDATES the host-execution hotfix (one host-execution policy for every entry point,
# approvals for the repository's test command, isolated Claude workers). Until AH_REF names the first release that
# contains the hotfix, the uvx fallback runs the old, unfixed code. Bump it when that release is tagged; do not
# point it at `main`, `master` or `HEAD` in the meantime (tests/test_mcp.py fails if it is a moving name).
AH_REF="v0.4.0"

# Python must start with the interpreter's own code only: nothing from the current directory (PYTHONSAFEPATH, 3.11+)
# and nothing a PYTHON* variable of this environment names (modules, a startup script, another home or user base).
# This covers the environment of this process only; a process running as you can still change files you own.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE
export PYTHONSAFEPATH=1

[ -x "$HOME/.local/bin/ah" ] && exec "$HOME/.local/bin/ah" mcp
[ -n "${XDG_BIN_HOME:-}" ] && [ -x "$XDG_BIN_HOME/ah" ] && exec "$XDG_BIN_HOME/ah" mcp
if command -v ah >/dev/null 2>&1; then exec ah mcp; fi
for uvx in "$(command -v uvx 2>/dev/null)" "$HOME/.local/bin/uvx" /opt/homebrew/bin/uvx /usr/local/bin/uvx; do
  [ -n "$uvx" ] && [ -x "$uvx" ] && exec "$uvx" --from "git+https://github.com/vutl/Agent-Harness@$AH_REF" ah mcp
done
echo "agent-harness: 'ah' not found. Install it: uv tool install git+https://github.com/vutl/Agent-Harness" >&2
exit 127
