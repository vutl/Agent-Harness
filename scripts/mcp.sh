#!/bin/sh
# Starts the agent-harness MCP server for the Claude Code plugin.
# Uses an installed `ah` (PATH, then uv's tool directory); without one, runs it with uvx from GitHub.
if command -v ah >/dev/null 2>&1; then exec ah mcp; fi
for candidate in "$HOME/.local/bin/ah" "${XDG_BIN_HOME:-}/ah"; do
  [ -x "$candidate" ] && exec "$candidate" mcp
done
for uvx in "$(command -v uvx 2>/dev/null)" "$HOME/.local/bin/uvx" /opt/homebrew/bin/uvx /usr/local/bin/uvx; do
  [ -n "$uvx" ] && [ -x "$uvx" ] && exec "$uvx" --from git+https://github.com/vutl/Agent-Harness ah mcp
done
echo "agent-harness: 'ah' not found. Install it: uv tool install git+https://github.com/vutl/Agent-Harness" >&2
exit 127
