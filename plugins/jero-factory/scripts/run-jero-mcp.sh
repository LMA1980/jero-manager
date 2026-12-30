#!/bin/sh
set -eu

if [ -n "${JERO_MCP_BIN:-}" ] && [ -x "${JERO_MCP_BIN}" ]; then
    exec "${JERO_MCP_BIN}" "$@"
fi
if [ -x "${HOME:-}/.local/bin/jero-mcp" ]; then
    exec "${HOME}/.local/bin/jero-mcp" "$@"
fi
if [ -x "/usr/local/bin/jero-mcp" ]; then
    exec "/usr/local/bin/jero-mcp" "$@"
fi
if command -v jero-mcp >/dev/null 2>&1; then
    exec jero-mcp "$@"
fi

echo "[jero-factory error] jero-mcp binary not found in JERO_MCP_BIN, ~/.local/bin, /usr/local/bin, or PATH" >&2
exit 127
