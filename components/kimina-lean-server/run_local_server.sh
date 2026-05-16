#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export LEAN_SERVER_PROJECT_DIR="${LEAN_SERVER_PROJECT_DIR:-$PWD/mathlib4}"
export LEAN_SERVER_REPL_PATH="${LEAN_SERVER_REPL_PATH:-$PWD/repl/.lake/build/bin/repl}"
export LEAN_SERVER_PORT="${LEAN_SERVER_PORT:-8000}"
export LEAN_SERVER_MAX_REPLS="${LEAN_SERVER_MAX_REPLS:-1}"

if [ ! -d "$LEAN_SERVER_PROJECT_DIR" ]; then
  echo "Missing LEAN_SERVER_PROJECT_DIR=$LEAN_SERVER_PROJECT_DIR"
  echo "Run 'bash setup.sh' first, or set LEAN_SERVER_PROJECT_DIR to an existing Lean project."
  exit 1
fi

if [ ! -x "$LEAN_SERVER_REPL_PATH" ]; then
  echo "Missing executable LEAN_SERVER_REPL_PATH=$LEAN_SERVER_REPL_PATH"
  echo "Run 'bash setup.sh' first, or set LEAN_SERVER_REPL_PATH to an existing repl binary."
  exit 1
fi

echo "Starting Kimina Lean Server for OProver"
echo "  LEAN_SERVER_PROJECT_DIR=$LEAN_SERVER_PROJECT_DIR"
echo "  LEAN_SERVER_REPL_PATH=$LEAN_SERVER_REPL_PATH"
echo "  LEAN_SERVER_PORT=$LEAN_SERVER_PORT"
echo "  LEAN_SERVER_MAX_REPLS=$LEAN_SERVER_MAX_REPLS"

if command -v uv >/dev/null 2>&1; then
  exec uv run python -m server
fi

exec python -m server
