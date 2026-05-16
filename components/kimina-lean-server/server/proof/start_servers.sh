#!/usr/bin/env bash
set -euo pipefail

# Start a single Lean HTTP server instance. The server runs in the foreground
# so callers can manage the exact PID they started.
inputid=${1:-1}
PORT=${2:-8002}
formatted_id=$(printf "%02d" "${inputid}")

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_KIMINA_LEAN_SERVER_ROOT=${OPROVER_KIMINA_LEAN_SERVER_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_KIMINA_LEAN_SERVER_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"

oprover_activate_conda "${OPROVER_PROOF_CONDA_ENV:-proof}"

export LEAN_SERVER_MAX_REPLS=${LEAN_SERVER_MAX_REPLS:-60}
export LEAN_SERVER_MAX_REPL_MEM=${LEAN_SERVER_MAX_REPL_MEM:-8G}
export LEAN_SERVER_MAX_WAIT=${LEAN_SERVER_MAX_WAIT:-600}
export LEAN_SERVER_PORT=${PORT}
export LEAN_SERVER_PROJECT_DIR="${LEAN_SERVER_PROJECT_DIR:-${OPROVER_LEAN_PROJECT_DIR:-${OPROVER_KIMINA_LEAN_SERVER_ROOT}/mathlib4}}"
export LEAN_SERVER_REPL_PATH="${LEAN_SERVER_REPL_PATH:-${OPROVER_LEAN_REPL_PATH:-${OPROVER_KIMINA_LEAN_SERVER_ROOT}/repl/.lake/build/bin/repl}}"

if [ ! -d "${LEAN_SERVER_PROJECT_DIR}" ]; then
  echo "Error: Lean project directory does not exist: ${LEAN_SERVER_PROJECT_DIR}" >&2
  echo "Run 'bash setup.sh' from components/kimina-lean-server, or set LEAN_SERVER_PROJECT_DIR." >&2
  exit 1
fi

if [ ! -x "${LEAN_SERVER_REPL_PATH}" ]; then
  echo "Error: Lean repl executable does not exist or is not executable: ${LEAN_SERVER_REPL_PATH}" >&2
  echo "Run 'bash setup.sh' from components/kimina-lean-server, or set LEAN_SERVER_REPL_PATH." >&2
  exit 1
fi

if [ -f "${OPROVER_ELAN_ENV:-${OPROVER_KIMINA_LEAN_SERVER_ROOT}/.elan/env}" ]; then
  source "${OPROVER_ELAN_ENV:-${OPROVER_KIMINA_LEAN_SERVER_ROOT}/.elan/env}"
fi

export PYTHONPATH="${OPROVER_KIMINA_LEAN_SERVER_ROOT}:${OPROVER_KIMINA_LEAN_SERVER_ROOT}/client:${PYTHONPATH:-}"

echo "Starting Lean server instance #${formatted_id} on port ${PORT}"
echo "Verifier root: ${OPROVER_KIMINA_LEAN_SERVER_ROOT}"
echo "Lean project dir: ${LEAN_SERVER_PROJECT_DIR}"
echo "Lean repl path: ${LEAN_SERVER_REPL_PATH}"
cd "${OPROVER_KIMINA_LEAN_SERVER_ROOT}"
exec python -m server
