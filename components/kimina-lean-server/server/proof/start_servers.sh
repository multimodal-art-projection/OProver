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
# The Lean "project dir" is the directory containing the lakefile that pulls in
# Mathlib. In kimina-lean-server's setup that is `repl/` itself (which depends on
# Mathlib in its lakefile), NOT a separate `mathlib4/` checkout.
export LEAN_SERVER_PROJECT_DIR="${LEAN_SERVER_PROJECT_DIR:-${OPROVER_LEAN_PROJECT_DIR:-${OPROVER_KIMINA_LEAN_SERVER_ROOT}/repl}}"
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

# elan looks up installed toolchains under $ELAN_HOME (defaults to ~/.elan).
# If the user has installed elan + toolchains inside the verifier tree itself
# (the default layout used by `setup.sh`), point ELAN_HOME there so that elan
# can find them instead of trying to redownload v4.15.0 into the user home.
ELAN_HOME_DEFAULT="${OPROVER_ELAN_HOME:-${OPROVER_KIMINA_LEAN_SERVER_ROOT}/.elan}"
if [ -d "${ELAN_HOME_DEFAULT}" ] && [ -z "${ELAN_HOME:-}" ]; then
  export ELAN_HOME="${ELAN_HOME_DEFAULT}"
fi

# Make the toolchain visible on PATH. Two layouts are supported:
#   (a) a sourceable `.elan/env` shim that prepends the toolchain bin dir;
#   (b) a plain ELAN_HOME with `bin/` and `toolchains/...` underneath.
if [ -f "${OPROVER_ELAN_ENV:-${ELAN_HOME_DEFAULT}/env}" ]; then
  source "${OPROVER_ELAN_ENV:-${ELAN_HOME_DEFAULT}/env}"
elif [ -d "${ELAN_HOME_DEFAULT}/bin" ]; then
  export PATH="${ELAN_HOME_DEFAULT}/bin:${PATH}"
fi

export PYTHONPATH="${OPROVER_KIMINA_LEAN_SERVER_ROOT}:${OPROVER_KIMINA_LEAN_SERVER_ROOT}/client:${PYTHONPATH:-}"

echo "Starting Lean server instance #${formatted_id} on port ${PORT}"
echo "Verifier root: ${OPROVER_KIMINA_LEAN_SERVER_ROOT}"
echo "Lean project dir: ${LEAN_SERVER_PROJECT_DIR}"
echo "Lean repl path: ${LEAN_SERVER_REPL_PATH}"
echo "ELAN_HOME: ${ELAN_HOME:-<unset>}"
cd "${OPROVER_KIMINA_LEAN_SERVER_ROOT}"
exec python -m server
