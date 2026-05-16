#!/bin/bash
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"
# Launch a local Lean4 HTTP server (no Ray Actor)
# Used for local HTTP mode during training, bypassing Ray remote calls for better performance.
#
# Usage:
#   bash run_local_lean4.sh                    # default config
#   PORT=8002 MAX_REPLS=150 bash run_local_lean4.sh  # custom config

set -e

# ============================================
# Config parameters
# ============================================
PORT="${PORT:-8002}"
MAX_REPLS="${MAX_REPLS:-150}"
# Optional: server-side default heartbeat limit (Lean option).
# If set, Kimina Lean Server will inject `set_option maxHeartbeats N` into each snippet header.
DEFAULT_MAX_HEARTBEATS="${DEFAULT_MAX_HEARTBEATS:-}"
LEAN_SERVER_DIR="${OPROVER_KIMINA_LEAN_SERVER_ROOT}"
REPL_DIR="${OPROVER_LEAN_REPL_ROOT:-${LEAN_SERVER_DIR}/repl}"

echo "=========================================="
echo "Launching local Lean4 HTTP server"
echo "=========================================="
echo "Configuration:"
echo "  Port: ${PORT}"
echo "  Max REPLs: ${MAX_REPLS}"
echo "  Default maxHeartbeats: ${DEFAULT_MAX_HEARTBEATS:-<unset>}"
echo "  Server directory: ${LEAN_SERVER_DIR}"
echo ""

# ============================================
# Environment checks
# ============================================

# Check directory exists
if [ ! -d "${LEAN_SERVER_DIR}" ]; then
    echo "❌ Error: Lean server directory not found: ${LEAN_SERVER_DIR}"
    exit 1
fi

# Check repl directory
if [ ! -d "${LEAN_SERVER_DIR}/repl" ]; then
    echo "❌ Error: repl directory not found: ${LEAN_SERVER_DIR}/repl"
    exit 1
fi

# ============================================
# Clean up old processes
# ============================================

# Check if port is in use
if lsof -Pi :${PORT} -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "⚠️  Port ${PORT} is already in use"

    # Try to get process info
    OLD_PID=$(lsof -ti:${PORT} 2>/dev/null | head -1)
    if [ ! -z "$OLD_PID" ]; then
        echo "   Old process PID: ${OLD_PID}"
        ps -p ${OLD_PID} -o pid,cmd 2>/dev/null || true

        echo "   Cleaning up old process..."
        kill -TERM ${OLD_PID} 2>/dev/null || true

        # Wait for process to end
        for i in {1..5}; do
            if ! kill -0 ${OLD_PID} 2>/dev/null; then
                break
            fi
            sleep 1
        done

        # Force kill if still running
        if kill -0 ${OLD_PID} 2>/dev/null; then
            echo "   Force killing process..."
            kill -9 ${OLD_PID} 2>/dev/null || true
            sleep 1
        fi

        echo "   ✓ Old process cleaned up"
    fi
fi

# ============================================
# Start Lean server
# ============================================

# Activate conda environment
if [ -n "${OPROVER_CONDA_SH:-}" ] && [ -f "${OPROVER_CONDA_SH}" ]; then
    source "${OPROVER_CONDA_SH}"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
elif [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
fi
conda activate "${OPROVER_LEAN_CONDA_ENV:-proof}"

# Set environment variables
export LEAN_SERVER_MAX_REPLS=${MAX_REPLS}
export LEAN_SERVER_MAX_REPL_MEM=12G
export LEAN_SERVER_MAX_WAIT=300  # Increased to allow Lean4 compilation (was 10)
export LEAN_SERVER_PORT=${PORT}
if [ -n "${DEFAULT_MAX_HEARTBEATS}" ]; then
  export LEAN_SERVER_DEFAULT_MAX_HEARTBEATS="${DEFAULT_MAX_HEARTBEATS}"
fi
export PYTHONPATH=${LEAN_SERVER_DIR}:${LEAN_SERVER_DIR}/client:${PYTHONPATH}

# Enter repl directory
cd "${REPL_DIR}"

# Load elan environment
if [ -f "${LEAN_SERVER_DIR}/.elan/env" ]; then
    source ${LEAN_SERVER_DIR}/.elan/env
fi

# Create log directory

# Log file
# IMPORTANT: In some environments the logs directory is on a shared filesystem across nodes.
# Include hostname to avoid log overwrites when multiple servers start in the same second.
HOST_TAG="$(hostname -s 2>/dev/null || hostname || echo unknown_host)"
LOG_DIR="${OPROVER_OUTPUT_ROOT}/kimina-lean-server/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/lean_server_local_${HOST_TAG}_${PORT}_$(date +%Y%m%d_%H%M%S).log"

echo "Starting Lean server..."
echo "  Log file: ${LOG_FILE}"

# Start the server (background)
nohup python -m server > ${LOG_FILE} 2>&1 &

SERVER_PID=$!

echo "  Process PID: ${SERVER_PID}"
echo ""

# ============================================
# Simple health check
# ============================================
echo "Waiting for server initialization (5 seconds)..."
sleep 5

echo "Testing connection..."
if curl -s http://localhost:${PORT}/health >/dev/null 2>&1; then
    echo "✅ Server started successfully"
elif kill -0 ${SERVER_PID} 2>/dev/null; then
    echo "⚠️  Server process running but not ready yet (needs more time to load Mathlib)"
    echo "   This is normal, the training script will wait"
else
    echo "❌ Server failed to start"
    echo "   Check logs: tail -20 ${LOG_FILE}"
fi

echo ""
echo "=========================================="
echo "✓ Startup complete"
echo "=========================================="
