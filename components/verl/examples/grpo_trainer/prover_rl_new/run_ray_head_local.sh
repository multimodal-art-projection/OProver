#!/usr/bin/env bash
# Start a local Ray head node (single-node, no multi-machine bootstrap).
#
# Usage:
#   bash components/verl/examples/grpo_trainer/prover_rl_new/run_ray_head_local.sh
#
# Configurable via environment:
#   RAY_PORT             port for the Ray head GCS (default: 6380)
#   RAY_NUM_GPUS         GPUs to register with Ray (default: nvidia-smi count)
#   RAY_TEMP_DIR         Ray temp directory (default: /tmp/ray_head)
#   RAY_HEAD_IP          override the auto-detected head IP
#   IP_ROUTE_TARGET      target used to discover the local outbound IP via
#                        'ip route get <target>' (default: 8.8.8.8)
#
# Auto-detects the local outbound IP and registers all visible GPUs. For
# multi-node setups, run this on the head node and then attach workers with
#   ray start --address=<head_ip>:<port> --num-gpus=<n>
# on each worker node.

# NOTE: we deliberately avoid `set -e` here. Conda's bash hooks return
# non-zero in some shell configurations (notably when a hook prints a deprecation
# warning), and we want to keep going. Errors that actually matter are surfaced
# by ray itself further down.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"

RAY_PORT=${RAY_PORT:-6380}
RAY_TEMP_DIR=${RAY_TEMP_DIR:-/tmp/ray_head}
IP_ROUTE_TARGET=${IP_ROUTE_TARGET:-8.8.8.8}

# Pick a head IP: caller override, otherwise probe the outbound interface, then
# fall back to 127.0.0.1 for a fully local run.
if [ -z "${RAY_HEAD_IP:-}" ]; then
    RAY_HEAD_IP=$(ip route get "${IP_ROUTE_TARGET}" 2>/dev/null | grep -oP 'src \K\S+' || true)
fi
if [ -z "${RAY_HEAD_IP:-}" ]; then
    RAY_HEAD_IP=127.0.0.1
fi

# Detect available GPUs unless overridden.
if [ -z "${RAY_NUM_GPUS:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        RAY_NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)
    elif command -v nvidia-smi >/dev/null 2>&1; then
        RAY_NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
    else
        RAY_NUM_GPUS=0
    fi
fi

mkdir -p "${RAY_TEMP_DIR}"

# Conservative cluster timeouts to tolerate slow first-time Lean/Triton compiles.
export RAY_raylet_start_wait_time_s=${RAY_raylet_start_wait_time_s:-300}
export RAY_gcs_server_request_timeout_seconds=${RAY_gcs_server_request_timeout_seconds:-180}
export RAY_health_check_initial_delay_ms=${RAY_health_check_initial_delay_ms:-30000}

# Don't poison NCCL with a stale GID set by the host.
unset NCCL_IB_GID_INDEX

echo "============================================"
echo "Starting Ray head"
echo "  IP:        ${RAY_HEAD_IP}"
echo "  port:      ${RAY_PORT}"
echo "  num_gpus:  ${RAY_NUM_GPUS}"
echo "  temp_dir:  ${RAY_TEMP_DIR}"
echo "============================================"

# Activate the verlnew conda environment so 'ray' resolves to the verl install.
oprover_activate_conda "${OPROVER_VERL_CONDA_ENV:-verlnew}"

# Stop any existing head before re-binding the port.
ray stop --force 2>/dev/null || true

ray start --head \
    --node-ip-address="${RAY_HEAD_IP}" \
    --port="${RAY_PORT}" \
    --include-dashboard=false \
    --temp-dir="${RAY_TEMP_DIR}" \
    --num-gpus="${RAY_NUM_GPUS}"

echo ""
echo "Ray head ready at ${RAY_HEAD_IP}:${RAY_PORT}"
echo "Use this address when launching the RL trainer:"
echo "  RAY_ADDRESS=${RAY_HEAD_IP}:${RAY_PORT}"
