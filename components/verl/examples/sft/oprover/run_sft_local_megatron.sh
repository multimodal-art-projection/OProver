#!/bin/bash
# Run this script from the Ray cluster head node;
# it automatically distributes distributed training across all nodes via Ray.
#
# Identical format to run_sft_local.sh, but uses the Megatron backend.
#
# Usage:
#   bash examples/sft/oprover/run_sft_local_megatron.sh

set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"


# ============================================
# 1. Basic configuration
# ============================================
# Ray cluster config (usually the head node IP)
export IP_ADDRESS=$(ip route get 8.8.8.8 | grep -oP 'src \K\S+') # auto-detect local IP as head IP
export RAY_PORT=6380                            # ensure port matches the one used when starting Ray
export RAY_ADDRESS="${IP_ADDRESS}:${RAY_PORT}"

# Project paths
PROJECT_ROOT="${OPROVER_VERL_ROOT}"
RAY_SCRIPT="${PROJECT_ROOT}/examples/grpo_trainer/prover_rl_new/run_commands_on_ray_cluster.py"

# ============================================
# Key difference: use Megatron config file
# ============================================
TRAIN_SCRIPT="examples/sft/oprover/qwen3_chat_1205_megatron.py"

# Log directory
LOG_DIR="${OPROVER_OUTPUT_ROOT}/sft/logs"
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/megatron_sft_${TIMESTAMP}.log"

# ============================================
# 2. Prepare training command (same as run_sft_local.sh)
# ============================================
# This is the actual command executed on each node
# Note: we use run_wrapper.sh to initialize the environment (NCCL, WandB, etc.)
# smartrun.py is called by run_wrapper.sh and handles distributed coordination

CMD_TO_RUN="cd ${PROJECT_ROOT} && \
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 && \
bash verl/tools/run_wrapper.sh \
python verl/tools/smartrun.py ${TRAIN_SCRIPT}"

# ============================================
# 3. Dispatch tasks via Ray (same as run_sft_local.sh)
# ============================================
echo "========================================================"
echo "🚀 Launching distributed training (Megatron Backend)"
echo "========================================================"
echo "Head Node IP: ${IP_ADDRESS}"
echo "Ray Address : ${RAY_ADDRESS}"
echo "Log File    : ${LOG_FILE}"
echo "Trainer     : verl.trainer.sft_trainer (Megatron)"
echo "Config      : ${TRAIN_SCRIPT}"
echo ""
echo "⚡ Megatron optimizations:"
echo "  - Context Parallel (CP): 4-way Ring Communication"
echo "  - Sequence length: 32768 (full support)"
echo ""
echo "Submitting tasks to Ray cluster..."

# Run Ray dispatch script in background via nohup
# --distributed flag auto-injects EXP_ID, RLAUNCH_REPLICA, etc. on each node
nohup python3 "${RAY_SCRIPT}" \
    "${CMD_TO_RUN}" \
    --address "${RAY_ADDRESS}" \
    --distributed \
    > "${LOG_FILE}" 2>&1 &

PID=$!
echo "✅ Task submitted! (PID: ${PID})"
echo "   Use 'tail -f ${LOG_FILE}' to view startup logs"
echo ""
echo "⚠️  Notes:"
echo "   1. First time using Megatron, monitor closely"
echo "   2. If Context Parallel communication times out, fall back to FSDP (16K)"
echo "   3. Monitor command: tail -f ${LOG_FILE} | grep -E 'step:|loss:|Error'"
echo "========================================================"
