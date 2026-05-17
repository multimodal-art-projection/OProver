#!/bin/bash
#
# Multi-round feedback inference launcher.
#
# This is the canonical entrypoint for evaluating and running OProver inference.
# It boots a Lean verifier server, then drives `run_tp_feedback.py` for the
# requested number of refinement rounds against the chosen model and dataset.
#
# Usage:
#   bash run_tp_feedback.sh [SPLIT_NUM] [MODEL_NAME] [DATASET_NAME] \
#                           [PROMPT_CONFIG] [MAX_ROUNDS] [INPUT_FILE] \
#                           [RECONSTRUCT_PROOF] [MODEL_PATH] [FORCE_RERUN] \
#                           [CONTINUE_ON_SUCCESS]
#
# Common scenarios (uncomment / set environment variables before invoking):
#
#   # 1. Quick smoke run on the default split of minif2f
#   bash run_tp_feedback.sh
#
#   # 2. Full minif2f evaluation, 4 refinement rounds, BoN scoring
#   bash run_tp_feedback.sh 0 Goedel-Prover-V2-8B minif2f_test proof_cot_feedback-bon 4
#
#   # 3. Evaluate a custom checkpoint by path
#   bash run_tp_feedback.sh 0 /abs/path/to/ckpt minif2f_test proof_cot_feedback-bon 4
#
#   # 4. Re-run from scratch (overwriting cached results)
#   FORCE_RERUN=true bash run_tp_feedback.sh 0 Goedel-Prover-V2-8B minif2f_test
#
# Positional argument reference:
#   SPLIT_NUM           Shard index used for file naming (default: 0)
#   MODEL_NAME          Model registry key OR absolute checkpoint path
#                       (default: Goedel-Prover-V2-8B)
#   DATASET_NAME        Benchmark name registered in config/dataset_paths.yaml
#                       (default: minif2f_test)
#   PROMPT_CONFIG       Prompt template id; use a `*-bon` variant for
#                       best-of-N scoring (default: proof_cot_feedback-bon)
#   MAX_ROUNDS          Number of refinement rounds (default: 4)
#   INPUT_FILE          Override input JSONL path. If empty, derived from
#                       OPROVER_DATA_ROOT and DATASET_NAME (default: "")
#   RECONSTRUCT_PROOF   Whether to reconstruct proofs after BoN (default: True)
#   MODEL_PATH          Override checkpoint path even when MODEL_NAME is a
#                       registry key (default: "")
#   FORCE_RERUN         Re-run even if a final result file already exists
#                       (default: false)
#   CONTINUE_ON_SUCCESS Keep running rounds after the first success
#                       (default: false)
#
# Environment variables resolved by scripts/oprover_env.sh:
#   OPROVER_INFERENCE_ROOT         this directory
#   OPROVER_KIMINA_LEAN_SERVER_ROOT Lean verifier root
#   OPROVER_OUTPUT_ROOT            output directory
#   OPROVER_DATA_ROOT              dataset root
#   OPROVER_LEAN_SERVER_PORT       Lean verifier port (default: 8002)
#   OPROVER_MAX_HEARTBEATS         Lean kernel heartbeats (default: 4000000)
#   OPROVER_INFERENCE_CONDA_ENV    conda env for inference (default: oprover)
#   OPROVER_PROOF_CONDA_ENV        conda env for Lean server (default: proof)

set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_INFERENCE_ROOT=${OPROVER_INFERENCE_ROOT:-${SCRIPT_DIR}}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_INFERENCE_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"

VALIDATION_PID=""
cleanup_validation_service() {
    if [ -n "${VALIDATION_PID:-}" ] && kill -0 "${VALIDATION_PID}" 2>/dev/null; then
        echo "Stopping validation service PID: ${VALIDATION_PID}"
        kill "${VALIDATION_PID}" 2>/dev/null || true
        wait "${VALIDATION_PID}" 2>/dev/null || true
    fi
}
trap cleanup_validation_service EXIT INT TERM


# Argument parsing
SPLIT_NUM=${1:-"0"}
MODEL_NAME=${2:-"Goedel-Prover-V2-8B"}
DATASET_NAME=${3:-"minif2f_test"}
PROMPT_CONFIG=${4:-"proof_cot_feedback-bon"}
MAX_ROUNDS=${5:-"4"}
INPUT_FILE=${6:-""}
RECONSTRUCT_PROOF=${7:-"True"}
MODEL_PATH=${8:-""}
FORCE_RERUN=${9:-"false"}
CONTINUE_ON_SUCCESS=${10:-"false"}

# Lean kernel `maxHeartbeats` (0 = unlimited; 200000 is the upstream Lean default).
# We keep this high to avoid kernel timeouts on long proofs.
MAX_HEARTBEATS=${OPROVER_MAX_HEARTBEATS:-4000000}

# Treat MODEL_PATH="none" as empty (convenience for callers that always pass 9 args)
if [ "$MODEL_PATH" = "none" ]; then
    MODEL_PATH=""
fi

# If MODEL_NAME is an absolute path, treat it as MODEL_PATH and synthesize a label
if [[ "$MODEL_NAME" == /* ]]; then
    echo "Detected absolute path in MODEL_NAME: $MODEL_NAME"
    MODEL_PATH="$MODEL_NAME"

    MODEL_PATH_CLEAN="${MODEL_PATH%/}"
    LAST_DIR=$(basename "$MODEL_PATH_CLEAN")
    PARENT_DIR=$(basename "$(dirname "$MODEL_PATH_CLEAN")")
    MODEL_NAME="${PARENT_DIR}_${LAST_DIR}"

    echo "  -> MODEL_PATH: $MODEL_PATH"
    echo "  -> Generated MODEL_NAME (for logging): $MODEL_NAME"
fi

# Set up CUDA env and activate conda
oprover_source_env "${OPROVER_CUDA_ENV_SCRIPT:-}" oprover

# Build default INPUT_FILE if not provided
if [ -z "$INPUT_FILE" ]; then
    INPUT_FILE="${OPROVER_DATA_ROOT}/${DATASET_NAME}/lean_statement_part_${SPLIT_NUM}.jsonl"
fi

cd "${OPROVER_INFERENCE_ROOT}"
export PYTHONPATH="${OPROVER_INFERENCE_ROOT}:${PYTHONPATH:-}"

# Isolate from user-site (~/.local/lib/...) by default. Users who happen to have
# an incompatible `transformers` version installed under their home directory
# will otherwise shadow the conda env's tokenizers/transformers and break vLLM
# at load time (e.g. `Qwen2Tokenizer has no attribute all_special_tokens_extended`).
# Override OPROVER_USER_SITE=1 in the environment to opt back in.
if [ "${OPROVER_USER_SITE:-0}" != "1" ]; then
    export PYTHONNOUSERSITE=1
fi

LOG_DIR="${OPROVER_OUTPUT_ROOT}/generated_data/${DATASET_NAME}/${MODEL_NAME}_results/logs"
mkdir -p "$LOG_DIR"

echo "====================================="
echo "Multi-Round Feedback Inference"
echo "====================================="
echo "Model Name:        $MODEL_NAME"
echo "Model Path:        ${MODEL_PATH:-'from config'}"
echo "Dataset:           $DATASET_NAME"
echo "Split Number:      $SPLIT_NUM"
echo "Prompt Config:     $PROMPT_CONFIG"
echo "Max Rounds:        $MAX_ROUNDS"
echo "Input File:        $INPUT_FILE"
echo "Reconstruct Proof: $RECONSTRUCT_PROOF"
echo "Max Heartbeats:    $MAX_HEARTBEATS"
echo "Log Directory:     $LOG_DIR"
echo "====================================="

# Verify input file
if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: Input file does not exist: $INPUT_FILE"
    exit 1
fi
echo "Input file found: $INPUT_FILE"
echo ""

# ------------------------------------------------------------------
# Pre-check: skip if final result is already on disk
# ------------------------------------------------------------------

OUTPUT_DATA_ROOT="${OPROVER_OUTPUT_ROOT}/generated_data"
if [[ "$DATASET_NAME" == /* ]]; then
    DATASET_DIR_NAME=$(basename "$DATASET_NAME")
else
    DATASET_DIR_NAME="$DATASET_NAME"
fi

OUTPUT_DIR="${OUTPUT_DATA_ROOT}/${DATASET_DIR_NAME}/${MODEL_NAME}_results"
SPLIT_NUM_FORMATTED=$(printf "%02d" "$SPLIT_NUM")
FINAL_PROOF_FILE="${OUTPUT_DIR}/part_${SPLIT_NUM_FORMATTED}_round${MAX_ROUNDS}_proof.jsonl"

echo "Checking for existing results..."
echo "  Final proof file: $FINAL_PROOF_FILE"

# If the final round file already exists and is non-empty, treat the task as done.
# To force a re-run, set FORCE_RERUN=true.
if [ "$FORCE_RERUN" != "true" ] && [ -f "$FINAL_PROOF_FILE" ] && [ -s "$FINAL_PROOF_FILE" ]; then
    echo ""
    echo "====================================="
    echo "Task already completed"
    echo "====================================="
    echo "Final validation result already exists:"
    echo "  $FINAL_PROOF_FILE"
    echo "All ${MAX_ROUNDS} rounds have been completed for split ${SPLIT_NUM_FORMATTED}."
    echo "Skipping inference and validation."
    echo "Set FORCE_RERUN=true to override."
    echo "====================================="
    exit 0
fi

if [ "$FORCE_RERUN" = "true" ]; then
    echo "FORCE_RERUN=true - will re-run even if results exist"
fi
echo ""

# ------------------------------------------------------------------
# 1. Start Lean verifier service in the background
# ------------------------------------------------------------------
echo "Starting validation service..."
oprover_activate_conda "${OPROVER_PROOF_CONDA_ENV:-proof}"
cd "${OPROVER_KIMINA_LEAN_SERVER_ROOT}/server/proof"
# Server-side fallback default; the client (lean_proof_v2.py) also injects a per-request value.
export LEAN_SERVER_DEFAULT_MAX_HEARTBEATS="$MAX_HEARTBEATS"
bash start_servers.sh "01" "${OPROVER_LEAN_SERVER_PORT:-8002}" > "$LOG_DIR/validation_server.log" 2>&1 &
VALIDATION_PID=$!
echo "Validation service PID: $VALIDATION_PID"

echo "Waiting for validation service to start..."
sleep 15
echo "Validation service should be running"

# ------------------------------------------------------------------
# 2. Run inference
# ------------------------------------------------------------------
echo "Starting inference script..."
cd "${OPROVER_INFERENCE_ROOT}"
oprover_activate_conda "${OPROVER_INFERENCE_CONDA_ENV:-oprover}"

INFERENCE_CMD=(
    python run_tp_feedback.py
    --split_num "$SPLIT_NUM"
    --model_name "$MODEL_NAME"
    --dataset_name "$DATASET_NAME"
    --prompt_config "$PROMPT_CONFIG"
    --max_rounds "$MAX_ROUNDS"
    --input_file "$INPUT_FILE"
    --reconstruct_proof "$RECONSTRUCT_PROOF"
    --max_heartbeats "$MAX_HEARTBEATS"
    --continue_on_success "$CONTINUE_ON_SUCCESS"
)
if [ -n "$MODEL_PATH" ]; then
    INFERENCE_CMD+=(--model_path "$MODEL_PATH")
fi

"${INFERENCE_CMD[@]}" > "$LOG_DIR/inference_${MODEL_NAME}_${SPLIT_NUM}.log" 2>&1 &
INFERENCE_PID=$!
echo "Inference script PID: $INFERENCE_PID"

# ------------------------------------------------------------------
# 3. Wait for inference to finish, then clean up
# ------------------------------------------------------------------
echo "Waiting for inference to complete..."
set +e
wait "$INFERENCE_PID"
INFERENCE_EXIT=$?
set -e

echo "Cleaning up validation service..."
cleanup_validation_service
trap - EXIT INT TERM

if [ "$INFERENCE_EXIT" -ne 0 ]; then
    echo "Inference failed with exit code: $INFERENCE_EXIT"
    exit "$INFERENCE_EXIT"
fi

echo "====================================="
echo "Process completed."
echo "Logs available in: $LOG_DIR"
echo "====================================="
