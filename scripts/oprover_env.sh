#!/usr/bin/env bash
# Shared path configuration for OProver scripts.
# Source this file from any subdirectory to get repo-relative defaults.

if [ -z "${OPROVER_ROOT:-}" ]; then
  if [ -n "${BASH_SOURCE[0]:-}" ]; then
    OPROVER_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  else
    OPROVER_ROOT=$(pwd)
  fi
fi

export OPROVER_ROOT
export OPROVER_INFERENCE_ROOT="${OPROVER_INFERENCE_ROOT:-${OPROVER_ROOT}/components/inference}"
export OPROVER_VERL_ROOT="${OPROVER_VERL_ROOT:-${OPROVER_ROOT}/components/verl}"
export OPROVER_KIMINA_LEAN_SERVER_ROOT="${OPROVER_KIMINA_LEAN_SERVER_ROOT:-${OPROVER_ROOT}/components/kimina-lean-server}"
export OPROVER_STEPTRONOSS_ROOT="${OPROVER_STEPTRONOSS_ROOT:-${OPROVER_ROOT}/components/steptronoss}"
export OPROVER_DATA_TOOLS_ROOT="${OPROVER_DATA_TOOLS_ROOT:-${OPROVER_ROOT}/components/data_tools}"

# Backward-compatible aliases for scripts or user environments that still use the old names.
export OPROVER_VERL_PROVER_ROOT="${OPROVER_VERL_PROVER_ROOT:-${OPROVER_VERL_ROOT}}"
export OPROVER_TRAINING_ROOT="${OPROVER_TRAINING_ROOT:-${OPROVER_VERL_ROOT}}"
export OPROVER_VERIFIER_ROOT="${OPROVER_VERIFIER_ROOT:-${OPROVER_KIMINA_LEAN_SERVER_ROOT}}"

export OPROVER_DATA_ROOT="${OPROVER_DATA_ROOT:-${OPROVER_ROOT}/data}"
export OPROVER_MODEL_ROOT="${OPROVER_MODEL_ROOT:-${OPROVER_ROOT}/models}"
export OPROVER_OUTPUT_ROOT="${OPROVER_OUTPUT_ROOT:-${OPROVER_ROOT}/outputs}"
export OPROVER_CACHE_ROOT="${OPROVER_CACHE_ROOT:-${OPROVER_ROOT}/.cache}"
export OPROVER_RL_OUTPUT_ROOT="${OPROVER_RL_OUTPUT_ROOT:-${OPROVER_OUTPUT_ROOT}/rl_model}"
export OPROVER_TRITON_CACHE="${OPROVER_TRITON_CACHE:-${OPROVER_CACHE_ROOT}/triton}"
export OPROVER_SYNC_DIR="${OPROVER_SYNC_DIR:-${OPROVER_CACHE_ROOT}/sync}"

mkdir -p "${OPROVER_DATA_ROOT}" "${OPROVER_OUTPUT_ROOT}" "${OPROVER_CACHE_ROOT}" \
         "${OPROVER_RL_OUTPUT_ROOT}" "${OPROVER_TRITON_CACHE}" "${OPROVER_SYNC_DIR}"

oprover_source_env() {
  local script_path="$1"
  local env_name="${2:-}"
  if [ -n "${script_path}" ] && [ -f "${script_path}" ]; then
    source "${script_path}" ${env_name}
  fi
}

oprover_activate_conda() {
  local env_name="$1"
  if [ -z "${env_name}" ]; then
    return 0
  fi
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${env_name}"
  elif [ -n "${OPROVER_CONDA_SH:-}" ] && [ -f "${OPROVER_CONDA_SH}" ]; then
    source "${OPROVER_CONDA_SH}"
    conda activate "${env_name}"
  else
    echo "Warning: conda not found; continuing without activating ${env_name}." >&2
  fi
}
