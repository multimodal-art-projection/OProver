#!/usr/bin/env bash
# Merge a Megatron-saved actor checkpoint back into a single HF-compatible directory.
#
# Usage:
#   OPROVER_RL_OUTPUT_ROOT=/path/to/rl_model \
#   bash scripts/model_merger.sh oprover-rl-default/global_step_14
#
# Or pass an absolute path:
#   bash scripts/model_merger.sh /abs/path/to/run/global_step_14

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
if [ -f "${OPROVER_ROOT}/scripts/oprover_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${OPROVER_ROOT}/scripts/oprover_env.sh"
fi

if [ -n "${OPROVER_CUDA124_ENV_SCRIPT:-}" ] && [ -f "${OPROVER_CUDA124_ENV_SCRIPT}" ]; then
    # shellcheck disable=SC1090
    source "${OPROVER_CUDA124_ENV_SCRIPT}" "${OPROVER_VERL_CONDA_ENV:-verlnew}"
fi

cd "${OPROVER_VERL_ROOT}"

step_path=${1:-}
if [ -z "${step_path}" ]; then
    echo "Usage: $0 <step_path>" >&2
    echo "  step_path is either absolute or relative to \${OPROVER_RL_OUTPUT_ROOT}." >&2
    exit 1
fi

if [[ "${step_path}" = /* ]]; then
    model_path="${step_path}"
else
    model_path="${OPROVER_RL_OUTPUT_ROOT:-./outputs/rl_model}/${step_path}"
fi

python3 -m verl.model_merger merge \
    --backend megatron \
    --local_dir "${model_path}/actor" \
    --target_dir "${model_path}"
