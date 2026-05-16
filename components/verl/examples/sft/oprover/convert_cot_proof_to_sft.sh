#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"

INPUT_FILE=${1:-"${OPROVER_DATA_ROOT}/oprover/verl_sft_data_1209_reduce_length/train_final_sft.jsonl"}
OUTPUT_FILE=${2:-"${OPROVER_DATA_ROOT}/oprover/verl_sft_data_1209_reduce_length/train1.parquet"}
python "${SCRIPT_DIR}/convert_cot_proof_to_sft.py" "${INPUT_FILE}" -o "${OUTPUT_FILE}"
