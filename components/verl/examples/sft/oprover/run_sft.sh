SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"

#!/bin/bash

# OProver Qwen3-8B SFT training launcher script
# Fully mirrors steptron/playground/pretrain/run_qwen3_1127_32k.sh
#
# Correspondence:
# - steptron: run_qwen3_1127_32k.sh -> rlaunch_run.py -> spawn_tasks() -> rlaunch -> smartrun
# - verl:     run_sft.sh -> torchrun_launcher.py -> spawn_tasks() -> rlaunch -> smartrun.py
#
# Usage:
#   bash run_sft.sh [extra_args...]
#
# Examples:
#   bash run_sft.sh                                        # use all defaults from the config file
#   bash run_sft.sh trainer.total_training_steps=10000     # override training steps
#   bash run_sft.sh resource_cfg.replica=2                 # multi-node training
#   bash run_sft.sh resource_cfg.charged_group=project     # override quota group
#
# Configuration notes:
#   - charged_group is set in the config file: qwen3_base_1205.py
#   - default: resource_cfg.charged_group = "buffer"
#   - can be overridden via: resource_cfg.charged_group=project

echo "Starting OProver Qwen3-8B SFT Training..."
echo "Configuration: ${OPROVER_VERL_ROOT}/examples/sft/oprover/qwen3_chat_1205.py"

# cd to verl directory (mirrors steptron cd ${OPROVER_ROOT}/steptron)
cd "${OPROVER_VERL_ROOT}"

# activate conda env (mirrors steptron conda activate steptron)
oprover_activate_conda "${OPROVER_VERL_CONDA_ENV:-verlnew}"

# create log directory
mkdir -p "${OPROVER_OUTPUT_ROOT}/sft/logs"

# ensure using verlnew env Python (mirrors steptron export PATH)

# run in background using nohup
# charged_group is read from config; all params passed via "$@"
nohup python verl/tools/torchrun_launcher.py \
    ${OPROVER_VERL_ROOT}/examples/sft/oprover/qwen3_chat_1205.py \
    "$@" \
    > ${OPROVER_OUTPUT_ROOT}/sft/logs/submit_job_oprover_sft.log 2>&1 &

echo "Training job submitted successfully!"
echo "You can monitor the job status using brainctl commands."
echo "Log file: examples/sft/oprover/logs/submit_job_oprover_sft.log"
