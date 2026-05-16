#!/usr/bin/env bash
# Cluster job-submission wrapper for model_merger.sh.
#
# The internal job-submission helper (submit_job_tts.sh) is not part of OProver-OSS.
# To run the merger on your scheduler of choice, wrap the call below in your own
# launcher (sbatch, kubectl, ray submit, etc.).
#
# Example direct invocation:
#   bash scripts/model_merger.sh global_step_14
#
# Example with Slurm:
#   sbatch --gres=gpu:1 --wrap "bash scripts/model_merger.sh global_step_14"

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bash "${SCRIPT_DIR}/model_merger.sh" "$@"
