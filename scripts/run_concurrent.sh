#!/usr/bin/env bash
set -euo pipefail
START=${1:?start index required}
END=${2:?end index required}
MAX_CONCURRENCY=${3:?max concurrency required}
COMMAND_TEMPLATE=${4:?command template required}
LOG_DIR=${5:?log dir required}

mkdir -p "${LOG_DIR}"
running=0
for i in $(seq "${START}" "${END}"); do
  formatted=$(printf "%02d" "${i}")
  cmd=${COMMAND_TEMPLATE//\{i\}/${formatted}}
  (
    echo "[run_concurrent] ${cmd}"
    bash -lc "${cmd}"
  ) > "${LOG_DIR}/job_${formatted}.log" 2>&1 &
  running=$((running + 1))
  if [ "${running}" -ge "${MAX_CONCURRENCY}" ]; then
    wait -n
    running=$((running - 1))
  fi
done
wait
