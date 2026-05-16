#!/usr/bin/env bash
set -euo pipefail

# Build pre-retrieved RAG files for OProver RL data.
#
# Expected inputs:
#   1. Query embeddings directory containing *.jsonl with an "embedding" field.
#   2. One or more document-library jsonl files containing "embedding" plus
#      proof fields such as "formal_proof", "proof", or "lean_code".
#
# Typical usage:
#   bash components/verl/rag/retrieve.sh
#   DATASET=my_queries DOC_FILES="/path/lib1.jsonl:/path/lib2.jsonl" bash components/verl/rag/retrieve.sh
#
# Optional step:
#   RUN_EMBED=1 INPUT_DIR=/path/query_jsonl MODEL_PATH=/path/Qwen3-Embedding-8B bash components/verl/rag/retrieve.sh

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
if [ -f "${OPROVER_ROOT}/scripts/oprover_env.sh" ]; then
  source "${OPROVER_ROOT}/scripts/oprover_env.sh"
fi

DATASET=${DATASET:-"Proverbench"}
BASE_DIR=${BASE_DIR:-"${OPROVER_DATA_ROOT:-${OPROVER_ROOT}/data}"}

INPUT_DIR=${INPUT_DIR:-"${BASE_DIR}/${DATASET}"}
EMBEDDING_DIR=${EMBEDDING_DIR:-"${BASE_DIR}/${DATASET}_embeddings"}
RETRIEVED_DIR=${RETRIEVED_DIR:-"${BASE_DIR}/${DATASET}_embeddings/retrieved"}
FINAL_OUTPUT_DIR=${FINAL_OUTPUT_DIR:-"${BASE_DIR}/${DATASET}_retrieved"}

MIN_SIM=${MIN_SIM:-0.3}
MAX_SIM=${MAX_SIM:-0.85}
TOP_K=${TOP_K:-10}
FILE_CONCURRENCY=${FILE_CONCURRENCY:-15}
RUN_EMBED=${RUN_EMBED:-0}
MODEL_PATH=${MODEL_PATH:-"${OPROVER_MODEL_ROOT:-${OPROVER_ROOT}/models}/Qwen3-Embedding-8B"}

if [ -n "${OPROVER_RAG_ENV_SCRIPT:-}" ]; then
  # Optional project/user environment hook, e.g. CUDA + faiss/vLLM env.
  source "${OPROVER_RAG_ENV_SCRIPT}" "${OPROVER_RAG_CONDA_ENV:-}"
elif declare -f oprover_activate_conda >/dev/null 2>&1; then
  oprover_activate_conda "${OPROVER_RAG_CONDA_ENV:-}"
fi

if [ -n "${DOC_FILES:-}" ]; then
  IFS=':' read -r -a RAG_DOC_FILES <<< "${DOC_FILES}"
else
  RAG_DOC_FILES=(
    "${OPROVER_DATA_ROOT:-${OPROVER_ROOT}/data}/oprover/rag_libraries/statement_proof_embeddings.jsonl"
  )
fi

echo "========================================="
echo "Dataset:          ${DATASET}"
echo "INPUT_DIR:        ${INPUT_DIR}"
echo "EMBEDDING_DIR:    ${EMBEDDING_DIR}"
echo "RETRIEVED_DIR:    ${RETRIEVED_DIR}"
echo "FINAL_OUTPUT_DIR: ${FINAL_OUTPUT_DIR}"
echo "DOC_FILES:        ${#RAG_DOC_FILES[@]} libraries"
echo "TOP_K=${TOP_K}  MIN_SIM=${MIN_SIM}  MAX_SIM=${MAX_SIM}"
echo "========================================="

if [ "${RUN_EMBED}" = "1" ]; then
  echo "Step 1: Embedding queries from ${INPUT_DIR} to ${EMBEDDING_DIR}"
  mkdir -p "${EMBEDDING_DIR}"
  python3 "${SCRIPT_DIR}/embed_formal_statement.py" \
    --input_dir "${INPUT_DIR}" \
    --output_dir "${EMBEDDING_DIR}" \
    --model_path "${MODEL_PATH}"
fi

if [ ! -d "${EMBEDDING_DIR}" ] || ! find "${EMBEDDING_DIR}" -maxdepth 1 -name "*.jsonl" -print -quit | grep -q .; then
  echo "Error: no query embedding jsonl files found in ${EMBEDDING_DIR}." >&2
  echo "Run with RUN_EMBED=1 or set EMBEDDING_DIR to precomputed query embeddings." >&2
  exit 1
fi

echo "Step 2: Retrieve from each document library separately"
RETRIEVED_DIRS=()
for i in "${!RAG_DOC_FILES[@]}"; do
  DOC_FILE="${RAG_DOC_FILES[$i]}"
  if [ ! -f "${DOC_FILE}" ]; then
    echo "Warning: doc file not found, skipping: ${DOC_FILE}" >&2
    continue
  fi

  DOC_NAME=$(basename "${DOC_FILE}" .jsonl)
  SUB_RETRIEVED_DIR="${RETRIEVED_DIR}/source_${i}_${DOC_NAME}"
  EXISTING_COUNT=$(find "${SUB_RETRIEVED_DIR}" -name "*.jsonl" 2>/dev/null | wc -l)
  if [ "${EXISTING_COUNT}" -gt 0 ]; then
    echo "Step 2.$((i + 1)): SKIP ${DOC_NAME}; ${EXISTING_COUNT} files already exist"
    RETRIEVED_DIRS+=("${SUB_RETRIEVED_DIR}")
    continue
  fi

  echo "Step 2.$((i + 1)): Retrieving from ${DOC_NAME}"
  python3 "${SCRIPT_DIR}/retrieve_from_doc.py" \
    --document_file "${DOC_FILE}" \
    --query_dir "${EMBEDDING_DIR}" \
    --output_dir "${SUB_RETRIEVED_DIR}" \
    --idx 0 \
    --total_shards 1 \
    --file_concurrency "${FILE_CONCURRENCY}" \
    --min_sim "${MIN_SIM}" \
    --max_sim "${MAX_SIM}" \
    --top_k "${TOP_K}"

  RETRIEVED_DIRS+=("${SUB_RETRIEVED_DIR}")
done

if [ "${#RETRIEVED_DIRS[@]}" -eq 0 ]; then
  echo "Error: no retrieval outputs; check DOC_FILES." >&2
  exit 1
fi

if [ "${#RETRIEVED_DIRS[@]}" -gt 1 ]; then
  MERGED_DIR="${RETRIEVED_DIR}/merged"
  echo "Step 2.M: Merging ${#RETRIEVED_DIRS[@]} retrieval sources into ${MERGED_DIR}"
  python3 "${SCRIPT_DIR}/merge_retrieved.py" \
    --source_dirs "${RETRIEVED_DIRS[@]}" \
    --output_dir "${MERGED_DIR}" \
    --top_k "${TOP_K}"
  CONVERT_INPUT="${MERGED_DIR}"
else
  CONVERT_INPUT="${RETRIEVED_DIRS[0]}"
fi

echo "Step 3: Converting retrieved results to RAG format"
python3 "${SCRIPT_DIR}/convert_rag_format.py" \
  --input_dir "${CONVERT_INPUT}" \
  --output_dir "${FINAL_OUTPUT_DIR}"

echo "Done: ${FINAL_OUTPUT_DIR}"
