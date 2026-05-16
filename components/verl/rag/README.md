# OProver RAG Retrieval

This directory contains the retrieval pipeline used before RL data conversion.
It builds per-query `rag` references that are later consumed by
`examples/data_preprocess/lean4.py` or `lean4_streaming.py`, and finally by
`verl/utils/dataset/rag_dataset.py` during training.

## Files

- `retrieve.sh`: end-to-end wrapper for optional query embedding, retrieval,
  multi-library merge, and final RAG-format conversion.
- `embed_formal_statement.py`: embeds query jsonl files with a vLLM embedding model.
- `retrieve_from_doc.py`: FAISS similarity retrieval from one embedded document library.
- `merge_retrieved.py`: merges retrieval outputs from multiple document libraries.
- `convert_rag_format.py`: converts `top_similar_documents` into compact `rag`
  and `rag_error_conditioned` fields.

## Usage

```bash
source scripts/oprover_env.sh

DOC_FILES="/path/to/doc_lib_a.jsonl:/path/to/doc_lib_b.jsonl" \
DATASET=my_rl_queries \
EMBEDDING_DIR=/path/to/my_rl_queries_embeddings \
FINAL_OUTPUT_DIR=/path/to/my_rl_queries_retrieved \
bash components/verl/rag/retrieve.sh
```

If query embeddings do not exist yet:

```bash
RUN_EMBED=1 \
INPUT_DIR=/path/to/query_jsonl \
MODEL_PATH=/path/to/Qwen3-Embedding-8B \
DOC_FILES="/path/to/doc_lib.jsonl" \
bash components/verl/rag/retrieve.sh
```

The default document-library path is only a placeholder under
`${OPROVER_DATA_ROOT}/oprover/rag_libraries/`; real runs should pass `DOC_FILES`.
