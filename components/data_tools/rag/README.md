# Retrieval-augmented generation (RAG)

OProver retrieves top-`k` compiler-verified proofs from a retrieval memory and
feeds them into the prover prompt as context. The scripts that build, embed,
and query that memory live with the verl training stack so they share its
environment, but they are documented here for discoverability.

## Where the scripts live

| Script | Path |
| --- | --- |
| Convert raw proof JSONL into the RAG input format | [`components/verl/rag/convert_rag_format.py`](../../verl/rag/convert_rag_format.py) |
| Embed formal statements (for nearest-neighbour search) | [`components/verl/rag/embed_formal_statement.py`](../../verl/rag/embed_formal_statement.py) |
| Retrieve top-`k` proofs for a target statement | [`components/verl/rag/retrieve_from_doc.py`](../../verl/rag/retrieve_from_doc.py) |
| Merge multiple retrieval shards | [`components/verl/rag/merge_retrieved.py`](../../verl/rag/merge_retrieved.py) |
| One-shot retrieval driver | [`components/verl/rag/retrieve.sh`](../../verl/rag/retrieve.sh) |

## Documentation

- General overview and configuration: [`components/verl/rag/README.md`](../../verl/rag/README.md)

## Typical workflow

```bash
source scripts/oprover_env.sh

# 1. Convert verified-proof shards into the RAG input format
python3 ${OPROVER_VERL_ROOT}/rag/convert_rag_format.py \
  --input  ${OPROVER_DATA_ROOT}/oprover/generated_data/<run>/verified_proofs.jsonl \
  --output ${OPROVER_DATA_ROOT}/rag_inputs/<run>.jsonl

# 2. Embed formal statements
python3 ${OPROVER_VERL_ROOT}/rag/embed_formal_statement.py \
  --input  ${OPROVER_DATA_ROOT}/rag_inputs/<run>.jsonl \
  --output ${OPROVER_DATA_ROOT}/rag_db/<run>_embeddings

# 3. Retrieve top-k for evaluation targets
bash ${OPROVER_VERL_ROOT}/rag/retrieve.sh
```

The output of step 3 is the retrieval database consumed by the inference
launcher and the RL trainer; combine it with the training Parquet via
[`components/data_tools/preprocess/README.md`](../preprocess/README.md).
