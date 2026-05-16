# Training data preprocessing

The training-data preprocessing scripts live next to the verl training stack so
they can share its environment and config conventions, but logically they are
part of OProver's data tooling.

## Where the scripts live

| Script | Path |
| --- | --- |
| Main preprocessor (JSONL → Parquet, multi-file merge) | [`components/verl/examples/data_preprocess/lean4.py`](../../verl/examples/data_preprocess/lean4.py) |
| Streaming variant for very large inputs | [`components/verl/examples/data_preprocess/lean4_streaming.py`](../../verl/examples/data_preprocess/lean4_streaming.py) |
| Retrieval database merger | [`components/verl/examples/data_preprocess/merge_retrieval_db.py`](../../verl/examples/data_preprocess/merge_retrieval_db.py) |
| Quick Parquet inspector | [`components/verl/examples/data_preprocess/read_parquet.py`](../../verl/examples/data_preprocess/read_parquet.py) |

## Documentation

- General overview: [`components/verl/examples/data_preprocess/README.md`](../../verl/examples/data_preprocess/README.md)
- Multi-file merge + retrieval workflow: [`components/verl/examples/data_preprocess/README_merge_data.md`](../../verl/examples/data_preprocess/README_merge_data.md)

## Typical workflow

```bash
source scripts/oprover_env.sh

# Merge JSONL training shards into one Parquet file
cd ${OPROVER_VERL_ROOT}/examples/data_preprocess
python3 lean4.py \
  --train_files /path/to/shard1.jsonl /path/to/shard2.jsonl \
  --local_save_dir ${OPROVER_DATA_ROOT}/rl_data/<run_name>

# Build the matching retrieval database
python3 merge_retrieval_db.py \
  --parquet_file ${OPROVER_DATA_ROOT}/rl_data/<run_name>/train.parquet \
  --retrieval_dir ${OPROVER_DATA_ROOT}/statement_proof_retrieved \
  --output_file ${OPROVER_DATA_ROOT}/rl_data/<run_name>/merged_retrieval_db.jsonl
```
