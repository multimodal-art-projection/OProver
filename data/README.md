# OProver Data Root

This directory is the default `OPROVER_DATA_ROOT` exported by
`scripts/oprover_env.sh`. Datasets, retrieval databases, and other inputs go
here. Override by setting `OPROVER_DATA_ROOT` in your shell before sourcing
the environment script.

Expected layout (created on demand):

```
data/
├── <dataset_name>/             # raw or parquet datasets
├── rl_data/                    # merged training shards + retrieval DBs
└── statement_proof_retrieved/  # retrieval-DB JSONL shards
```

This directory is empty in the published snapshot — populate it locally.
