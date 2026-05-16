# Data Tools

Offline data utilities for the OProver pipeline. Some scripts live here
directly; others ship with the verl training stack so they can share its
environment and config conventions — this directory documents both so you can
find everything from one place.

## What's here

```text
data_tools/
├── pass_at_k_by_part.py    # Aggregate Pass@k from sharded refinement outputs
├── preprocess/             # → guide: training-data preprocessing (lives in verl/examples/data_preprocess/)
└── rag/                    # → guide: retrieval database construction (lives in verl/rag/)
```

| What you want to do | Where |
| --- | --- |
| Compute Pass@k from refinement outputs | `pass_at_k_by_part.py` (here) |
| Build training Parquet from JSONL shards | [`preprocess/README.md`](preprocess/README.md) → `components/verl/examples/data_preprocess/` |
| Build / merge the retrieval database | [`rag/README.md`](rag/README.md) → `components/verl/rag/` |
| Online best-of-N during inference | [`components/inference/post_process/custom_post_processor.py`](../inference/post_process/custom_post_processor.py) |

## Pass@k usage

```bash
python3 components/data_tools/pass_at_k_by_part.py \
    --results_dir ${OPROVER_OUTPUT_ROOT}/generated_data/<dataset>/<model>_results \
    --k_list 1,4,8,16,32 \
    --max_round 4
```

See `pass_at_k_by_part.py --help` for the full argument list.

## Why preprocessing and RAG live with verl

The training-data preprocessing and RAG scripts depend on the verl runtime
(its tokenizer integration, its data-loader contract, and the same Parquet
schema the trainer consumes). Keeping them physically next to the trainer
avoids a circular dependency at install time. The signposts under
[`preprocess/`](preprocess/README.md) and [`rag/`](rag/README.md) point at the
exact files, so you don't need to remember which directory each script lives
in.

None of these scripts is required to run the online inference launcher.
