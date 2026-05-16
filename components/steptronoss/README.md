# OProver SteptronOSS CPT

This component bundles the public OProver continued-pretraining (CPT) recipe
together with a vendored copy of the [SteptronOSS](https://github.com/stepfun-ai/SteptronOSS)
training framework it runs on.

## Layout

```text
components/steptronoss/
  SteptronOSS/        # vendored upstream (read-only mirror, no embedded .git)
    steptronoss/      # the python package the experiment imports
    playground/       # upstream reference configs (qwen3_8b.py, step3p5_flash.py, ...)
    tools/, tests/, docs/, pyproject.toml, uv.lock, ...
  cpt/
    qwen3_oprover_cpt.py   # OProver experiment, imports `steptronoss.*`
  README.md
```

The OProver experiment file is kept outside `SteptronOSS/` to keep the vendored
tree clean — refreshing the upstream copy is just `rm -rf SteptronOSS && git
clone --depth 1 ...`.

## Data Format

`qwen3_oprover_cpt.py` accepts three sample shapes per JSON/JSONL row:

- `tokens`: list of token ids (preferred for tokenized shards)
- `input_ids`: list of token ids (aliased to `tokens`)
- `text`: raw text — tokenized on-the-fly with the configured HF tokenizer

A directory of `compiled_dataset.pkl` (SteptronOSS `CompiledDataset`) is also
accepted directly. Optional per-token loss masks come from `loss_mask` or
`loss_masks`; absent masks default to training every next-token label.

## Setup

```bash
# 1. install SteptronOSS deps (uv-managed)
cd components/steptronoss/SteptronOSS
uv sync
# the experiment uses the same env

# 2. (optional) Redis is required for SteptronOSS distributed rendezvous
apt install -y redis-server
```

## Run

```bash
# from repo root
source scripts/oprover_env.sh
cd components/steptronoss/SteptronOSS

uv run torchrun ../cpt/qwen3_oprover_cpt.py \
  data_cfg.data_root=${OPROVER_DATA_ROOT}/oprover/tokenized \
  tokenizer_cfg.tokenizer_path=${OPROVER_MODEL_ROOT}/Qwen3-8B-Base \
  checkpoint_cfg.save_dir=${OPROVER_OUTPUT_ROOT}/oprover-cpt
```

Without `uv`, set `PYTHONPATH=components/steptronoss/SteptronOSS:$PYTHONPATH`
and call `torchrun` directly.

The default recipe mirrors the internal OProver CPT mixture:

- fixed datasets: 30% total, each used for one epoch
- ratio datasets: 70% total, scaled to the configured per-dataset ratios

Override `data_cfg.fixed_datasets` and `data_cfg.ratio_datasets` from
configurize arguments if your public data layout differs from the defaults.

## Environment variables

Resolved by `scripts/oprover_env.sh`:

- `OPROVER_DATA_ROOT` — input shards (defaults to `<repo>/data`)
- `OPROVER_MODEL_ROOT` — tokenizer / base model checkpoints (defaults to `<repo>/models`)
- `OPROVER_OUTPUT_ROOT` — training outputs (defaults to `<repo>/outputs`)
- `OPROVER_QWEN3_TOKENIZER` — overrides the default tokenizer path inside the script
- `OPROVER_CPT_REPLICA`, `OPROVER_CPT_GPUS_PER_NODE` — torchrun resource sizing
- `MEGATRON_STEPCCL_BUFSIZE_MB` — StepCCL communication buffer size
