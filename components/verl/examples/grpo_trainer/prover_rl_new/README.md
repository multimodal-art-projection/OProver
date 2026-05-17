# Prover RL launchers

GSPO RL training driven by `recipe.dapo.main_dapo` over a Ray cluster, with the
Lean 4 verifier providing the reward signal and a RAG dataset providing
retrieved exemplars during rollout.

## Files

- **`run_ray_head_local.sh`** — start a single-node Ray head on the current
  machine. Use this for the first local run / smoke test (no multi-node
  bootstrap, no internal-IP assumption).
- **`oprover_8b.sh`** — RL launcher for the OProver-8B prover (1×8 GPU minimum).
  Default `NNODES=1`; pass `NNODES=N` (and start Ray workers on the other
  nodes yourself with `ray start --address=...`) for multi-node training.
- **`oprover_32b.sh`** — RL launcher for the OProver-32B prover.
  Defaults to `NNODES=8` because 32B + TP=8 + CP=2 needs at least 64 H100 GPUs.
  This is the configuration used for the paper.
- **`run_commands_on_ray_cluster.py`** — utility that broadcasts a shell
  command to every alive Ray node. Used internally by the launchers to start
  the Lean verifier on each node.

## Quickstart (8B, single 8-GPU node, smoke)

```bash
source scripts/oprover_env.sh

# 1. Start a local Ray head (picks up all visible GPUs).
bash components/verl/examples/grpo_trainer/prover_rl_new/run_ray_head_local.sh

# 2. Launch a 1-step smoke run.
NNODES=1 SMOKE=1 \
TRAIN_DATA=/path/to/rl_train.parquet \
VAL_DATA=/path/to/rl_test.parquet \
MODEL_PATH=/path/to/oprover-sft-8b \
RETRIEVAL_DB=/path/to/rag_library.jsonl \
bash components/verl/examples/grpo_trainer/prover_rl_new/oprover_8b.sh
```

`SMOKE=1` forces `EPOCH=1`, `ROLLOUT_N=1`, `MAX_REFINEMENT_ROUNDS=1`,
`TRAIN_BATCH_SIZE=8`, `TOTAL_STEPS=1`, `test_freq=0` — enough to verify
Ray + vLLM + Megatron + Lean verifier all wire up correctly without paying
for a real run.

## Quickstart (32B, paper configuration)

```bash
# Bring up Ray on 8 nodes (head + 7 workers) externally, e.g. via tmux dispatcher
# scripts equivalent to the legacy launch_tmux.sh. Then on the head node:
source scripts/oprover_env.sh
bash components/verl/examples/grpo_trainer/prover_rl_new/oprover_32b.sh
```

## Configuration

The launchers avoid cluster-specific absolute paths and fixed networking values
where possible. Override these environment variables for your cluster:

- **Data / model paths**: `TRAIN_DATA`, `VAL_DATA`, `MODEL_PATH`, `RETRIEVAL_DB`
- **Ray**: `IP_ADDRESS`, `IP_ROUTE_TARGET`, `RAY_PORT`, `RAY_ADDRESS`, `RAY_NAMESPACE`, `NNODES`
- **Lean verifier**: `LEAN_SERVER_HOST`, `LEAN_SERVER_PORTS`, `ADDITIONAL_LEAN_SERVERS`, `LEAN_REPLS_PER_SERVER`, `LEAN_DEFAULT_MAX_HEARTBEATS`, `LEAN4_REQUEST_MAX_HEARTBEATS`
- **Hardware topology**: `GPUS_PER_NODE`, `ACTOR_TP_SIZE`, `ACTOR_CP_SIZE`, `ROLLOUT_TP_SIZE`, `REF_TP_SIZE`, `REF_CP_SIZE`
- **Runtime env**: `TRAIN_LOGGERS`, `WANDB_MODE`, `WANDB_BASE_URL`, `WANDB_SILENT`, `RUNTIME_NCCL_SOCKET_IFNAME`, `RUNTIME_LD_LIBRARY_PATH`
- **Smoke knobs (8B launcher only)**: `SMOKE`, `SMOKE_TRAIN_BATCH_SIZE`, `SMOKE_TOTAL_STEPS`

## Single-node vs multi-node footprint

|              | 8B (default `oprover_8b.sh`) | 32B (`oprover_32b.sh`) |
| ---          | ---                              | ---                            |
| GPUs/node    | 8                                | 8                              |
| `ACTOR_TP`   | 8                                | 8                              |
| `ACTOR_CP`   | 1                                | 2                              |
| `ROLLOUT_TP` | 8                                | 8                              |
| Min nodes    | 1                                | 8                              |
| Offload      | ref only (param)                 | actor + ref (param/grad/opt)   |

The 8B launcher disables actor parameter/grad offload by default because the
model fits comfortably with TP=8 on a single 8-GPU node, so keeping the
parameters resident saves the constant H2D/D2H traffic. For deeper memory
pressure (longer sequences, more rollouts) set `ACTOR_PARAM_OFFLOAD=True`.
