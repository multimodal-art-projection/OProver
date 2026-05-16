# Prover RL New

Supported launcher:

- `round2_32b_gspo_415.sh`

Run directly:

```bash
source scripts/oprover_env.sh
bash components/verl/examples/grpo_trainer/prover_rl_new/round2_32b_gspo_415.sh
```

## Configuration

The launcher avoids cluster-specific absolute paths and fixed networking values where possible. Override these environment variables for your cluster:

- Data/model paths: `TRAIN_DATA`, `VAL_DATA`, `MODEL_PATH`, `RETRIEVAL_DB`
- Ray: `IP_ADDRESS`, `IP_ROUTE_TARGET`, `RAY_PORT`, `RAY_ADDRESS`, `RAY_NAMESPACE`, `NNODES`
- Lean verifier: `LEAN_SERVER_HOST`, `LEAN_SERVER_PORTS`, `ADDITIONAL_LEAN_SERVERS`, `LEAN_REPLS_PER_SERVER`, `LEAN_DEFAULT_MAX_HEARTBEATS`, `LEAN4_REQUEST_MAX_HEARTBEATS`
- Hardware topology: `GPUS_PER_NODE`, `ACTOR_TP_SIZE`, `ACTOR_CP_SIZE`, `ROLLOUT_TP_SIZE`, `REF_TP_SIZE`, `REF_CP_SIZE`
- Runtime env: `TRAIN_LOGGERS`, `WANDB_MODE`, `WANDB_BASE_URL`, `WANDB_SILENT`, `RUNTIME_NCCL_SOCKET_IFNAME`, `RUNTIME_LD_LIBRARY_PATH`
