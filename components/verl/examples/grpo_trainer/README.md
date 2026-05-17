# GRPO Trainer Examples

Supported OProver RL path:

- `prover_rl_new/oprover_32b.sh` — main RL launcher
- `prover_rl_new/run_commands_on_ray_cluster.py` — Ray node command helper
- `prover_lean4_server/run_local_lean4.sh` — Lean verifier server helper

Run directly:

```bash
source scripts/oprover_env.sh
bash components/verl/examples/grpo_trainer/prover_rl_new/oprover_32b.sh
```
