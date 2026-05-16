# Recipe

This directory hosts verl trainer recipes used by OProver.

- `dapo/` — DAPO / GSPO trainer entry and configs. The OProver RL entry
  (`components/verl/examples/grpo_trainer/prover_rl_new/round2_32b_gspo_415.sh`)
  uses `dapo/main_dapo.py` and `dapo/config/`.

Upstream verl ships many additional recipes (PRIME, RETOOL, SPIN, R1, GSPO,
collabllm, open_math_reasoning, …) — they are not used by OProver and were
removed from this snapshot. To get them, install upstream verl directly:
<https://github.com/volcengine/verl>.
