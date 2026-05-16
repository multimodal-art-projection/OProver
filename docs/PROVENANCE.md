# Provenance

This document records how the OProver open-source snapshot was assembled, what
was vendored from upstream projects, and the cleanup principles applied before
publication.

## What this repository is

OProver is a research codebase, not a from-scratch open-source project. The
snapshot in this repository was assembled from three internal source trees and
two vendored upstream projects, then cleaned up so that:

- Every supported entrypoint is parameterized by `OPROVER_*` environment
  variables resolved from [`scripts/oprover_env.sh`](../scripts/oprover_env.sh).
- No private credentials, internal absolute paths, or org-specific
  infrastructure references remain in the runnable code or scripts.
- Each component is self-contained enough to run with public dependencies only.

## Components and their upstream sources

| Path | Upstream / origin | Role |
| --- | --- | --- |
| [`components/inference`](../components/inference) | OProver team | Proof inference, iterative feedback, online best-of-N, prompt assembly, job launchers. |
| [`components/verl`](../components/verl) | Fork of [verl](https://github.com/volcengine/verl) (`oprover` branch) | RL + SFT training stack, reward managers, RAG utilities, Lean4 reward score, data preprocessing. |
| [`components/kimina-lean-server`](../components/kimina-lean-server) | Fork of [kimina-lean-server](https://github.com/project-numina/kimina-lean-server) | Lean 4 verifier service used by inference and RL rollouts. |
| [`components/steptronoss/SteptronOSS`](../components/steptronoss/SteptronOSS) | Vendored from [stepfun-ai/SteptronOSS](https://github.com/stepfun-ai/SteptronOSS) at upstream HEAD (no embedded `.git`/`.github`). | Training framework that the CPT recipe imports. |
| [`components/steptronoss/cpt/qwen3_oprover_cpt.py`](../components/steptronoss/cpt) | OProver team, rewritten against the public SteptronOSS API. | OProver CPT experiment + lightweight tokenized-data adapter. |
| [`components/data_tools`](../components/data_tools) | OProver team | Offline dataset construction, pass@k analysis, post-processing. |

Original repositories were not modified during the snapshot.

## Cleanup applied to this snapshot

The following changes were made when preparing the public copy:

### Parameterized paths

- All Python and shell entrypoints use the `OPROVER_*` environment variables.
  No `/data/code/...`, `/madehua/...`, `/llm_reco/...`, `/mmu_mllm_hdd_2/...`,
  `/opt/tiger/...`, or `/mnt/jfs-math-reasoning/...` paths remain in runnable
  code. (Some of those tokens may appear in this document and in
  `scripts/audit_publication.py` because they are part of the cleanup checklist
  itself.)

### Secrets

- Inference, RL, and SFT chains no longer embed a Weights & Biases API key.
  Launchers either read `WANDB_API_KEY` from the environment or fall back to
  `WANDB_MODE=offline`.

### Removed dead/internal trees

- `legacy/` directories (`components/inference/legacy/`,
  `components/verl/legacy/`).
- Stale versioned siblings of live files
  (`infer/inference.py`, `infer/dataloader.py`, `utils/common_v1.py`, several
  experimental `infer/models/*` backends, `server_old/`, `tsts_old/`,
  `client_old.py`, `token_batch_utils_old.py`, `megatron_actor.py.bak`).
- Non-OProver verl recipes (`prime`, `retool`, `spin`, `r1`, `gspo`,
  `collabllm`, `entropy`, `genrm_remote`, `infigui-g1`, `langgraph_agent`,
  `minicpmo`, `one_step_off_policy`, `open_math_reasoning`, `sppo`, `deepeyes`,
  `char_count`, `dapo/food/`). Only `dapo/` remains because the OProver RL
  launcher uses it.
- Off-topic food-classification code under `components/verl/verl/inference/`,
  `verl/utils/reward_score/recognition.py`, and the related model_merger
  helpers.
- The `components/verl/rl/` shim, which was a five-line wrapper around the
  example launcher.
- verl CI infrastructure (`.github/`, `.readthedocs.yaml`,
  `.pre-commit-config.yaml`) and unrelated Docker/run scripts.

### Reorganized

- Offline inference / post-processing scripts moved from
  `components/inference/post_process/` into
  [`components/data_tools/post_process/`](../components/data_tools). Only the
  online `custom_post_processor.py` remains under inference.

### Excluded from the snapshot

- Original `.git` directories.
- Python caches, IDE caches, local lockfiles.
- Run logs, wandb outputs, plots, generated proof shards.
- `components/kimina-lean-server/repl*`, `.elan`, `mathlib4` build/dependency
  trees (regenerate per the Lean toolchain instructions).
- Private `.env` files.
- Heavy third-party trees from training (`flash-attention`, `apex`, etc.) —
  install per upstream instructions.

## Verifying the cleanup

A lightweight audit script ships with the repository:

```bash
python3 scripts/audit_publication.py
```

This walks a documented core file set and flags any reference to the legacy
internal paths or hardcoded `WANDB_API_KEY=...` assignments.

For a full sweep across the repository:

```bash
grep -rln '/madehua\|/data/code/inference\|/data/code/verl_prover\|/data/code/steptron\|/data/code/Oprover\|/llm_reco\|/mmu_mllm\|/opt/tiger\|/mnt/jfs-math-reasoning' \
  components/ scripts/ docs/ README.md \
  | grep -v 'components/steptronoss/SteptronOSS/'
```

The full sweep is expected to return only this document and
`scripts/audit_publication.py`, both of which intentionally reference the
legacy paths as part of the audit checklist. The vendored
`components/steptronoss/SteptronOSS/` tree is treated as upstream-controlled
and excluded.

## Licensing

OProver-team code is released under the [Apache License 2.0](../LICENSE).
Vendored upstream trees retain their original licenses; consult the individual
component directories and `components/*/LICENSE` files for details.
