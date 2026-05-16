# Inference Component

Core online inference path:

1. `run_tp_feedback.sh` starts the verifier service and calls `run_tp_feedback.py` with the chosen model, dataset, prompt config, and shard range.
2. `run_tp_feedback.py` runs `infer/infer.py` for each refinement round, then validates outputs with `components/kimina-lean-server/server/proof/lean_proof_v2.py`.
3. `infer/`, `config/`, `utils/`, and `post_process/custom_post_processor.py` provide model backends, prompt templates, IO helpers, and the online BoN post-processor.

Offline dataset construction, prompt augmentation, pass@k analysis, and result-conversion scripts from the old `post_process/` directory live in `components/data_tools/post_process/`.
