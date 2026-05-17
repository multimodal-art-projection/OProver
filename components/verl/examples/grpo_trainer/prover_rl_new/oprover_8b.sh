#!/bin/bash
# GSPO RL training script for OProver-8B (Megatron + Lean4 verifier + RAG, Ray cluster).
# Based on GSPO (Group Sequence Policy Optimization).
# Advantage: REINFORCE++ w/ Baseline (grpo_vectorized + decoupled).
# Loss: GSPO (sequence-level importance ratio + clipping).
# Aggregation: seq-mean-token-mean (GSPO paper default).
#
# Single-node usage (recommended for a first run / smoke test):
#   # 1. Start a local Ray head.
#   bash components/verl/examples/grpo_trainer/prover_rl_new/run_ray_head_local.sh
#   # 2. Launch training. NNODES=1 fits on a single 8xH100 box.
#   NNODES=1 SMOKE=1 bash components/verl/examples/grpo_trainer/prover_rl_new/oprover_8b.sh
#
# Multi-node usage:
#   # 1. Start head on rank-0, then start workers with
#   #    'ray start --address=<head_ip>:<port> --num-gpus=<n>' on each worker.
#   # 2. Launch training with NNODES=<total nodes>.
#
# Override-able env vars: NNODES, TRAIN_DATA, VAL_DATA, MODEL_PATH, RETRIEVAL_DB,
# ROLLOUT_N, LR, EPOCH, EXPERIMENT_NAME, SMOKE.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
source "${OPROVER_ROOT}/scripts/oprover_env.sh"
RAY_COMMAND_RUNNER="${OPROVER_VERL_ROOT}/examples/grpo_trainer/prover_rl_new/run_commands_on_ray_cluster.py"
LEAN4_SERVER_SCRIPT="${OPROVER_VERL_ROOT}/examples/grpo_trainer/prover_lean4_server/run_local_lean4.sh"

# ============================================
# Multi-node config parameters
# ============================================
NNODES=${NNODES:-1}
IP_ROUTE_TARGET=${IP_ROUTE_TARGET:-8.8.8.8}
IP_ADDRESS=${IP_ADDRESS:-$(ip route get "${IP_ROUTE_TARGET}" | grep -oP 'src \K\S+')} # Auto-detect Head IP
RAY_PORT=${RAY_PORT:-6380}
RAY_ADDRESS=${RAY_ADDRESS:-"${IP_ADDRESS}:${RAY_PORT}"}
RAY_NAMESPACE=${RAY_NAMESPACE:-lean4_verifier}

# ===== Config parameters =====
FEEDBACK_STRATEGY=${FEEDBACK_STRATEGY:-"per_rollout"}
MERGE_ROUNDS=${MERGE_ROUNDS:-"true"}  # whether to merge multi-round data for updates (true/false)
LR=${LR:-"2e-6"}
EPOCH=${EPOCH:-4}  # number of training epochs
MAX_REFINEMENT_ROUNDS=${MAX_REFINEMENT_ROUNDS:-4}
ROLLOUT_N=${ROLLOUT_N:-8}
LEAN_SERVER_HOST=${LEAN_SERVER_HOST:-"localhost"}
LEAN_SERVER_PORTS=${LEAN_SERVER_PORTS:-"8002"}
LEAN_REPLS_PER_SERVER=${LEAN_REPLS_PER_SERVER:-150}
LEAN_DEFAULT_MAX_HEARTBEATS=${LEAN_DEFAULT_MAX_HEARTBEATS:-4000000}
LEAN4_REQUEST_MAX_HEARTBEATS=${LEAN4_REQUEST_MAX_HEARTBEATS:-${LEAN_DEFAULT_MAX_HEARTBEATS}}

# Hardware / launcher defaults. The 8B model fits on a single 8-GPU node with TP=8, no CP.
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
ACTOR_TP_SIZE=${ACTOR_TP_SIZE:-8}
ACTOR_CP_SIZE=${ACTOR_CP_SIZE:-1}
ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-8}
REF_TP_SIZE=${REF_TP_SIZE:-8}
REF_CP_SIZE=${REF_CP_SIZE:-1}
TRAIN_LOGGERS=${TRAIN_LOGGERS:-'["console"]'}
WANDB_MODE=${WANDB_MODE:-offline}
WANDB_BASE_URL=${WANDB_BASE_URL:-"https://api.wandb.ai"}
WANDB_SILENT=${WANDB_SILENT:-false}
RUNTIME_NCCL_SOCKET_IFNAME=${RUNTIME_NCCL_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-"^lo,docker,virbr,vmnet,veth,kube,cali,flannel,cni,tun,tap"}}
RUNTIME_LD_LIBRARY_PATH=${RUNTIME_LD_LIBRARY_PATH:-${LD_LIBRARY_PATH:-"/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/usr/local/lib"}}

# --- Verifier cache scoping (IMPORTANT) ---
# Ray/worker processes can be reused across runs, which may keep an old global Lean4Verifier
# instance alive and silently ignore updated settings (e.g., max_heartbeats).
# Provide a per-run ID so the verifier is (re)initialized once per run deterministically.
VERIFIER_INSTANCE_ID=${VERIFIER_INSTANCE_ID:-"run_$(date +%Y%m%d_%H%M%S)_$RANDOM"}

experiment_name=${EXPERIMENT_NAME:-"oprover-8b-rl-default"}

# ============================================
# SMOKE mode — tiny config to verify the whole pipeline boots end-to-end.
# Activate with: SMOKE=1
# ============================================
if [ "${SMOKE:-0}" = "1" ]; then
    EPOCH=1
    ROLLOUT_N=1
    MAX_REFINEMENT_ROUNDS=1
    SMOKE_TRAIN_BATCH_SIZE=${SMOKE_TRAIN_BATCH_SIZE:-8}
    SMOKE_TOTAL_STEPS=${SMOKE_TOTAL_STEPS:-1}
    SMOKE_TEST_FREQ=${SMOKE_TEST_FREQ:-0}
    experiment_name="oprover-8b-rl-smoke"
    echo "[SMOKE] EPOCH=1, ROLLOUT_N=1, MAX_REFINEMENT_ROUNDS=1, train_batch_size=${SMOKE_TRAIN_BATCH_SIZE}, total_steps=${SMOKE_TOTAL_STEPS}, test_freq=${SMOKE_TEST_FREQ}"
fi

# ============================================
# Debug config
# ============================================
export LEAN4_VERBOSE=1
export PYTHONUNBUFFERED=1

# ============================================
# Dataset config
# ============================================
TRAIN_DATA=${TRAIN_DATA:-"${OPROVER_DATA_ROOT}/rl_data/lean4/train.parquet"}
VAL_DATA=${VAL_DATA:-"${OPROVER_DATA_ROOT}/rl_data/lean4/test.parquet"}
MODEL_PATH=${MODEL_PATH:-"${OPROVER_MODEL_ROOT}/prover/oprover-sft-8b/checkpoint"}
RETRIEVAL_DB=${RETRIEVAL_DB:-"${OPROVER_DATA_ROOT}/oprover/oprover-rag/library.jsonl"}

if [ ! -f "${TRAIN_DATA}" ]; then
    echo "TRAIN_DATA not found: ${TRAIN_DATA}" >&2
    echo "Pass TRAIN_DATA=<path> or populate OPROVER_DATA_ROOT/rl_data/lean4/train.parquet." >&2
    exit 1
fi

if [ ! -f "${VAL_DATA}" ]; then
    echo "VAL_DATA not found: ${VAL_DATA}" >&2
    exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
    echo "MODEL_PATH not found: ${MODEL_PATH}" >&2
    exit 1
fi

if [ ! -f "${RETRIEVAL_DB}" ]; then
    echo "Warning: RETRIEVAL_DB=${RETRIEVAL_DB} does not exist; if samples already have rag embedded, this warning can be ignored."
    RAG_RETRIEVAL_DB_ARG=""
else
    RAG_RETRIEVAL_DB_ARG="++data.rag_config.retrieval_db_path=${RETRIEVAL_DB}"
fi

oprover_source_env "${OPROVER_CUDA124_ENV_SCRIPT:-}" verlnew
trap 'cleanup_task_cache 2>/dev/null || true' EXIT INT TERM

echo "=== Goedel 32B RL Training (GSPO + REINFORCE++ Baseline) ==="
echo "Nodes: ${NNODES}, Ray: ${RAY_ADDRESS}"
echo ""

# --- Ray node IP retrieval logic (unchanged) ---
if echo "$LEAN_SERVER_HOST" | grep -q "localhost"; then
    echo "Retrieving Ray cluster node IPs..."
    RAY_NODE_IPS=$(python3 "${RAY_COMMAND_RUNNER}" "ip route get ${IP_ROUTE_TARGET}" --address "${RAY_ADDRESS}" 2>/dev/null | grep -oP 'src\s+\K[\d.]+' | sort -u | paste -sd, -)

    if [ -n "$RAY_NODE_IPS" ]; then
        LEAN_SERVER_HOST_ACTUAL="$RAY_NODE_IPS"
        NUM_GPU_SERVERS=$(echo "$RAY_NODE_IPS" | tr ',' '\n' | wc -l)
        if [ -n "${ADDITIONAL_LEAN_SERVERS:-}" ]; then
            LEAN_SERVER_HOST_ACTUAL="${LEAN_SERVER_HOST_ACTUAL},${ADDITIONAL_LEAN_SERVERS}"
            NUM_CPU_SERVERS=$(echo "$ADDITIONAL_LEAN_SERVERS" | tr ',' '\n' | wc -l)
            NUM_SERVERS=$((NUM_GPU_SERVERS + NUM_CPU_SERVERS))
        else
            NUM_SERVERS=$NUM_GPU_SERVERS
        fi
    else
        LEAN_SERVER_HOST_ACTUAL="localhost"
        NUM_SERVERS=1
    fi
    LEAN_MAX_WORKERS=$((NUM_SERVERS * LEAN_REPLS_PER_SERVER))
else
    LEAN_SERVER_HOST_ACTUAL="$LEAN_SERVER_HOST"
    NUM_SERVERS=$(echo "$LEAN_SERVER_HOST" | tr ',' '\n' | wc -l)
    LEAN_MAX_WORKERS=$((NUM_SERVERS * LEAN_REPLS_PER_SERVER))
fi

TOTAL_REPL_CAPACITY=$LEAN_MAX_WORKERS
# MAX_WORKERS_GLOBAL: total concurrent verification requests from the Driver node
# Set to 90% of total REPL capacity to fully utilize all machine compute
# Previous incorrect calculation: ((TOTAL / NNODES) * 0.8) caused 8x performance waste
MAX_WORKERS_GLOBAL=$(( (TOTAL_REPL_CAPACITY * 9) / 10 ))

# --- Verification concurrency headroom (client-side rate limiting) ---
# Notes:
# - Does not reduce the number of Lean4 servers or REPLs (LEAN_REPLS_PER_SERVER still determines server capacity)
# - Only limits "max concurrent verification requests per training node" to avoid timeouts from full-load jitter
# Can be overridden via env var: MAX_WORKERS_GLOBAL_CAP=800, etc.
MAX_WORKERS_GLOBAL_CAP=${MAX_WORKERS_GLOBAL_CAP:-800}
if [ "${MAX_WORKERS_GLOBAL}" -gt "${MAX_WORKERS_GLOBAL_CAP}" ]; then
    MAX_WORKERS_GLOBAL=${MAX_WORKERS_GLOBAL_CAP}
fi

# --- Start Lean4 Server (unchanged) ---
if echo "$LEAN_SERVER_HOST" | grep -q "localhost"; then
    echo "Starting Lean4 servers on all Ray nodes..."
    python3 "${RAY_COMMAND_RUNNER}" \
        "PORT=${LEAN_SERVER_PORTS} MAX_REPLS=${LEAN_REPLS_PER_SERVER} DEFAULT_MAX_HEARTBEATS=${LEAN_DEFAULT_MAX_HEARTBEATS} bash ${LEAN4_SERVER_SCRIPT}" \
        --address "${RAY_ADDRESS}"
fi

# --- Proxy settings ---
export no_proxy="*"
export NO_PROXY="*"
export http_proxy=""
export https_proxy=""
export HTTP_PROXY=""
export HTTPS_PROXY=""

cd "${OPROVER_VERL_ROOT}"
oprover_source_env "${OPROVER_CUDA124_ENV_SCRIPT:-}" verlnew

# ============================================
# Local environment variables (Head node)
# ============================================
export NCCL_DEBUG=WARN
export NCCL_SOCKET_FAMILY=AF_INET  # [Critical] Force head node to also use IPv4
export NCCL_IB_PCI_RELAXED_ORDERING=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
# Leave this variable unset so the Python script fills it in
unset NCCL_SOCKET_IFNAME

# Create work directories
mkdir -p "${OPROVER_OUTPUT_ROOT}/wandb_logs"
mkdir -p "${OPROVER_CACHE_ROOT}/wandb_cache"
mkdir -p "${OPROVER_CACHE_ROOT}/ray_tasks"

export WANDB_MODE
export WANDB_BASE_URL
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_DIR="${OPROVER_OUTPUT_ROOT}/wandb_logs"
export WANDB_CACHE_DIR="${OPROVER_CACHE_ROOT}/wandb_cache"
export WANDB_SILENT

ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-False}
ACTOR_GRAD_OFFLOAD=${ACTOR_GRAD_OFFLOAD:-False}
ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-True}
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-True}

# Compute batch sizes and training steps
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((32 * NNODES))}
if [ "${SMOKE:-0}" = "1" ]; then
    TRAIN_BATCH_SIZE=${SMOKE_TRAIN_BATCH_SIZE}
fi
# GEN_BATCH_SIZE must be a multiple of NNODES; round up.
RAW_GEN_BATCH=$(python3 -c "print(int(${TRAIN_BATCH_SIZE} * 1.4))")
GEN_BATCH_SIZE=$(( (RAW_GEN_BATCH + NNODES - 1) / NNODES * NNODES ))
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}
CHUNK_SIZE_PROMPTS=${CHUNK_SIZE_PROMPTS:-$GEN_BATCH_SIZE}
# Dynamically fetch dataset size to avoid hardcoding total_training_steps mismatches
DATASET_SIZE=$(python3 -c "import pyarrow.parquet as pq; print(pq.read_metadata('${TRAIN_DATA}').num_rows)")
echo "  - Dataset size: ${DATASET_SIZE}"
STEPS_PER_EPOCH=$((DATASET_SIZE / TRAIN_BATCH_SIZE))
TOTAL_STEPS=$((STEPS_PER_EPOCH * EPOCH))
if [ "${SMOKE:-0}" = "1" ]; then
    TOTAL_STEPS=${SMOKE_TOTAL_STEPS}
fi
# Hydra/OmegaConf CLI expects server_port as int or python-list-like string (e.g. [8002,8003]).
# Keep LEAN_SERVER_PORTS as "8002" or "8002,8003" and normalize to a parseable representation.
if echo "${LEAN_SERVER_PORTS}" | grep -q ","; then
    LEAN_SERVER_PORTS_ARG="[${LEAN_SERVER_PORTS}]"
else
    LEAN_SERVER_PORTS_ARG="${LEAN_SERVER_PORTS}"
fi
# --- Lean4 verification knobs ---
# request_timeout: per-Lean4 compile/verify server-side timeout (larger = fewer timeouts, but slower verification)
# batch_timeout_buffer: batch hard deadline extra buffer (see Lean4Verifier._verify_batch_async)
LEAN4_REQUEST_TIMEOUT=${LEAN4_REQUEST_TIMEOUT:-120}
LEAN4_BATCH_TIMEOUT_BUFFER=${LEAN4_BATCH_TIMEOUT_BUFFER:-400}

echo "Starting training process..."
echo "  - Training batch size: ${TRAIN_BATCH_SIZE}"
echo "  - Chunk size: ${CHUNK_SIZE_PROMPTS}"
echo ""

# Clear system-level GID interference
unset NCCL_IB_GID_INDEX

# ============================================
# Launch command
# ============================================
# Note: ray_kwargs includes extensive network repair parameters
# [Algorithm] GSPO (Group Sequence Policy Optimization) - sequence-level importance ratio + clipping
# [Advantage] REINFORCE++ w/ Baseline (grpo_vectorized + decoupled normalization)
# [Aggregation] seq-mean-token-mean (GSPO paper default, can switch to token-mean for comparison)
python3 -m recipe.dapo.main_dapo \
    --config-path="${OPROVER_VERL_ROOT}/recipe/dapo/config" \
    --config-name='dapo_megatron_trainer.yaml' \
    algorithm.adv_estimator=grpo_vectorized \
    ++algorithm.adv_norm_mode=decoupled \
    ++algorithm.norm_adv_by_std_in_grpo=True \
    ++algorithm.rollout_is=True \
    ++actor_rollout_ref.rollout.calculate_log_probs=True \
    ++algorithm.rollout_is_threshold=4.0 \
    ++algorithm.rollout_is_threshold_lower=0.25 \
    ++algorithm.rollout_is_mode=truncate \
    ++algorithm.rollout_is_level=token \
    ++algorithm.filter_groups.enable=True \
    ++algorithm.filter_groups.metric=lean4_success_rate \
    ++algorithm.filter_groups.max_num_gen_batches=10 \
    actor_rollout_ref.actor.megatron.dtype=bfloat16 \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.ref.megatron.dtype=bfloat16 \
    actor_rollout_ref.ref.megatron.use_mbridge=True \
    ++actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
    actor_rollout_ref.actor.clip_ratio=0.0004 \
    actor_rollout_ref.actor.clip_ratio_low=0.0003 \
    actor_rollout_ref.actor.clip_ratio_high=0.0004 \
    +algorithm.enable_per_prompt_refinement=true \
    +algorithm.max_refinement_rounds=${MAX_REFINEMENT_ROUNDS} \
    +algorithm.exemplar_strategy=error_count \
    +algorithm.max_exemplars_per_prompt=1 \
    +algorithm.feedback_strategy=${FEEDBACK_STRATEGY} \
    +algorithm.merge_rounds_for_update=${MERGE_ROUNDS} \
    ++actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    ++data.gen_batch_size=${GEN_BATCH_SIZE} \
    data.max_prompt_length=14000 \
    data.truncation=middle \
    data.max_response_length=24000 \
    data.reward_fn_key=data_source \
    data.prompt_key=prompt \
    data.shuffle=True \
    +data.seed=42 \
    data.return_full_prompt=True \
    data.custom_cls.path=pkg://verl.utils.dataset.rag_dataset \
    data.custom_cls.name=RAGDataset \
    ++data.rag_config.enable=true \
    ++data.rag_config.top_k=2 \
    ++data.rag_config.min_similarity=0.3 \
    ${RAG_RETRIEVAL_DB_ARG} \
    custom_reward_function.path="${OPROVER_VERL_ROOT}/verl/utils/reward_score/lean4_verifier.py" \
    custom_reward_function.name=compute_score \
    +custom_reward_function.reward_kwargs.server_port=${LEAN_SERVER_PORTS_ARG} \
    "+custom_reward_function.reward_kwargs.server_host=[${LEAN_SERVER_HOST_ACTUAL}]" \
    +custom_reward_function.reward_kwargs.request_timeout=${LEAN4_REQUEST_TIMEOUT} \
    +custom_reward_function.reward_kwargs.batch_timeout_buffer=${LEAN4_BATCH_TIMEOUT_BUFFER} \
    +custom_reward_function.reward_kwargs.require_real_proof=true \
    +custom_reward_function.reward_kwargs.reconstruct_proof=true \
    +custom_reward_function.reward_kwargs.max_retries=1 \
    +custom_reward_function.reward_kwargs.max_workers=${MAX_WORKERS_GLOBAL} \
    +custom_reward_function.reward_kwargs.use_async=True \
    +custom_reward_function.reward_kwargs.verbose=False \
    +custom_reward_function.reward_kwargs.filter_invalid_samples=True \
    +custom_reward_function.reward_kwargs.enable_format_reward=true \
    +custom_reward_function.reward_kwargs.format_correct_score=0.2 \
    +custom_reward_function.reward_kwargs.format_reward_method=strict \
    +custom_reward_function.reward_kwargs.chunk_size_prompts=${CHUNK_SIZE_PROMPTS} \
    +custom_reward_function.reward_kwargs.lean4_success_score=0.8 \
    +custom_reward_function.reward_kwargs.max_heartbeats=${LEAN4_REQUEST_MAX_HEARTBEATS} \
    +custom_reward_function.reward_kwargs.verifier_instance_id=${VERIFIER_INSTANCE_ID} \
    +lean4_server_port=${LEAN_SERVER_PORTS_ARG} \
    reward_model.reward_manager=batch \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.optim.clip_grad=1000 \
    actor_rollout_ref.actor.optim.min_lr=${LR} \
    actor_rollout_ref.actor.optim.lr_warmup_init=${LR} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.optim.lr_decay_style=constant \
    actor_rollout_ref.actor.optim.total_training_steps=${TOTAL_STEPS} \
    critic.optim.total_training_steps=${TOTAL_STEPS} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${ACTOR_TP_SIZE} \
    actor_rollout_ref.actor.megatron.context_parallel_size=${ACTOR_CP_SIZE} \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.sequence_parallel=True \
    ++actor_rollout_ref.ref.megatron.override_transformer_config.sequence_parallel=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=40000 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.shuffle=True \
    actor_rollout_ref.actor.data_loader_seed=42 \
    actor_rollout_ref.actor.megatron.param_offload=${ACTOR_PARAM_OFFLOAD} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD} \
    actor_rollout_ref.actor.megatron.grad_offload=${ACTOR_GRAD_OFFLOAD} \
    ++actor_rollout_ref.actor.checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
    ++actor_rollout_ref.ref.megatron.override_transformer_config.persist_layer_norm=False \
    ++actor_rollout_ref.ref.megatron.override_transformer_config.attention_backend=flash \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm=False \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=36 \
    ++actor_rollout_ref.model.override_config.model_config.attention_dropout=0.0 \
    ++actor_rollout_ref.model.override_config.model_config.hidden_dropout=0.0 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP_SIZE} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=40000 \
    actor_rollout_ref.rollout.max_model_len=40000 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=0.999 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=40000 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.max_num_seqs=512 \
    +actor_rollout_ref.rollout.enable_interruption=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=40000 \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${REF_TP_SIZE} \
    actor_rollout_ref.ref.megatron.context_parallel_size=${REF_CP_SIZE} \
    actor_rollout_ref.ref.megatron.param_offload=${REF_PARAM_OFFLOAD} \
    actor_rollout_ref.ref.megatron.optimizer_offload=True \
    actor_rollout_ref.nccl_timeout=1200 \
    algorithm.use_kl_in_reward=False \
    ++critic.megatron.override_transformer_config.attention_backend=flash \
    ++reward_model.megatron.override_transformer_config.attention_backend=flash \
    trainer.project_name='oprover_rl' \
    trainer.experiment_name=${experiment_name} \
    trainer.n_gpus_per_node=${GPUS_PER_NODE} \
    trainer.nnodes=${NNODES} \
    trainer.total_epochs=${EPOCH} \
    trainer.total_training_steps=${TOTAL_STEPS} \
    trainer.save_freq=2 \
    trainer.default_local_dir="${OPROVER_OUTPUT_ROOT}/rl_model/${experiment_name}" \
    trainer.test_freq=${SMOKE_TEST_FREQ:-999999999} \
    trainer.val_before_train=False \
    trainer.logger=${TRAIN_LOGGERS} \
    +ray_kwargs.ray_init.address=${RAY_ADDRESS} \
    +ray_kwargs.ray_init.namespace=${RAY_NAMESPACE} \
    +ray_kwargs.ray_init.ignore_reinit_error=true \
    "+ray_kwargs.ray_init.runtime_env.env_vars.TMPDIR=${OPROVER_CACHE_ROOT}/ray_tasks" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.TEMP=${OPROVER_CACHE_ROOT}/ray_tasks" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.TMP=${OPROVER_CACHE_ROOT}/ray_tasks" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONUSERBASE=${OPROVER_CACHE_ROOT}/python_userbase" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_MODE=\"${WANDB_MODE}\"" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_BASE_URL=\"${WANDB_BASE_URL}\"" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_API_KEY=\"${WANDB_API_KEY:-}\"" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR=${OPROVER_OUTPUT_ROOT}/wandb_logs" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_CACHE_DIR=${OPROVER_CACHE_ROOT}/wandb_cache" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_SILENT=\"${WANDB_SILENT}\"" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_CACHE_DIR=${OPROVER_CACHE_ROOT}/triton" \
    '+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ATTENTION_BACKEND="FLASH_ATTN"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_TORCH_COMPILE_DIR="'"$VLLM_TORCH_COMPILE_DIR"'"' \
    "+ray_kwargs.ray_init.runtime_env.env_vars.XDG_CACHE_HOME=${OPROVER_CACHE_ROOT}" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=${CUDA_HOME:-}" \
    '+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONUNBUFFERED="1"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.CUDA_DEVICE_MAX_CONNECTIONS="1"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NVTE_ALLOW_NONDETERMINISTIC_ALGO="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.CUBLAS_WORKSPACE_CONFIG=":4096:8"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512"' \
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${OPROVER_VERL_ROOT}" \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG="WARN"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG_SUBSYS="INIT,NET"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NET_GDR_LEVEL="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_QPS_PER_CONNECTION="1"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_RETRY_CNT="7"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_TIMEOUT="23"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_ASYNC_ERROR_HANDLING="1"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SOCKET_FAMILY="AF_INET"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_PCI_RELAXED_ORDERING="0"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHARP_DISABLE="1"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_COLLNET_ENABLE="0"' \
    "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SOCKET_IFNAME=${RUNTIME_NCCL_SOCKET_IFNAME}" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH=${RUNTIME_LD_LIBRARY_PATH}" \
    '+ray_kwargs.ray_init.runtime_env.env_vars.no_proxy="*"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.NO_PROXY="*"' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.http_proxy=""' \
    '+ray_kwargs.ray_init.runtime_env.env_vars.https_proxy=""'

TRAIN_EXIT_CODE=${PIPESTATUS[0]}

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "✓ Training complete!"
else
    echo "❌ Training failed (exit code: $TRAIN_EXIT_CODE)"
fi

if [ -n "$TMPDIR" ] && [ -d "$TMPDIR" ]; then
    rm -rf "$TMPDIR"
fi

exit $TRAIN_EXIT_CODE
