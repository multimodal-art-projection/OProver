# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import logging
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pprint import pprint
from typing import Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

# Configure logger for this module
logger = logging.getLogger(__name__)

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.mismatch_helper import compute_rollout_importance_weights
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.utils.token_batch_utils import (
    add_exemplar_feedback_to_batch,
    extract_responses_from_output,
    rebuild_batch_from_responses,
    create_batch_from_prompts
)
from verl.utils.reward_manager import compute_rewards_with_refinement
from verl.utils.reward_score.lean4_verifier import Lean4Verifier
from verl.utils.feedback import FeedbackManager


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        """Create Ray resource pools for distributed training.

        Initializes resource pools based on the resource pool specification,
        with each pool managing GPU resources across multiple nodes.
        For FSDP backend, uses max_colocate_count=1 to merge WorkerGroups.
        For Megatron backend, uses max_colocate_count>1 for different models.
        """
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray._private.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
            "norm_adv_by_std_in_grpo": norm_adv_by_std_in_grpo,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]
        # Pass global_steps for dynamic scheduling (e.g., PKPO k annealing)
        adv_kwargs["global_steps"] = data.meta_info.get("global_steps", 0)

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.role_worker_mapping)
        self.use_rm = need_reward_model(self.role_worker_mapping)
        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)
        
        # Initialize verifier instance for per-prompt refinement (reused across steps)
        # This allows session and REPL instances to persist across training steps
        self._lean4_verifier = None

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files, self.config.data, self.tokenizer, self.processor
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files, self.config.data, self.tokenizer, self.processor
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = reward_extra_infos_dict.copy()
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_dict.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_model_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_model_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        if self.async_rollout_mode:
            gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            if hasattr(self.tokenizer, 'batch_decode'):
                input_texts = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
            else:
                input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            if hasattr(self.tokenizer, 'batch_decode'):
                output_texts = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            else:
                output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # evaluate using reward_function
            if self.val_reward_fn is None:
                raise ValueError("val_reward_fn must be provided for validation.")
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            print(f"len reward_extra_infos_dict['reward']: {len(reward_extra_infos_dict['reward'])}")
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)
                    print(f"len reward_extra_infos_dict['{key}']: {len(reward_extra_infos_dict[key])}")

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cfg = omega_conf_to_dataclass(self.config.critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        self.rm_wg = None
        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            from verl.experimental.agent_loop import AgentLoopManager

            self.async_rollout_mode = True
            self.async_rollout_manager = AgentLoopManager(
                config=self.config, worker_group=self.actor_rollout_wg, rm_wg=self.rm_wg
            )

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)
            if self.use_rm:
                self.rm_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm:
                self.rm_wg.stop_profile()

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def compute_rollout_importance_weights_and_add_to_batch(self, batch: DataProto) -> tuple[DataProto, dict]:
        """Compute rollout importance sampling weights and mismatch metrics, conditionally add weights to batch.

        This method computes IS weights to correct for distribution mismatch between
        rollout policy and training policy. It always computes metrics when enabled, but
        only adds weights to batch if algorithm.rollout_is is True.

        Args:
            batch: DataProto containing old_log_probs, rollout_log_probs, response_mask

        Returns:
            Tuple of (updated_batch, metrics) where:
                - updated_batch: Batch with rollout_is_weights added (if rollout_is=True)
                - metrics: Dictionary of IS and mismatch metrics (all with mismatch/ prefix)
        """
        # Compute rollout IS weights if enabled and data is available
        # rollout_is_threshold is the main on/off switch
        if self.config.algorithm.rollout_is_threshold is not None and "rollout_log_probs" in batch.batch:
            rollout_is_weights, rollout_is_metrics = compute_rollout_importance_weights(
                old_log_prob=batch.batch["old_log_probs"],
                rollout_log_prob=batch.batch["rollout_log_probs"],
                response_mask=batch.batch["response_mask"],
                rollout_is_level=self.config.algorithm.rollout_is_level,
                rollout_is_mode=self.config.algorithm.rollout_is_mode,
                rollout_is_threshold=self.config.algorithm.rollout_is_threshold,
                rollout_is_threshold_lower=self.config.algorithm.rollout_is_threshold_lower,
                rollout_is_veto_threshold=self.config.algorithm.rollout_is_veto_threshold,
            )

            # Control: Should we apply weights to policy loss?
            # True = add weights to batch (actor will apply them)
            # False = don't add weights (metrics only, no loss modification)
            apply_weights = self.config.algorithm.get("rollout_is", False)

            if apply_weights:
                # Add IS weights to batch for distribution to workers
                batch = batch.union(rollout_is_weights)

            return batch, rollout_is_metrics

        # Return unchanged batch and empty metrics if IS is disabled
        return batch, {}


    def _train_step_with_refinement(
        self,
        batch: DataProto,
        metrics: dict,
        timing_raw: dict
    ):
        """
        Training step using per-prompt exemplar refinement.

        Each prompt independently selects an exemplar; the model is updated independently per round.

        This function has been simplified; core logic is delegated to the
        exemplar_reward_manager and token_batch_utils modules.

        Key: each round will fully compute metrics (including data metrics),
        so the outer layer does not need to recompute.

        Args:
            batch: Original batch (batch_size prompts)
            metrics: Metrics dict (will be updated)
            timing_raw: Timing dict (will be updated)
        """
        # Wrap the entire training step with marked_timer (required; outer loop needs timing_raw["step"])
        with marked_timer("step", timing_raw):
            self._train_step_with_refinement_impl(batch, metrics, timing_raw)
    
    def _write_first_batch_debug_info(
        self,
        debug_file,
        round_idx: int,
        total_rounds: int,
        batch_size: int,
        n_rollouts: int,
        round_prompt_token_ids: list,
        round_exemplar_ids: list,
        round_responses: list,
        round_response_ids: list,
        round_verify_results: list,
        round_rewards: list,
        actual_prompts_for_debug: dict,
        all_prompts_data: list,
        info: dict
    ):
        """
        Write detailed debug info for the first batch to a file.

        Args:
            debug_file: Open debug file handle
            round_idx: Current round index
            total_rounds: Total number of rounds
            batch_size: Batch size (number of prompts)
            n_rollouts: Rollout count per prompt
            round_prompt_token_ids: Prompt token IDs for this round
            round_exemplar_ids: Exemplar token IDs for this round
            round_responses: Response text lists for this round
            round_response_ids: Response token IDs for this round
            round_verify_results: Verification results for this round
            round_rewards: Rewards for this round
            actual_prompts_for_debug: Actual prompts sent to the model (for debug)
            all_prompts_data: Prompts data for all rounds
            info: Dict containing statistics
        """
        debug_file.write(f"\n{'='*80}\n")
        debug_file.write(f"[DEBUG FIRST BATCH] ROUND {round_idx + 1} DETAILS:\n")
        debug_file.write(f"{'='*80}\n")
        
        # Log each prompt's full rollout information
        for prompt_idx in range(batch_size):
            debug_file.write(f"\n{'#'*80}\n")
            debug_file.write(f"### PROMPT {prompt_idx} - ALL ROLLOUTS ###\n")
            debug_file.write(f"{'#'*80}\n")
            
            # Show the current prompt (including exemplar if present)
            first_sample_idx = prompt_idx * n_rollouts
            debug_file.write(f"\n[CURRENT PROMPT for Prompt {prompt_idx}]:\n")
            
            # Show the actual prompt used for rollout (result from add_exemplar_feedback_to_batch)
            if round_idx in actual_prompts_for_debug:
                # Batch decode all actual prompts for this round
                actual_ids_batch = []
                sample_indices = []
                
                # Collect valid samples
                for sample_idx, prompt_ids in actual_prompts_for_debug[round_idx].items():
                    if first_sample_idx == sample_idx:
                        actual_ids_batch.append(prompt_ids)
                        sample_indices.append(sample_idx)
                
                if actual_ids_batch:
                    if hasattr(self.tokenizer, 'batch_decode'):
                        actual_texts_batch = self.tokenizer.batch_decode(actual_ids_batch, skip_special_tokens=False)
                    else:
                        actual_texts_batch = [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in actual_ids_batch]
                    
                    # Process the target sample
                    if sample_indices:
                        actual_prompt_ids = actual_ids_batch[0]
                        actual_prompt_text = actual_texts_batch[0]
                        
                        debug_file.write(f"\n[ACTUAL PROMPT SENT TO MODEL] (tokens={len(actual_prompt_ids)}):\n")
                        debug_file.write(f"{'='*80}\n")
                        debug_file.write(f"{actual_prompt_text}\n")
                        debug_file.write(f"{'='*80}\n")
                        
                        # Analyze special token positions
                        debug_file.write(f"\n[SPECIAL TOKENS ANALYSIS]:\n")
                        im_end_ids = self.tokenizer.encode('<|im_end|>', add_special_tokens=False)
                        im_start_ids = self.tokenizer.encode('<|im_start|>', add_special_tokens=False)
                        im_end_count = sum(1 for i in range(len(actual_prompt_ids) - len(im_end_ids) + 1) 
                                          if actual_prompt_ids[i:i+len(im_end_ids)].tolist() == im_end_ids)
                        im_start_count = sum(1 for i in range(len(actual_prompt_ids) - len(im_start_ids) + 1) 
                                            if actual_prompt_ids[i:i+len(im_start_ids)].tolist() == im_start_ids)
                        debug_file.write(f"  Found {im_start_count} <|im_start|> tokens\n")
                        debug_file.write(f"  Found {im_end_count} <|im_end|> tokens\n")
                        
                        # Inspect last 20 tokens (expect <|im_end|><|im_start|>assistant\n)
                        last_20_tokens = actual_prompt_ids[-20:]
                        last_20_text = self.tokenizer.decode(last_20_tokens, skip_special_tokens=False)
                        debug_file.write(f"  Last 20 tokens: {last_20_text!r}\n")
            else:
                debug_file.write(f"\n[ACTUAL PROMPT NOT CAPTURED] (round {round_idx}, sample {first_sample_idx})\n")
                debug_file.write(f"  Debug info:\n")
                debug_file.write(f"    - actual_prompts_for_debug keys: {list(actual_prompts_for_debug.keys())}\n")
                debug_file.write(f"    - Looking for round_idx={round_idx}, sample={first_sample_idx}\n")
                if round_idx in actual_prompts_for_debug:
                    debug_file.write(f"    - Round {round_idx} exists with samples: {list(actual_prompts_for_debug[round_idx].keys())}\n")
            
            debug_file.write(f"\n--- Prompt Components (for analysis) ---\n")
            
            base_prompt = self.tokenizer.decode(round_prompt_token_ids[first_sample_idx], skip_special_tokens=False)
            debug_file.write(f"\n[BASE PROMPT] (tokens={len(round_prompt_token_ids[first_sample_idx])}):\n")
            debug_file.write(f"{base_prompt}\n")
            
            if round_exemplar_ids[first_sample_idx] is not None:
                exemplar_text = self.tokenizer.decode(round_exemplar_ids[first_sample_idx], skip_special_tokens=False)
                debug_file.write(f"\n[EXEMPLAR FEEDBACK] (tokens={len(round_exemplar_ids[first_sample_idx])}):\n")
                debug_file.write(f"{exemplar_text}\n")
                
                debug_file.write(f"\n[VERIFICATION]:\n")
                if round_idx in actual_prompts_for_debug and first_sample_idx in actual_prompts_for_debug[round_idx]:
                    # Verify exemplar tokens appear in the actual prompt
                    actual_ids_list = actual_prompts_for_debug[round_idx][first_sample_idx].tolist()
                    exemplar_ids_list = round_exemplar_ids[first_sample_idx].tolist()
                    
                    exemplar_start = exemplar_ids_list[:min(10, len(exemplar_ids_list))]
                    if any(actual_ids_list[i:i+len(exemplar_start)] == exemplar_start 
                           for i in range(len(actual_ids_list) - len(exemplar_start) + 1)):
                        debug_file.write(f"  ✓ Exemplar tokens found in actual prompt\n")
                    else:
                        debug_file.write(f"  ✗ WARNING: Exemplar tokens NOT found in actual prompt!\n")
                    
                    im_end_ids = self.tokenizer.encode('<|im_end|>', add_special_tokens=False)
                    if im_end_ids:
                        im_end_positions = []
                        for i in range(len(actual_ids_list) - len(im_end_ids) + 1):
                            if actual_ids_list[i:i+len(im_end_ids)] == im_end_ids:
                                im_end_positions.append(i)
                        
                        debug_file.write(f"  Found {len(im_end_positions)} <|im_end|> tokens at positions: {im_end_positions}\n")
                        
                        exemplar_pos = None
                        for i in range(len(actual_ids_list) - len(exemplar_start) + 1):
                            if actual_ids_list[i:i+len(exemplar_start)] == exemplar_start:
                                exemplar_pos = i
                                break
                        
                        if exemplar_pos is not None:
                            debug_file.write(f"  Exemplar starts at position: {exemplar_pos}\n")
                            
                            for idx, im_end_pos in enumerate(im_end_positions):
                                if exemplar_pos < im_end_pos:
                                    if idx == 0:
                                        debug_file.write(f"  ✓ Exemplar inserted before 1st <|im_end|> at position {im_end_pos} (user message end)\n")
                                    else:
                                        debug_file.write(f"  ⚠ Exemplar inserted before <|im_end|> #{idx+1} at position {im_end_pos}\n")
                                    break
                            else:
                                debug_file.write(f"  ✗ WARNING: Exemplar is AFTER all <|im_end|> tokens!\n")
            else:
                debug_file.write(f"\n[NO EXEMPLAR in this round]\n")
            
            debug_file.write(f"\n{'-'*80}\n")
            
            for rollout_idx in range(n_rollouts):
                sample_idx = prompt_idx * n_rollouts + rollout_idx
                
                debug_file.write(f"\n### Rollout {rollout_idx + 1}/{n_rollouts} (Sample {sample_idx}) ###\n")
                
                if rollout_idx == 0 and round_idx in actual_prompts_for_debug and sample_idx in actual_prompts_for_debug[round_idx]:
                    debug_file.write(f"\n[Note: This rollout uses the ACTUAL PROMPT shown above]\n")
                elif rollout_idx > 0:
                    debug_file.write(f"\n[Note: This rollout uses the SAME prompt as Rollout 1]\n")
                
                debug_file.write(f"\n[MODEL RESPONSE] (token count={len(round_response_ids[sample_idx])}, char count={len(round_responses[sample_idx])}):\n")
                debug_file.write(f"{'='*80}\n")
                debug_file.write(f"{round_responses[sample_idx]}\n")
                debug_file.write(f"{'='*80}\n")
                
                # Verification result (Lean verifier details)
                verify_result = round_verify_results[sample_idx]
                debug_file.write(f"\n[LEAN VERIFICATION RESULT]:\n")
                debug_file.write(f"  Success: {verify_result.get('success', False)}\n")
                debug_file.write(f"  Score: {verify_result.get('score', 0.0)}\n")
                debug_file.write(f"  Extraction method: {verify_result.get('extraction_method', 'N/A')}\n")
                
                if verify_result.get('extracted_code'):
                    debug_file.write(f"\n[EXTRACTED LEAN CODE] (sent to Lean4 server):\n")
                    debug_file.write(f"{verify_result['extracted_code']}\n")
                else:
                    debug_file.write(f"\n[NO CODE EXTRACTED] - Extraction failed!\n")
                
                if verify_result.get('error_messages'):
                    debug_file.write(f"\n[LEAN COMPILER ERROR MESSAGES]:\n")
                    debug_file.write(f"{verify_result['error_messages']}\n")
                else:
                    debug_file.write(f"\n[NO ERRORS] - Proof verified successfully!\n")
                
                debug_file.write(f"\n[FINAL REWARD]: {round_rewards[sample_idx]}\n")
                
                debug_file.write(f"\n{'-'*40}\n")
            
            prompt_start_idx = prompt_idx * n_rollouts
            prompt_end_idx = prompt_start_idx + n_rollouts
            prompt_rewards = round_rewards[prompt_start_idx:prompt_end_idx]
            prompt_success = sum(1 for r in prompt_rewards if r == 1.0)
            debug_file.write(f"\n[PROMPT {prompt_idx} SUMMARY]:\n")
            debug_file.write(f"  Success: {prompt_success}/{n_rollouts}\n")
            debug_file.write(f"  Success rate: {prompt_success/n_rollouts*100:.1f}%\n")
            debug_file.write(f"  Rewards: {prompt_rewards}\n")
        
        debug_file.write(f"\n{'='*80}\n")
        if 'per_round_stats' in info and round_idx < len(info['per_round_stats']):
            round_stats = info['per_round_stats'][round_idx]
            debug_file.write(f"\n[ROUND {round_idx+1} OVERALL STATS]:\n")
            debug_file.write(f"  Success: {round_stats.get('success_count', 'N/A')}/{round_stats.get('total', 'N/A')}\n")
            debug_file.write(f"  Success rate: {round_stats.get('success_rate', 0):.1f}%\n")
        
        if round_idx < total_rounds - 1:
            debug_file.write(f"\n{'='*80}\n")
            debug_file.write(f"[EXEMPLAR SELECTION FOR NEXT ROUND]:\n")
            debug_file.write(f"{'='*80}\n")
            
            # Batch decode all selected exemplars for efficiency
            next_round_exemplars_batch = []
            valid_prompt_indices = []
            
            if round_idx + 1 < total_rounds:
                for prompt_idx in range(batch_size):
                    next_round_exemplar = all_prompts_data[round_idx + 1][1][prompt_idx * n_rollouts]
                    if next_round_exemplar is not None:
                        next_round_exemplars_batch.append(next_round_exemplar)
                        valid_prompt_indices.append(prompt_idx)
            
            decoded_exemplars = {}
            if next_round_exemplars_batch:
                if hasattr(self.tokenizer, 'batch_decode'):
                    exemplar_texts = self.tokenizer.batch_decode(next_round_exemplars_batch, skip_special_tokens=False)
                else:
                    exemplar_texts = [self.tokenizer.decode(e, skip_special_tokens=False) for e in next_round_exemplars_batch]
                
                for idx, p_idx in enumerate(valid_prompt_indices):
                    decoded_exemplars[p_idx] = exemplar_texts[idx]
            
            for prompt_idx in range(batch_size):
                debug_file.write(f"\n### Prompt {prompt_idx} ###\n")
                
                prompt_start_idx = prompt_idx * n_rollouts
                prompt_end_idx = prompt_start_idx + n_rollouts
                failures = []
                for rollout_idx in range(n_rollouts):
                    sample_idx = prompt_start_idx + rollout_idx
                    if round_rewards[sample_idx] == 0.0:
                        verify_result = round_verify_results[sample_idx]
                        failures.append({
                            'rollout_idx': rollout_idx,
                            'code': verify_result.get('extracted_code', ''),
                            'error': verify_result.get('error_messages', 'No error message')
                        })
                
                debug_file.write(f"Failures: {len(failures)}/{n_rollouts}\n")
                
                if failures:
                    debug_file.write(f"\nAll failed attempts:\n")
                    for i, failure in enumerate(failures):
                        debug_file.write(f"\n--- Failed Attempt {i+1} (Rollout {failure['rollout_idx']+1}) ---\n")
                        debug_file.write(f"Code:\n{failure['code']}\n")
                        debug_file.write(f"Error:\n{failure['error']}\n")
                    
                    if prompt_idx in decoded_exemplars:
                        exemplar_text = decoded_exemplars[prompt_idx]
                        debug_file.write(f"\n[SELECTED EXEMPLAR for next round]:\n")
                        debug_file.write(f"{exemplar_text}\n")
                    else:
                        debug_file.write(f"\n[NO EXEMPLAR SELECTED for next round]\n")
                else:
                    debug_file.write(f"All rollouts succeeded! No exemplar needed.\n")
                
                debug_file.write(f"\n{'-'*80}\n")
        
        debug_file.write(f"\n{'='*80}\n")
        debug_file.flush()
    
    def _train_step_with_refinement_impl(
        self,
        batch: DataProto,
        metrics: dict,
        timing_raw: dict
    ):
        """
        Concrete implementation of _train_step_with_refinement
        
        """
        max_rounds = self.config.algorithm.get('max_refinement_rounds', 3)
        exemplar_strategy = self.config.algorithm.get('exemplar_strategy', 'random')
        max_exemplars_per_prompt = self.config.algorithm.get('max_exemplars_per_prompt', 1)
        feedback_strategy = self.config.algorithm.get('feedback_strategy', 'per_rollout')  # "per_rollout" or "per_prompt"
        include_timeout_as_feedback = self.config.algorithm.get('include_timeout_as_feedback', True)
        n_rollouts = self.config.actor_rollout_ref.rollout.n
        
        # Read Lean4Verifier args from config (prefer custom_reward_function.reward_kwargs)
        reward_kwargs = self.config.get('custom_reward_function', {}).get('reward_kwargs', {})
        server_port = reward_kwargs.get('server_port') or OmegaConf.select(self.config, 'lean4_server_port', default=8002)
        
        batch_size = len(batch.batch['input_ids'])
        
        DEBUG_FIRST_BATCH = not self._first_refinement_batch_done
        debug_file = None
        
        if self.global_steps <= 1:
            print(f"[DEBUG CHECK] enable_per_prompt_refinement is ACTIVE. Step={self.global_steps}")
            print(f"[DEBUG CHECK] DEBUG_FIRST_BATCH={DEBUG_FIRST_BATCH}, _first_refinement_batch_done={self._first_refinement_batch_done}")
            print(f"[DEBUG CHECK] default_local_dir={self.config.trainer.default_local_dir}")

        if DEBUG_FIRST_BATCH:
            self._first_refinement_batch_done = True  # Mark as done
            import os
            from datetime import datetime
            
            # Use default_local_dir/debug_logs (was: default_local_dir/project/experiment/debug_logs)
            
            debug_dir = os.path.join(
                self.config.trainer.default_local_dir,
                "debug_logs"
            )
            os.makedirs(debug_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            debug_file_path = os.path.join(debug_dir, f"first_batch_debug_{timestamp}.log")
            try:
                debug_file = open(debug_file_path, 'w', encoding='utf-8')
                logger.info(f"  [DEBUG MODE] Writing detailed info to: {debug_file_path}")
                print(f"  [DEBUG MODE] Created debug file at: {debug_file_path}")
            except Exception as e:
                logger.error(f"Failed to create debug file at {debug_file_path}: {e}")
                print(f"Failed to create debug file: {e}")
        
        logger.info(f"=" * 80)
        logger.info(f"Starting per-prompt exemplar refinement:")
        logger.info(f"  Batch size: {batch_size} prompts")
        logger.info(f"  Rollouts per prompt: {n_rollouts}")
        logger.info(f"  Max rounds: {max_rounds}")
        logger.info(f"  Feedback strategy: {feedback_strategy}")
        logger.info(f"  Exemplar strategy: {exemplar_strategy}")
        logger.info(f"  Max exemplars per prompt: {max_exemplars_per_prompt}")
        logger.info(f"  Include timeout as feedback: {include_timeout_as_feedback}")
        logger.info(f"  Lean4 server port: {server_port}")
        logger.info(f"  Request timeout: {reward_kwargs.get('request_timeout', 180)}s")
        logger.info(f"  Require real proof: {reward_kwargs.get('require_real_proof', True)}")
        logger.info(f"=" * 80)
        
        original_prompt_token_ids = []
        for input_ids, attention_mask in zip(batch.batch['input_ids'], batch.batch['attention_mask']):
            # Strip left-padding tokens
            valid_mask = attention_mask.bool()
            valid_ids = input_ids[valid_mask]
            original_prompt_token_ids.append(valid_ids)
        
        # Get formal_statements (prefer formal_statement field, fall back to lean_code)
        formal_statements = batch.non_tensor_batch.get('formal_statement', 
                                                       batch.non_tensor_batch.get('lean_code', [''] * batch_size))
        if isinstance(formal_statements, np.ndarray):
            formal_statements = formal_statements.tolist()
        
        if DEBUG_FIRST_BATCH and debug_file:
            debug_file.write(f"\n{'='*80}\n")
            debug_file.write(f"[DEBUG FIRST BATCH] ORIGINAL PROMPTS (decoded):\n")
            debug_file.write(f"{'='*80}\n")
            
            # Use batch_decode for efficiency
            if hasattr(self.tokenizer, 'batch_decode'):
                prompt_texts = self.tokenizer.batch_decode(original_prompt_token_ids, skip_special_tokens=False)
            else:
                prompt_texts = [self.tokenizer.decode(pid, skip_special_tokens=False) for pid in original_prompt_token_ids]
            
            for i, prompt_text in enumerate(prompt_texts):
                prompt_ids = original_prompt_token_ids[i]
                debug_file.write(f"\n--- Prompt {i} (token count={len(prompt_ids)}, char count={len(prompt_text)}) ---\n")
                debug_file.write(f"{prompt_text}\n")
                debug_file.write(f"\n--- Formal Statement {i} ---\n")
                debug_file.write(f"{formal_statements[i]}\n")
                debug_file.write(f"\n{'='*80}\n")
            debug_file.flush()
        
        # Layout: actual_prompts_for_debug[round_idx][sample_idx] = prompt_ids
        actual_prompts_for_debug = {}
        current_round_for_rollout = [0]
        
        def rollout_fn(prompt_token_ids_list, exemplar_ids_list=None):
            """
            
            Args:
                prompt_token_ids_list: List[torch.Tensor]，prompt token ids
                exemplar_ids_list: List[Optional[torch.Tensor]]，exemplar feedback token ids
                                  None means no exemplar for that prompt
                
            Returns:
                List[str]: responses
            """
            temp_batch = create_batch_from_prompts(
                prompts=prompt_token_ids_list,
                tokenizer=self.tokenizer,
                max_length=self.config.data.max_prompt_length
            )
            temp_batch.meta_info["global_steps"] = self.global_steps
            # Add global_token_num (from attention_mask)
            temp_batch.meta_info["global_token_num"] = torch.sum(temp_batch.batch["attention_mask"], dim=-1).tolist()
            
            if exemplar_ids_list is not None and any(x is not None for x in exemplar_ids_list):
                from verl.utils.token_batch_utils import add_exemplar_feedback_to_batch
                temp_batch = add_exemplar_feedback_to_batch(
                    batch=temp_batch,
                    exemplar_feedback_ids_list=exemplar_ids_list,
                    tokenizer=self.tokenizer,
                    max_prompt_length=self.config.data.max_prompt_length,
                    truncation=self.config.data.truncation
                )
                # Recompute global_token_num (attention_mask changed)
                temp_batch.meta_info["global_token_num"] = torch.sum(temp_batch.batch["attention_mask"], dim=-1).tolist()
            else:
                from verl.utils.token_batch_utils import add_exemplar_feedback_to_batch
                # add_exemplar_feedback_to_batch will truncate over-long prompts
                if exemplar_ids_list is None:
                    exemplar_ids_list = [None] * len(temp_batch)
                temp_batch = add_exemplar_feedback_to_batch(
                    batch=temp_batch,
                    exemplar_feedback_ids_list=exemplar_ids_list,
                    tokenizer=self.tokenizer,
                    max_prompt_length=self.config.data.max_prompt_length,
                    truncation=self.config.data.truncation
                )
                # Recompute global_token_num
                temp_batch.meta_info["global_token_num"] = torch.sum(temp_batch.batch["attention_mask"], dim=-1).tolist()
            
            if DEBUG_FIRST_BATCH:
                round_idx_for_save = current_round_for_rollout[0]
                if round_idx_for_save not in actual_prompts_for_debug:
                    actual_prompts_for_debug[round_idx_for_save] = {}
                
                for i in range(len(temp_batch.batch['input_ids'])):
                    input_ids = temp_batch.batch['input_ids'][i]
                    attention_mask = temp_batch.batch['attention_mask'][i]
                    valid_mask = attention_mask.bool()
                    valid_ids = input_ids[valid_mask]
                    actual_prompts_for_debug[round_idx_for_save][i] = valid_ids
                
                current_round_for_rollout[0] += 1
            
            # Generate
            if not self.async_rollout_mode:
                temp_output = self.actor_rollout_wg.generate_sequences(temp_batch)
            else:
                temp_output = self.async_rollout_manager.generate_sequences(temp_batch)
            
            if logger.isEnabledFor(logging.DEBUG):
                if 'responses' in temp_output.batch:
                    response_data = temp_output.batch['responses']
                    response_lengths = [len(r) if hasattr(r, '__len__') else r.shape[-1] for r in response_data]
                    logger.debug(f"Generated responses count: {len(response_lengths)}")
                    logger.debug(f"Response lengths (first 5): {response_lengths[:5]}")
            
            responses = extract_responses_from_output(
                temp_output, 
                self.tokenizer
            )
            
            empty_count = sum(1 for r in responses if not r or r.strip() == '')
            if empty_count > 0:
                if empty_count == len(responses):
                    logger.error(f"CRITICAL: All {len(responses)} extracted responses are empty!")
                    logger.error(f"  Possible causes:")
                    logger.error(f"    1. Prompt format issue (model immediately generates EOS)")
                    logger.error(f"    2. max_tokens setting too low")
                    logger.error(f"    3. Model not suitable for this task")
                    logger.error(f"  temp_batch input_ids shape: {temp_batch.batch['input_ids'].shape}")
                elif empty_count < len(responses) * 0.3:
                    logger.debug(f"Extracted {empty_count}/{len(responses)} empty responses (acceptable)")
                else:
                    logger.warning(f"Extracted {empty_count}/{len(responses)} empty responses")
                    logger.warning(f"  Consider checking prompt format or generation settings")
            
            truncated_prompts = []
            for input_ids, attention_mask in zip(temp_batch.batch['input_ids'], temp_batch.batch['attention_mask']):
                valid_mask = attention_mask.bool()
                valid_ids = input_ids[valid_mask]
                truncated_prompts.append(valid_ids)
            
            # Extract interrupted status if available
            interrupted = temp_output.non_tensor_batch.get("interrupted", None)
            
            return responses, truncated_prompts, interrupted
        
        # Reuse verifier instance across steps to avoid re-initialization overhead
        # Note: While verifier instance is reused, each verify_batch() call creates a new event loop
        # via asyncio.run(), so session is recreated per batch. However:
        # 1. Verifier instance reuse avoids configuration re-initialization overhead
        # 2. REPL instances are reused by server via "reuse": True parameter (independent of client session)
        # 3. TCP connections may be reused at OS level via keepalive (force_close=False)
        if self._lean4_verifier is None:
            logger.info("Creating Lean4Verifier instance (will be reused across training steps)")
            self._lean4_verifier = Lean4Verifier(
                server_port=server_port,
                server_host=reward_kwargs.get('server_host', 'localhost'),
                request_timeout=reward_kwargs.get('request_timeout', 180),
                batch_timeout_buffer=reward_kwargs.get('batch_timeout_buffer', 120),
                require_real_proof=reward_kwargs.get('require_real_proof', True),
                reconstruct_proof=reward_kwargs.get('reconstruct_proof', True),
                max_workers=reward_kwargs.get('max_workers', 256),
                max_retries=reward_kwargs.get('max_retries', 1),
                workers_per_server=reward_kwargs.get('workers_per_server', None),
                use_async=reward_kwargs.get('use_async', False),
                verbose=reward_kwargs.get('verbose', False),
                enable_format_reward=reward_kwargs.get('enable_format_reward', False),
                format_correct_score=reward_kwargs.get('format_correct_score', 0.2),
                lean4_success_score=reward_kwargs.get('lean4_success_score', 0.8),
                # Inject Lean maxHeartbeats option into verified code if configured
                max_heartbeats=reward_kwargs.get('max_heartbeats', None),
            )
        else:
            logger.debug("Reusing existing Lean4Verifier instance (avoids re-initialization overhead)")
            # Keep runtime-tunable injection options in sync even when reusing the verifier instance.
            if 'max_heartbeats' in reward_kwargs:
                self._lean4_verifier.max_heartbeats = reward_kwargs.get('max_heartbeats', None)
        
        verifier = self._lean4_verifier
        
        feedback_manager = FeedbackManager(
            tokenizer=self.tokenizer,
            strategy=exemplar_strategy,  # 'random' or 'error_count'
            max_feedbacks_per_sample=max_exemplars_per_prompt,
            include_timeout_as_feedback=include_timeout_as_feedback
        )
        
        with marked_timer("per_prompt_refinement_total", timing_raw, color="magenta"):
            try:
                # Get save directories from config (if configured)
                # Use separate frequency for data saving (independent from model checkpoint frequency)
                # If save_proofs_freq is not set, fallback to save_freq for backward compatibility
                save_proofs_freq = self.config.trainer.get("save_proofs_freq", None)
                if save_proofs_freq is None:
                    # Backward compatibility: use save_freq if save_proofs_freq not specified
                    save_freq = self.config.trainer.get("save_freq", 50)
                    should_save = (self.global_steps % save_freq == 0) or (self.global_steps == 1)
                else:
                    # Use dedicated frequency for proof saving
                    should_save = (self.global_steps % save_proofs_freq == 0) or (self.global_steps == 1)
                
                save_successful_dir = self.config.trainer.get("save_successful_proofs_dir", None) if should_save else None
                save_all_dir = self.config.trainer.get("save_all_proofs_dir", None) if should_save else None
                
                all_rewards, all_responses, all_response_ids, all_prompts_data, info, all_log_probs = \
                    compute_rewards_with_refinement(
                        prompt_token_ids=original_prompt_token_ids,
                        formal_statements=formal_statements,
                        tokenizer=self.tokenizer,
                        rollout_fn=rollout_fn,
                        verifier=verifier,
                        feedback_manager=feedback_manager,
                        n_rollouts=n_rollouts,
                        max_rounds=max_rounds,
                        save_successful_dir=save_successful_dir,
                        save_all_dir=save_all_dir,
                        global_step=self.global_steps,
                        timing_raw=timing_raw,
                        feedback_strategy=feedback_strategy,
                        chunk_size_prompts=reward_kwargs.get('chunk_size_prompts', 8)  # micro-batch chunk size
                    )
                # all_response_ids: List[List[List[int]]] of encoded response token ids
                # all_prompts_data: List[Tuple[prompt_token_ids, exemplar_ids]]
                
            except Exception as e:
                logger.error(f"Per-prompt refinement failed: {e}")
                logger.error(f"Stack trace:", exc_info=True)
                metrics['refinement/error'] = 1
                metrics['refinement/error_message'] = str(e)
                raise
        
        total_rounds = len(all_rewards)
        logger.info(f"Refinement generated {total_rounds} rounds of data")
        
        merge_rounds_for_update = self.config.algorithm.get('merge_rounds_for_update', False)
        
        if merge_rounds_for_update:
            # ============================================================
            # ============================================================
            logger.info("=" * 80)
            logger.info(f"Using MERGED update mode: combining {total_rounds} rounds into one update")
            logger.info("=" * 80)
            
            merged_prompt_token_ids = []
            merged_exemplar_ids = []
            merged_response_ids = []
            merged_rewards = []
            merged_verify_results = []
            merged_responses = []
            merged_formal_statements = []  # expand formal_statement
            merged_log_probs = []
            
            for round_idx in range(total_rounds):
                round_prompt_token_ids, round_exemplar_ids, round_verify_results = all_prompts_data[round_idx]
                
                merged_prompt_token_ids.extend(round_prompt_token_ids)
                merged_exemplar_ids.extend(round_exemplar_ids)
                merged_response_ids.extend(all_response_ids[round_idx])
                merged_rewards.extend(all_rewards[round_idx])
                merged_verify_results.extend(round_verify_results)
                merged_responses.extend(all_responses[round_idx])
                if round_idx < len(all_log_probs):
                    merged_log_probs.extend(all_log_probs[round_idx])
                
                # Pulled from original_batch, repeated n_rollouts times per prompt
                if 'formal_statement' in batch.non_tensor_batch:
                    original_stmts = batch.non_tensor_batch['formal_statement']
                    for stmt in original_stmts:
                        merged_formal_statements.extend([stmt] * n_rollouts)
                elif 'lean_code' in batch.non_tensor_batch:
                    original_codes = batch.non_tensor_batch['lean_code']
                    for code in original_codes:
                        merged_formal_statements.extend([code] * n_rollouts)
            
            merged_total = len(merged_rewards)
            merged_success_count = sum(1 for r in merged_rewards if r == 1.0)
            merged_success_rate = merged_success_count / merged_total if merged_total > 0 else 0
            
            # ============================================================
            # ============================================================
            # In per_rollout mode, the same rollout across rounds shares a UID
            import uuid
            
            base_uids = [str(uuid.uuid4()) for _ in range(batch_size)]
            
            # Expand to every rollout (n_rollouts per prompt)
            rollout_uids = []
            for i in range(batch_size):
                for _ in range(n_rollouts):
                    rollout_uids.append(base_uids[i])
            
            # Round 1's rollout[i] and Round 2's rollout[i] share a UID
            merged_uids = rollout_uids * total_rounds
            for round_idx in range(total_rounds):
                round_rewards = all_rewards[round_idx]
                round_total = len(round_rewards)
                round_success_rate = sum(1 for r in round_rewards if r == 1.0) / round_total if round_total > 0 else 0
                
                metrics[f"round{round_idx+1}/reward/mean"] = float(np.mean(round_rewards))
                metrics[f"round{round_idx+1}/reward/success_rate"] = round_success_rate
                metrics[f"round{round_idx+1}/reward/total"] = round_total
                
                # Per-round data metrics (response_length, prompt_length)
                round_response_ids = all_response_ids[round_idx]
                round_prompt_token_ids, round_exemplar_ids, _ = all_prompts_data[round_idx]
                
                round_response_lengths = [len(r) for r in round_response_ids]
                metrics[f"round{round_idx+1}/data/response_length_mean"] = float(np.mean(round_response_lengths))
                metrics[f"round{round_idx+1}/data/response_length_max"] = int(np.max(round_response_lengths))
                metrics[f"round{round_idx+1}/data/response_length_min"] = int(np.min(round_response_lengths))
                
                # Prompt length including exemplar feedback
                round_prompt_lengths = []
                for prompt_ids, exemplar_ids in zip(round_prompt_token_ids, round_exemplar_ids):
                    prompt_len = len(prompt_ids) if isinstance(prompt_ids, (list, torch.Tensor)) else prompt_ids.shape[0]
                    if exemplar_ids is not None:
                        exemplar_len = len(exemplar_ids) if isinstance(exemplar_ids, (list, torch.Tensor)) else exemplar_ids.shape[0]
                        prompt_len += exemplar_len
                    round_prompt_lengths.append(prompt_len)
                
                metrics[f"round{round_idx+1}/data/prompt_length_mean"] = float(np.mean(round_prompt_lengths))
                metrics[f"round{round_idx+1}/data/prompt_length_max"] = int(np.max(round_prompt_lengths))
                metrics[f"round{round_idx+1}/data/prompt_length_min"] = int(np.min(round_prompt_lengths))
                
                round_verify_results = all_prompts_data[round_idx][2]  # (prompt_ids, exemplar_ids, verify_results)
                round_timeout_count = sum(1 for r in round_verify_results if r.get('error_type') == 'timeout')
                round_timeout_rate = round_timeout_count / round_total if round_total > 0 else 0.0
                metrics[f"round{round_idx+1}/lean4_timeout"] = round_timeout_count
                metrics[f"round{round_idx+1}/lean4_timeout_rate"] = round_timeout_rate
                
                # Add interrupted metrics
                if 'per_round_stats' in info and len(info['per_round_stats']) > round_idx:
                     round_stats = info['per_round_stats'][round_idx]
                     metrics[f"round{round_idx+1}/interrupted_count"] = round_stats.get('interrupted_count', 0)
                     metrics[f"round{round_idx+1}/interrupted_rate"] = round_stats.get('interrupted_rate', 0) / 100.0
                
                round_format_correct_count = sum(1 for r in round_verify_results if r.get('format_correct', None) is True)
                round_lean4_success_count = sum(1 for r in round_verify_results if r.get('success', False) is True)
                
                if round_format_correct_count > 0 or any('format_correct' in r for r in round_verify_results):
                    round_format_correct_rate = round_format_correct_count / round_total if round_total > 0 else 0.0
                    round_lean4_success_rate = round_lean4_success_count / round_total if round_total > 0 else 0.0
                    
                    metrics[f"round{round_idx+1}/format_correct_count"] = round_format_correct_count
                    metrics[f"round{round_idx+1}/format_correct_rate"] = round_format_correct_rate
                    metrics[f"round{round_idx+1}/lean4_success_count"] = round_lean4_success_count
                    metrics[f"round{round_idx+1}/lean4_success_rate"] = round_lean4_success_rate
                
                if round_idx > 0:
                    prev_round_idx = round_idx - 1
                    prev_lean4_success_rate = metrics.get(f"round{prev_round_idx+1}/lean4_success_rate", 0)
                    current_lean4_success_rate = metrics.get(f"round{round_idx+1}/lean4_success_rate", 0)
                    
                    lean4_improvement = current_lean4_success_rate - prev_lean4_success_rate
                    metrics[f"round{round_idx+1}/lean4_improvement"] = lean4_improvement
                    
                    if prev_lean4_success_rate > 0:
                        lean4_relative_improvement = lean4_improvement / prev_lean4_success_rate
                        metrics[f"round{round_idx+1}/lean4_relative_improvement"] = lean4_relative_improvement
                    
                    logger.info(f"    Round {round_idx+1}: lean4_success_rate={current_lean4_success_rate:.1%}, improvement: {lean4_improvement:+.1%}")
                else:
                    logger.info(f"    Round {round_idx+1}: lean4_success_rate={metrics.get(f'round{round_idx+1}/lean4_success_rate', 0):.1%}")
            
            merged_timeout_count = sum(1 for r in merged_verify_results if r.get('error_type') == 'timeout')
            merged_timeout_rate = merged_timeout_count / merged_total if merged_total > 0 else 0.0
            if merged_timeout_count > 0:
                logger.info(f"  Lean4 timeouts: {merged_timeout_count}/{merged_total} ({merged_timeout_rate:.1%})")
            
            merged_format_correct_count = sum(1 for r in merged_verify_results if r.get('format_correct', None) is True)
            merged_lean4_success_count = sum(1 for r in merged_verify_results if r.get('success', False) is True)
            
            if merged_format_correct_count > 0 or any('format_correct' in r for r in merged_verify_results):
                merged_format_correct_rate = merged_format_correct_count / merged_total if merged_total > 0 else 0.0
                merged_lean4_success_rate = merged_lean4_success_count / merged_total if merged_total > 0 else 0.0
                
                logger.info(f"  Format correct: {merged_format_correct_count}/{merged_total} ({merged_format_correct_rate:.1%})")
                logger.info(f"  Lean4 success: {merged_lean4_success_count}/{merged_total} ({merged_lean4_success_rate:.1%})")
            
            if DEBUG_FIRST_BATCH and debug_file:
                debug_file.write(f"\n{'='*80}\n")
                debug_file.write(f"[MERGED UPDATE MODE]\n")
                debug_file.write(f"{'='*80}\n")
                debug_file.write(f"Total merged samples: {merged_total}\n")
                debug_file.write(f"Success rate: {merged_success_rate:.1%}\n")
                for round_idx in range(total_rounds):
                    round_rewards = all_rewards[round_idx]
                    round_success = sum(1 for r in round_rewards if r == 1.0)
                    debug_file.write(f"  Round {round_idx+1}: {round_success}/{len(round_rewards)} successful\n")
                debug_file.write(f"\n{'-'*80}\n")
                debug_file.flush()
            
            with marked_timer("merged_update", timing_raw, color="red"):
                with marked_timer("merged_rebuild_batch", timing_raw):
                    logger.info(f"Rebuilding merged batch with {merged_total} samples...")
                    
                    merged_batch = rebuild_batch_from_responses(
                        prompt_token_ids=merged_prompt_token_ids,
                        exemplar_ids=merged_exemplar_ids,
                        response_token_ids=merged_response_ids,
                        rewards=merged_rewards,
                        original_batch=batch,
                        tokenizer=self.tokenizer,
                        n_rollouts=n_rollouts,
                        max_length=self.config.data.max_prompt_length + self.config.data.max_response_length,
                        max_response_length=self.config.data.max_response_length,
                        max_prompt_length=self.config.data.max_prompt_length,
                        truncation=self.config.data.truncation,
                        uids=merged_uids,
                        rollout_log_probs=merged_log_probs if merged_log_probs else None
                    )
                    
                    # Fix metadata (formal_statement) on merged_batch
                    # rebuild_batch_from_responses copies metadata but only accounts for n_rollouts
                    if merged_formal_statements:
                        merged_batch.non_tensor_batch['formal_statement'] = np.array(merged_formal_statements, dtype=object)
                        merged_batch.non_tensor_batch['lean_code'] = np.array(merged_formal_statements, dtype=object)
                        logger.debug(f"Set formal_statement length: {len(merged_formal_statements)}, batch_size: {len(merged_batch.batch['input_ids'])}")
                
                # Compute log probs
                with marked_timer("merged_old_log_prob", timing_raw, color="blue"):
                    old_log_prob = self.actor_rollout_wg.compute_log_prob(merged_batch)
                    
                    # Extract entropy metrics
                    if "entropys" in old_log_prob.batch:
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = merged_batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        metrics["merged/actor/entropy"] = entropy_agg.detach().item()
                        old_log_prob.batch.pop("entropys")
                    
                    merged_batch = merged_batch.union(old_log_prob)
                
                # Compute reference log probs
                if self.use_reference_policy:
                    with marked_timer("merged_ref", timing_raw, color="olive"):
                        if not self.ref_in_actor:
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(merged_batch)
                        else:
                            ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(merged_batch)
                        merged_batch = merged_batch.union(ref_log_prob)
                
                if self.use_critic:
                    with marked_timer("merged_values", timing_raw, color="cyan"):
                        values = self.critic_wg.compute_values(merged_batch)
                        merged_batch = merged_batch.union(values)
                
                # Compute advantages (GRPO)
                with marked_timer("merged_adv", timing_raw, color="brown"):
                    if self.config.algorithm.use_kl_in_reward:
                        merged_batch, kl_metrics = apply_kl_penalty(
                            merged_batch, 
                            kl_ctrl=self.kl_ctrl_in_reward, 
                            kl_penalty=self.config.algorithm.kl_penalty
                        )
                        for k, v in kl_metrics.items():
                            metrics[f"merged/{k}"] = v
                    
                    # Compute advantages
                    # Note: GRPO uses UID-based dynamic grouping, num_repeat is not used
                    norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                    
                    merged_batch = compute_advantage(
                        merged_batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        config=self.config.algorithm,
                    )
                
                if self.use_critic:
                    with marked_timer("merged_update_critic", timing_raw, color="pink"):
                        critic_output = self.critic_wg.update_critic(merged_batch)
                        critic_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        for k, v in critic_metrics.items():
                            metrics[f"merged/{k}"] = v
                
                if self.config.trainer.critic_warmup <= self.global_steps:
                    with marked_timer("merged_update_actor", timing_raw, color="red"):
                        actor_output = self.actor_rollout_wg.update_actor(merged_batch)
                        actor_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        for k, v in actor_metrics.items():
                            metrics[f"merged/{k}"] = v
                
                # Add reward metrics
                metrics["merged/reward/mean"] = float(np.mean(merged_rewards))
                metrics["merged/reward/success_rate"] = merged_success_rate
                metrics["merged/lean4_timeout"] = merged_timeout_count
                metrics["merged/lean4_timeout_rate"] = merged_timeout_rate
                
                metrics["merged/interrupted_count"] = info.get('total_interrupted', 0)
                # `overall_interrupted_rate` is a fraction in [0, 1]
                metrics["merged/interrupted_rate"] = info.get('overall_interrupted_rate', 0.0)
                metrics["merged/interrupted_rate_percent"] = info.get('overall_interrupted_rate_percent', metrics["merged/interrupted_rate"] * 100)
                
                if merged_format_correct_count > 0 or any('format_correct' in r for r in merged_verify_results):
                    metrics["merged/format_correct_count"] = merged_format_correct_count
                    metrics["merged/format_correct_rate"] = merged_format_correct_rate
                    metrics["merged/lean4_success_count"] = merged_lean4_success_count
                    metrics["merged/lean4_success_rate"] = merged_lean4_success_rate
                
                if total_rounds >= 2:
                    first_lean4_success_rate = metrics.get("round1/lean4_success_rate", 0)
                    last_lean4_success_rate = metrics.get(f"round{total_rounds}/lean4_success_rate", 0)
                    overall_lean4_improvement = last_lean4_success_rate - first_lean4_success_rate
                    
                    metrics["refinement/overall_lean4_improvement"] = overall_lean4_improvement
                    if first_lean4_success_rate > 0:
                        overall_lean4_relative_improvement = overall_lean4_improvement / first_lean4_success_rate
                        metrics["refinement/overall_lean4_relative_improvement"] = overall_lean4_relative_improvement
                    
                    logger.info(f"Overall Lean4 refinement: Round 1 ({first_lean4_success_rate:.1%}) → Round {total_rounds} ({last_lean4_success_rate:.1%}), improvement: {overall_lean4_improvement:+.1%}")
                
                # Compute data + timing metrics
                from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_timing_metrics
                merged_data_metrics = compute_data_metrics(batch=merged_batch, use_critic=self.use_critic)
                merged_timing_metrics = compute_timing_metrics(batch=merged_batch, timing_raw=timing_raw)
                
                for k, v in merged_data_metrics.items():
                    metrics[f"merged/{k}"] = v
                for k, v in merged_timing_metrics.items():
                    metrics[f"merged/{k}"] = v
            
            
        else:
            # ============================================================
            # ============================================================
            logger.info("Using SEPARATE update mode: updating each round independently")
            
            for round_idx in range(total_rounds):
                round_rewards = all_rewards[round_idx]
                round_responses = all_responses[round_idx]
                round_response_ids = all_response_ids[round_idx]
                round_prompt_token_ids, round_exemplar_ids, round_verify_results = all_prompts_data[round_idx]
            
                round_total = len(round_rewards)
                round_success_rate = sum(1 for r in round_rewards if r == 1.0) / round_total if round_total > 0 else 0
            
                logger.info(f"-" * 80)
                logger.info(f"Round {round_idx + 1}/{total_rounds}: Updating model")
                logger.info(f"  Reward success rate: {round_success_rate:.1%}")
                
                metrics[f"round{round_idx+1}/reward/mean"] = float(np.mean(round_rewards))
                metrics[f"round{round_idx+1}/reward/success_rate"] = round_success_rate
                
                # Data metrics (response_length, prompt_length)
                round_response_lengths = [len(r) for r in round_response_ids]
                metrics[f"round{round_idx+1}/data/response_length_mean"] = float(np.mean(round_response_lengths))
                metrics[f"round{round_idx+1}/data/response_length_max"] = int(np.max(round_response_lengths))
                metrics[f"round{round_idx+1}/data/response_length_min"] = int(np.min(round_response_lengths))
                
                # Prompt length including exemplar feedback
                round_prompt_lengths = []
                for prompt_ids, exemplar_ids in zip(round_prompt_token_ids, round_exemplar_ids):
                    prompt_len = len(prompt_ids) if isinstance(prompt_ids, (list, torch.Tensor)) else prompt_ids.shape[0]
                    if exemplar_ids is not None:
                        exemplar_len = len(exemplar_ids) if isinstance(exemplar_ids, (list, torch.Tensor)) else exemplar_ids.shape[0]
                        prompt_len += exemplar_len
                    round_prompt_lengths.append(prompt_len)
                
                metrics[f"round{round_idx+1}/data/prompt_length_mean"] = float(np.mean(round_prompt_lengths))
                metrics[f"round{round_idx+1}/data/prompt_length_max"] = int(np.max(round_prompt_lengths))
                metrics[f"round{round_idx+1}/data/prompt_length_min"] = int(np.min(round_prompt_lengths))
            
                lean4_timeout_count = sum(1 for r in round_verify_results if r.get('error_type') == 'timeout')
                lean4_timeout_rate = lean4_timeout_count / round_total if round_total > 0 else 0.0
                metrics[f"round{round_idx+1}/lean4_timeout"] = lean4_timeout_count
                metrics[f"round{round_idx+1}/lean4_timeout_rate"] = lean4_timeout_rate
                if lean4_timeout_count > 0:
                    logger.info(f"  Lean4 timeouts: {lean4_timeout_count}/{round_total} ({lean4_timeout_rate:.1%})")
                
                # Add interrupted metrics
                if 'per_round_stats' in info and len(info['per_round_stats']) > round_idx:
                     round_stats = info['per_round_stats'][round_idx]
                     interrupted_count = round_stats.get('interrupted_count', 0)
                     metrics[f"round{round_idx+1}/interrupted_count"] = interrupted_count
                     metrics[f"round{round_idx+1}/interrupted_rate"] = round_stats.get('interrupted_rate', 0) / 100.0
                     if interrupted_count > 0:
                         logger.info(f"  Interrupted: {interrupted_count}/{round_total} ({round_stats.get('interrupted_rate', 0):.1f}%)")
                
                round_format_correct_count = sum(1 for r in round_verify_results if r.get('format_correct', None) is True)
                round_lean4_success_count = sum(1 for r in round_verify_results if r.get('success', False) is True)
                
                if round_format_correct_count > 0 or any('format_correct' in r for r in round_verify_results):
                    round_format_correct_rate = round_format_correct_count / round_total if round_total > 0 else 0.0
                    round_lean4_success_rate = round_lean4_success_count / round_total if round_total > 0 else 0.0
                    
                    metrics[f"round{round_idx+1}/format_correct_count"] = round_format_correct_count
                    metrics[f"round{round_idx+1}/format_correct_rate"] = round_format_correct_rate
                    metrics[f"round{round_idx+1}/lean4_success_count"] = round_lean4_success_count
                    metrics[f"round{round_idx+1}/lean4_success_rate"] = round_lean4_success_rate
                    
                    logger.info(f"  Format correct: {round_format_correct_count}/{round_total} ({round_format_correct_rate:.1%})")
                    logger.info(f"  Lean4 success: {round_lean4_success_count}/{round_total} ({round_lean4_success_rate:.1%})")
            
                if DEBUG_FIRST_BATCH and debug_file:
                    self._write_first_batch_debug_info(
                        debug_file=debug_file,
                        round_idx=round_idx,
                        total_rounds=total_rounds,
                        batch_size=batch_size,
                        n_rollouts=n_rollouts,
                        round_prompt_token_ids=round_prompt_token_ids,
                        round_exemplar_ids=round_exemplar_ids,
                        round_responses=round_responses,
                        round_response_ids=round_response_ids,
                        round_verify_results=round_verify_results,
                        round_rewards=round_rewards,
                        actual_prompts_for_debug=actual_prompts_for_debug,
                        all_prompts_data=all_prompts_data,
                        info=info
                    )
            
                with marked_timer(f"round_{round_idx + 1}_update", timing_raw, color="red"):
                    with marked_timer(f"r{round_idx+1}_rebuild_batch", timing_raw):
                        logger.info(f"  Round {round_idx+1}: Using pre-encoded token ids (zero encoding overhead)")
                    
                        round_batch = rebuild_batch_from_responses(
                            prompt_token_ids=round_prompt_token_ids,
                            exemplar_ids=round_exemplar_ids,
                            response_token_ids=round_response_ids,
                            rewards=round_rewards,
                            original_batch=batch,
                            tokenizer=self.tokenizer,
                            n_rollouts=n_rollouts,
                            max_length=self.config.data.max_prompt_length + self.config.data.max_response_length,
                            max_response_length=self.config.data.max_response_length,
                            max_prompt_length=self.config.data.max_prompt_length,
                            truncation=self.config.data.truncation
                        )
                
                    # Compute log probs
                    with marked_timer(f"r{round_idx+1}_old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(round_batch)
                    
                        # Extract entropy metrics
                        if "entropys" in old_log_prob.batch:
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = round_batch.batch["response_mask"]
                            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                            entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                            metrics[f"round{round_idx+1}/actor/entropy"] = entropy_agg.detach().item()
                            old_log_prob.batch.pop("entropys")
                    
                        round_batch = round_batch.union(old_log_prob)
                
                    # Compute reference log probs
                    if self.use_reference_policy:
                        with marked_timer(f"r{round_idx+1}_ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(round_batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(round_batch)
                            round_batch = round_batch.union(ref_log_prob)
                
                    if self.use_critic:
                        with marked_timer(f"r{round_idx+1}_values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(round_batch)
                            round_batch = round_batch.union(values)
                
                    # Compute advantages (GRPO)
                    # token_level_rewards / token_level_scores were built in rebuild_batch_from_responses
                    with marked_timer(f"r{round_idx+1}_adv", timing_raw, color="brown"):
                        if self.config.algorithm.use_kl_in_reward:
                            round_batch, kl_metrics = apply_kl_penalty(
                                round_batch, 
                                kl_ctrl=self.kl_ctrl_in_reward, 
                                kl_penalty=self.config.algorithm.kl_penalty
                            )
                            for k, v in kl_metrics.items():
                                metrics[f"round{round_idx+1}/{k}"] = v
                    
                        # Compute advantages
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                    
                        round_batch = compute_advantage(
                            round_batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=n_rollouts,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )
                
                    if self.use_critic:
                        with marked_timer(f"r{round_idx+1}_update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(round_batch)
                            critic_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                            for k, v in critic_metrics.items():
                                metrics[f"round{round_idx+1}/{k}"] = v
                
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer(f"r{round_idx+1}_update_actor", timing_raw, color="red"):
                            actor_output = self.actor_rollout_wg.update_actor(round_batch)
                            actor_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        
                            for k, v in actor_metrics.items():
                                metrics[f"round{round_idx+1}/{k}"] = v
                
                    from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_timing_metrics
                    round_data_metrics = compute_data_metrics(batch=round_batch, use_critic=self.use_critic)
                    round_timing_metrics = compute_timing_metrics(batch=round_batch, timing_raw=timing_raw)
                
                    for k, v in round_data_metrics.items():
                        metrics[f"round{round_idx+1}/{k}"] = v
                    for k, v in round_timing_metrics.items():
                        metrics[f"round{round_idx+1}/{k}"] = v
            
                logger.info(f"Round {round_idx + 1} update complete")
        
            metrics['refinement/total_rounds'] = total_rounds
            metrics['refinement/total_samples'] = sum(len(r) for r in all_rewards)
            metrics['refinement/overall_success_rate'] = info['overall_success_rate']
            metrics['refinement/lean4_timeout_total'] = info.get('total_lean4_timeout', 0)
            # Keep both fraction and percent metrics for clarity
            metrics['refinement/lean4_timeout_rate'] = info.get('overall_lean4_timeout_rate', 0.0)
            metrics['refinement/lean4_timeout_rate_percent'] = info.get('overall_lean4_timeout_rate_percent', metrics['refinement/lean4_timeout_rate'] * 100)
            metrics['refinement/interrupted_total'] = info.get('total_interrupted', 0)
            metrics['refinement/interrupted_rate_percent'] = info.get('overall_interrupted_rate', 0)
        
            logger.info(f"=" * 80)
            logger.info(f"Per-prompt refinement complete!")
            logger.info(f"  Total rounds: {total_rounds}")
        if merge_rounds_for_update:
            logger.info(f"  Update mode: MERGED (1 update with all rounds)")
        else:
            logger.info(f"  Update mode: SEPARATE ({total_rounds} updates)")
        logger.info(f"  Overall success rate: {info['overall_success_rate']:.1f}%")
        logger.info(f"  Lean4 timeout total: {info.get('total_lean4_timeout', 0)} "
                    f"({info.get('overall_lean4_timeout_rate', 0):.1f}%)")
        logger.info(f"  Interrupted total: {info.get('total_interrupted', 0)} "
                    f"({info.get('overall_interrupted_rate', 0):.1f}%)")
        logger.info(f"=" * 80)
        
        if DEBUG_FIRST_BATCH and debug_file:
            debug_file.write(f"\n{'='*80}\n")
            debug_file.write(f"[DEBUG COMPLETE]\n")
            debug_file.write(f"Total rounds: {total_rounds}\n")
            if merge_rounds_for_update:
                debug_file.write(f"Update mode: MERGED (1 update with all rounds)\n")
            else:
                debug_file.write(f"Update mode: SEPARATE ({total_rounds} updates)\n")
            debug_file.write(f"Overall success rate: {info['overall_success_rate']:.1f}%\n")
            debug_file.write(f"{'='*80}\n")
            debug_file.close()
            logger.info(f"Debug log closed")

    def _round_metrics(self, metrics: dict, decimal_places: int = 5) -> dict:
        """
        
        Args:
            metrics: original metrics dict
        
        Returns:
        """
        skip_round_keys = {'lr', 'min_lr', 'max_lr', 'learning_rate'}
        
        rounded_metrics = {}
        for key, value in metrics.items():
            should_skip = any(skip_key in key.lower() for skip_key in skip_round_keys)
            
            if isinstance(value, float) and not should_skip:
                rounded_metrics[key] = round(value, decimal_places)
            elif isinstance(value, dict):
                rounded_metrics[key] = self._round_metrics(value, decimal_places)
            else:
                rounded_metrics[key] = value
        return rounded_metrics
    
    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        # Use 'tracker' to avoid name collision with module-level logger
        tracker = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._first_refinement_batch_done = False  # Track if first batch debug has been done

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            val_metrics = self._round_metrics(val_metrics, decimal_places=5)
            tracker.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        import os
        if os.environ.get("PDB_MODE"):
            print("\n" + "="*60)
            print("[PDB] Entering interactive debugging in Ray TaskRunner")
            print("[PDB] You are at the start of the training loop")
            print("[PDB] Commands: c=continue, n=next line, s=step into, p <var>=print var")
            print("="*60 + "\n")
            import pdb; pdb.set_trace()

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                if os.environ.get("PDB_MODE") == "verbose":
                    print(f"\n[PDB-2] Batch loaded, shape: {batch.batch['input_ids'].shape}")
                    import pdb; pdb.set_trace()

                # ========== Per-Prompt Exemplar Refinement Branch ==========
                enable_per_prompt_refinement = self.config.algorithm.get('enable_per_prompt_refinement', False)
                if self.global_steps <= 1:
                     print(f"[DEBUG MAIN LOOP] enable_per_prompt_refinement={enable_per_prompt_refinement}")
                
                is_last_step = self.global_steps >= self.total_training_steps
                
                if enable_per_prompt_refinement:
                    # Use per-prompt exemplar refinement
                    logger.info("Using per-prompt exemplar refinement training step")
                    # _train_step_with_refinement already records per-round metrics
                    self._train_step_with_refinement(batch, metrics, timing_raw)
                    
                else:
                    gen_batch = self._get_gen_batch(batch)

                    # pass global_steps to trace
                    gen_batch.meta_info["global_steps"] = self.global_steps
                    gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                    with marked_timer("step", timing_raw):
                        # generate a batch
                        with marked_timer("gen", timing_raw, color="red"):
                            if not self.async_rollout_mode:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                            else:
                                gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)

                            timing_raw.update(gen_batch_output.meta_info["timing"])
                            gen_batch_output.meta_info.pop("timing", None)

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            if self.reward_fn is None:
                                raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                            with marked_timer("gen_max", timing_raw, color="purple"):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info["do_sample"] = False
                                if not self.async_rollout_mode:
                                    gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                                else:
                                    gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                                batch = batch.union(gen_baseline_output)
                                reward_baseline_tensor = self.reward_fn(batch)
                                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                batch.batch["reward_baselines"] = reward_baseline_tensor

                                del gen_baseline_batch, gen_baseline_output
                        # repeat to align with repeated responses in rollout
                        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                        batch = batch.union(gen_batch_output)

                        if "response_mask" not in batch.batch.keys():
                            batch.batch["response_mask"] = compute_response_mask(batch)
                        # Balance the number of valid tokens across DP ranks.
                        # NOTE: This usually changes the order of data in the `batch`,
                        # which won't affect the advantage calculation (since it's based on uid),
                        # but might affect the loss calculation (due to the change of mini-batching).
                        # TODO: Decouple the DP balancing and mini-batching.
                        if self.config.trainer.balance_batch:
                            self._balance_batch(batch, metrics=metrics)

                        # compute global_valid tokens
                        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                        with marked_timer("reward", timing_raw, color="yellow"):
                            # compute reward model score
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(data=batch, reward_fn=self.reward_fn)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            from verl.utils.debug.metrics import calculate_debug_metrics

                            metrics.update(calculate_debug_metrics(batch))

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout importance sampling weights centrally (once per batch)
                        # This corrects for mismatch between rollout policy and training policy
                        # Also computes mismatch metrics (KL, PPL, etc.)
                        batch, is_metrics = self.compute_rollout_importance_weights_and_add_to_batch(batch)
                        # IS and mismatch metrics already have mismatch/ prefix
                        metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)
                    
                    # collect metrics for normal training mode
                    metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                # Check if the conditions for saving a checkpoint are met.
                # The conditions include a mandatory condition (1) and
                # one of the following optional conditions (2/3/4):
                # 1. The save frequency is set to a positive value.
                # 2. It's the last training step.
                # 3. The current step number is a multiple of the save frequency.
                # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics (common for both branches)
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # Timing metrics are now logged to WandB/console via metrics dict
                # Detailed timing available in metrics: round1/timing_s/*, round2/timing_s/*
                
                metrics = self._round_metrics(metrics, decimal_places=5)
                
                # TODO: make a canonical logger that supports various backend
                tracker.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    
                    # Wait for all async save operations to complete before exiting
                    try:
                        from verl.utils.data_collection.save_successful_proofs import wait_for_pending_saves
                        logger.info("⏳ Waiting for all async proof save operations to complete...")
                        wait_for_pending_saves()
                        logger.info("✅ All proof saves completed successfully")
                    except Exception as e:
                        logger.warning(f"⚠️  Error waiting for async saves: {e}")
                    
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
