# Copyright 2025 Individual Contributor: Mert Unsal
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

from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager, RawRewardFn


@register("batch")
class BatchRewardManager(AbstractRewardManager):
    """
    A batch reward manager that computes rewards for a batch of data.

    Args:
        tokenizer (Tokenizer): The tokenizer to use for decoding the responses.
        num_examine (int): The number of responses to examine.
        compute_score (callable): The function to compute the rewards.
        reward_fn_key (str): The key to use for the reward function.
        reward_kwargs (dict): The keyword arguments to pass to the reward function.
    """

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score: RawRewardFn,
        reward_fn_key="data_source",
        max_resp_len=None,
        overlong_buffer_cfg=None,
        **reward_kwargs,
    ):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        self.max_resp_len = max_resp_len
        self.overlong_buffer_cfg = overlong_buffer_cfg
        self.reward_kwargs = reward_kwargs

        if self.overlong_buffer_cfg is not None:
            assert self.max_resp_len is not None, (
                f"max_resp_len must be provided if {overlong_buffer_cfg=}, but got None"
            )
            assert self.max_resp_len >= self.overlong_buffer_cfg.len, (
                "max_resp_len must be larger than overlong_buffer.len"
            )

    def verify(self, data):
        prompt_ids = data.batch["prompts"]
        response_ids = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]

        prompt_len = prompt_ids.shape[-1]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)

        responses_str = []
        is_truncateds = []
        for i in range(len(data)):
            valid_len = valid_response_lengths[i]
            valid_response_ids = response_ids[i][:valid_len]
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            responses_str.append(response_str)

            # Check for truncation (if last token is not EOS)
            if valid_len > 0:
                last_token_id = valid_response_ids[-1].item()
                # Hardcoded EOS tokens: 151645 and 151643
                eos_token_ids = [151645, 151643]
                is_truncated = last_token_id not in eos_token_ids
            else:
                is_truncated = False
            is_truncateds.append(is_truncated)

        ground_truths = [item.non_tensor_batch["reward_model"].get("ground_truth", None) for item in data]
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        rollout_reward_scores = data.non_tensor_batch.get("reward_scores", [{} for _ in range(len(data))])
        extras = data.non_tensor_batch.get("extra_info", [{} for _ in range(len(data))])

        for i in range(len(data)):
            extras[i]["rollout_reward_scores"] = rollout_reward_scores[i]

        scores = self.compute_score(
            data_sources=data_sources,
            solution_strs=responses_str,
            ground_truths=ground_truths,
            extra_infos=extras,
            is_truncateds=is_truncateds,
            **self.reward_kwargs,
        )

        return scores

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        prompt_ids = data.batch["prompts"]
        prompt_len = prompt_ids.shape[-1]
        attention_mask = data.batch["attention_mask"]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)
        data_sources = data.non_tensor_batch[self.reward_fn_key]

        scores = self.verify(data)
        rewards = []
        already_printed: dict[str, Any] = {}
        
        # Initialize counters for error statistics
        error_counts = defaultdict(int)
        total_samples = len(data)
        valid_samples = 0

        for i in range(len(data)):
            length = valid_response_lengths[i].item()
            score = scores[i]

            is_valid = True
            error_type = "none"
            
            if isinstance(score, dict):
                reward = score["score"]
                is_valid = score.get("valid", True)
                error_type = score.get("error_type", "none")
                
                # Add error stats to reward_extra_info for logging
                # We use 1.0/0.0 to allow Trainer to compute mean (which represents rate)
                reward_extra_info['error/batch_timeout'].append(1.0 if error_type == 'batch_timeout' else 0.0)
                reward_extra_info['error/server_error'].append(1.0 if error_type == 'server_error' else 0.0)
                reward_extra_info['error/timeout'].append(1.0 if error_type == 'timeout' else 0.0) # Lean4 timeout (valid)
                reward_extra_info['error/is_invalid'].append(1.0 if not is_valid else 0.0)
                
                # Fix KeyError: 'acc' and ensure we track success rate as 'lean4_success_rate'
                if "lean4_success_rate" not in score:
                    reward_extra_info["lean4_success_rate"].append(float(score.get("success", score.get("acc", 0.0))))

                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score
                # Default values for non-dict scores
                reward_extra_info['error/batch_timeout'].append(0.0)
                reward_extra_info['error/server_error'].append(0.0)
                reward_extra_info['error/timeout'].append(0.0)
                reward_extra_info['error/is_invalid'].append(0.0)
                reward_extra_info["lean4_success_rate"].append(score)

            # Update local counters
            if is_valid:
                valid_samples += 1
            else:
                error_counts[error_type] += 1

            # Filter out invalid samples (e.g. server errors)
            if not is_valid:
                data.batch["attention_mask"][i, prompt_len:] = 0
                
                # Log invalid sample
                data_source = data_sources[i]
                if already_printed.get(data_source, 0) < self.num_examine:
                    print(f"❌ [INVALID SAMPLE] Filtered out in BatchRewardManager")
                    print(f"   - error_type: {error_type}")
                    print(f"   - valid: {is_valid}")
                    print(f"   - reward: {reward}")

            # Apply overlong penalty if configured
            if self.overlong_buffer_cfg is not None and self.overlong_buffer_cfg.enable:
                overlong_buffer_len = self.overlong_buffer_cfg.len
                expected_len = self.max_resp_len - overlong_buffer_len
                exceed_len = length - expected_len
                overlong_penalty_factor = self.overlong_buffer_cfg.penalty_factor
                overlong_reward = min(-exceed_len / overlong_buffer_len * overlong_penalty_factor, 0)
                reward += overlong_reward
                if self.overlong_buffer_cfg.log:
                    reward_extra_info["overlong_reward"].append(overlong_reward)
                    reward_extra_info["overlong"].append(overlong_reward < 0)

            rewards.append(reward)
            reward_tensor[i, length - 1] = reward

            data_source = data_sources[i]
            if already_printed.get(data_source, 0) < self.num_examine:
                response_str = self.tokenizer.decode(data.batch["responses"][i][:length], skip_special_tokens=True)
                prompt_str = self.tokenizer.decode(data.batch["prompts"][i], skip_special_tokens=True)
                ground_truth = data[i].non_tensor_batch["reward_model"].get("ground_truth", None)
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                print("[score]", scores[i])
                already_printed[data_source] = already_printed.get(data_source, 0) + 1

        # Print Summary of Invalid Samples
        invalid_samples = total_samples - valid_samples
        if invalid_samples > 0:
            print(f"\n[BatchRewardManager Summary] Total: {total_samples} | Valid: {valid_samples} | Invalid: {invalid_samples}")
            print(f"   - Batch Timeout: {error_counts['batch_timeout']}")
            print(f"   - Server Errors: {error_counts['server_error']}")
            print(f"   - Other Invalid: {invalid_samples - error_counts['batch_timeout'] - error_counts['server_error']}")
            print(f"   ------------------------------------------")

        data.batch["acc"] = torch.tensor(rewards, dtype=torch.float32, device=prompt_ids.device)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor
