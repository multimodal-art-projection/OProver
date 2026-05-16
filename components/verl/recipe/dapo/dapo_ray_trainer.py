
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import os
import uuid
import logging
from collections import defaultdict
from copy import deepcopy
from pprint import pprint
from typing import Any, Dict, Tuple

import numpy as np
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    RayPPOTrainer,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.utils.reward_score.lean4_verifier import Lean4Verifier
from verl.utils.feedback import FeedbackManager
from verl.utils.reward_manager.refactored_exemplar_reward_manager import compute_rewards_with_refinement
from verl.utils.token_batch_utils import rebuild_batch_from_responses, create_batch_from_prompts, extract_responses_from_output
from verl.utils.profiler import marked_timer
from verl.utils.rollout_skip import RolloutSkip


def pad_and_concat(batches):
    """
    Concatenate a list of DataProto with padding for variable length tensors in the batch.
    """
    if not batches:
        return None
    if len(batches) == 1:
        return batches[0]

    # Identify max length for each key that has sequence dimension (dim 1)
    # We use the first batch keys as reference
    keys = batches[0].batch.keys()
    key_max_len = {}

    for key in keys:
        # Check if this key has variable length across batches
        max_len = 0
        needs_padding = False
        
        # Helper to get shape safely
        def get_shape(b, k):
            return b.batch[k].shape

        shapes = [get_shape(b, key) for b in batches]
        
        # Check dim 1
        if len(shapes[0]) >= 2:
             dim1_sizes = [s[1] for s in shapes]
             if len(set(dim1_sizes)) > 1:
                 max_len = max(dim1_sizes)
                 key_max_len[key] = max_len
    
    # Apply padding
    if key_max_len:
        for i in range(len(batches)):
            batch_td = batches[i].batch
            for key, max_len in key_max_len.items():
                tensor = batch_td[key]
                curr_len = tensor.shape[1]
                if curr_len < max_len:
                    diff = max_len - curr_len
                    # Pad
                    # F.pad pads from last dim.
                    if tensor.dim() == 2:
                         # (B, L) -> (0, diff)
                         batch_td[key] = torch.nn.functional.pad(tensor, (0, diff), value=0)
                    elif tensor.dim() == 3:
                         # (B, L, D) -> (0, 0, 0, diff)
                         batch_td[key] = torch.nn.functional.pad(tensor, (0, 0, 0, diff), value=0)
                    # Add more dims if necessary (e.g. 4D tensors?)
                    # Assuming mostly 2D (ids, mask) and 3D (logits/values)
    
    return DataProto.concat(batches)


class RayDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def _generate_with_refinement(self, batch: DataProto, timing_raw: dict) -> Tuple[DataProto, Dict[str, Any]]:
        """
        Generate data using iterative refinement (multi-round rollout with feedback).
        Returns:
            - DataProto containing all generated data from all rounds.
            - Dict containing refinement metrics (per-round success rates, etc.)
        """
        from typing import Tuple, Dict, Any
        max_rounds = self.config.algorithm.get('max_refinement_rounds', 3)
        exemplar_strategy = self.config.algorithm.get('exemplar_strategy', 'random')
        max_exemplars_per_prompt = self.config.algorithm.get('max_exemplars_per_prompt', 1)
        feedback_strategy = self.config.algorithm.get('feedback_strategy', 'per_rollout')
        include_timeout_as_feedback = self.config.algorithm.get('include_timeout_as_feedback', True)
        n_rollouts = self.config.actor_rollout_ref.rollout.n
        
        DEBUG_FIRST_BATCH = not self._first_refinement_batch_done
        debug_file = None
        
        if self.global_steps <= 1:
            print(f"[DEBUG DAPO] enable_per_prompt_refinement is ACTIVE. Step={self.global_steps}")
            print(f"[DEBUG DAPO] DEBUG_FIRST_BATCH={DEBUG_FIRST_BATCH}")

        if DEBUG_FIRST_BATCH:
            self._first_refinement_batch_done = True
            import os
            from datetime import datetime
            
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

        # Configure Verifier
        reward_kwargs = self.config.get('custom_reward_function', {}).get('reward_kwargs', {})
        server_port = reward_kwargs.get('server_port') or self.config.get('lean4_server_port', 8002)
        
        # Initialize Verifier (reused)
        if getattr(self, '_lean4_verifier', None) is None:
            print("Creating Lean4Verifier instance (will be reused)")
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
            # Keep runtime-tunable injection options in sync even when reusing the verifier instance.
            if 'max_heartbeats' in reward_kwargs:
                self._lean4_verifier.max_heartbeats = reward_kwargs.get('max_heartbeats', None)
        verifier = self._lean4_verifier
        
        # Initialize FeedbackManager
        feedback_manager = FeedbackManager(
            tokenizer=self.tokenizer,
            strategy=exemplar_strategy,
            max_feedbacks_per_sample=max_exemplars_per_prompt,
            include_timeout_as_feedback=include_timeout_as_feedback
        )
        
        # Extract prompt token ids
        original_prompt_token_ids = []
        for input_ids, attention_mask in zip(batch.batch['input_ids'], batch.batch['attention_mask']):
            valid_mask = attention_mask.bool()
            valid_ids = input_ids[valid_mask]
            original_prompt_token_ids.append(valid_ids)
            
        batch_size = len(original_prompt_token_ids)
        
        # Get formal statements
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

        # Define rollout function
        def rollout_fn(prompt_token_ids_list, exemplar_ids_list=None):
            # Create batch from token ids
            temp_batch = create_batch_from_prompts(
                prompts=prompt_token_ids_list,
                tokenizer=self.tokenizer,
                max_length=self.config.data.max_prompt_length
            )
            temp_batch.meta_info["global_steps"] = self.global_steps
            
            # Add exemplars if present
            if exemplar_ids_list is not None: # Always call to handle truncation if needed
                from verl.utils.token_batch_utils import add_exemplar_feedback_to_batch
                temp_batch = add_exemplar_feedback_to_batch(
                    batch=temp_batch,
                    exemplar_feedback_ids_list=exemplar_ids_list if exemplar_ids_list else [None] * len(temp_batch),
                    tokenizer=self.tokenizer,
                    max_prompt_length=self.config.data.max_prompt_length,
                    truncation=self.config.data.truncation
                )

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
            if getattr(self, 'async_rollout_mode', False):
                temp_output = self.async_rollout_manager.generate_sequences(temp_batch)
            else:
                temp_output = self.actor_rollout_wg.generate_sequences(temp_batch)
                
            # Check if log probs are available/requested
            return_log_probs = self.config.actor_rollout_ref.rollout.get("calculate_log_probs", False)
            
            if return_log_probs:
                responses, response_ids, log_probs = extract_responses_from_output(
                    temp_output, self.tokenizer, return_token_ids=True, return_log_probs=True
                )
                
                # Extract truncated prompts for accurate reconstruction
                truncated_prompts = []
                for input_ids, attention_mask in zip(temp_batch.batch['input_ids'], temp_batch.batch['attention_mask']):
                    valid_mask = attention_mask.bool()
                    truncated_prompts.append(input_ids[valid_mask])
                    
                interrupted = temp_output.non_tensor_batch.get("interrupted", None)
                return responses, response_ids, log_probs, truncated_prompts, interrupted
            else:
                responses, response_ids = extract_responses_from_output(temp_output, self.tokenizer, return_token_ids=True)
                
                # Extract truncated prompts for accurate reconstruction
                truncated_prompts = []
                for input_ids, attention_mask in zip(temp_batch.batch['input_ids'], temp_batch.batch['attention_mask']):
                    valid_mask = attention_mask.bool()
                    truncated_prompts.append(input_ids[valid_mask])
                    
                interrupted = temp_output.non_tensor_batch.get("interrupted", None)
                return responses, response_ids, truncated_prompts, interrupted

        # Run refinement
        with marked_timer("per_prompt_refinement", timing_raw, "magenta"):
            # Check saving config
            save_proofs_freq = self.config.trainer.get("save_proofs_freq", 
                                                     self.config.trainer.get("save_freq", 50))
            should_save = (self.global_steps % save_proofs_freq == 0) or (self.global_steps == 1)
            save_successful_dir = self.config.trainer.get("save_successful_proofs_dir") if should_save else None
            save_all_dir = self.config.trainer.get("save_all_proofs_dir") if should_save else None
            # save_all_dir = None # Disable save all

            all_rewards, _, all_response_ids, all_prompts_data, info_dict, all_log_probs = compute_rewards_with_refinement(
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
                chunk_size_prompts=reward_kwargs.get('chunk_size_prompts', 8)
            )
            
            if DEBUG_FIRST_BATCH and debug_file:
                total_rounds = len(all_rewards)
                all_responses = info_dict.get('all_responses', []) # Need to ensure this is available or reconstruct
                
                # Check if we can use the helper method from base class
                if hasattr(self, '_write_first_batch_debug_info'):
                    for round_idx in range(total_rounds):
                        round_rewards = all_rewards[round_idx]
                        round_response_ids = all_response_ids[round_idx]
                        round_prompt_token_ids, round_exemplar_ids, round_verify_results = all_prompts_data[round_idx]
                        
                        # Reconstruct responses text if needed
                        if round_idx < len(all_responses):
                            round_responses = all_responses[round_idx]
                        else:
                            # Fallback decode
                            round_responses = [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in round_response_ids]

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
                            info=info_dict
                        )
                
                debug_file.write(f"\n{'='*80}\n")
                debug_file.write(f"[DEBUG COMPLETE]\n")
                debug_file.write(f"Total rounds: {total_rounds}\n")
                debug_file.close()
                print(f"[DEBUG DAPO] Debug log closed.")
            
        # Extract metrics
        refinement_metrics = {}
        refinement_metrics["refinement/total_rounds"] = info_dict.get('total_rounds', 0)
        # NOTE: `overall_lean4_timeout_rate` is a fraction in [0, 1]
        refinement_metrics["refinement/lean4_timeout_rate"] = info_dict.get('overall_lean4_timeout_rate', 0.0)
        refinement_metrics["refinement/lean4_timeout_rate_percent"] = info_dict.get('overall_lean4_timeout_rate', 0.0) * 100
        
        # Per-round metrics
        per_round_stats = info_dict.get('per_round_stats', [])
        prev_success_rate = None
        
        for i, r_stats in enumerate(per_round_stats):
            r_num = r_stats['round']
            # Use 'roundX' prefix to match reference log style
            prefix = f"round{r_num}"
            
            # Basic stats
            # `success_rate` is stored as percent in info_dict; convert to fraction for logging consistency
            refinement_metrics[f"{prefix}/lean4_success_rate"] = r_stats.get('success_rate', 0.0) / 100.0
            refinement_metrics[f"{prefix}/lean4_success_count"] = r_stats.get('success_count', 0)
            refinement_metrics[f"{prefix}/lean4_timeout_count"] = r_stats.get('lean4_timeout_count', 0)
            # `lean4_timeout_rate` is stored as fraction in info_dict; keep it as fraction here too
            refinement_metrics[f"{prefix}/lean4_timeout_rate"] = r_stats.get('lean4_timeout_rate', 0.0)
            refinement_metrics[f"{prefix}/lean4_timeout_rate_percent"] = r_stats.get('lean4_timeout_rate', 0.0) * 100
            refinement_metrics[f"{prefix}/total"] = r_stats.get('total', 0)

            # ------------------------------------------------------------
            # Error type breakdown (to diagnose why "timeouts/failures" happen)
            # This uses raw verify_results, not reward-based heuristics.
            # ------------------------------------------------------------
            try:
                if r_num <= len(all_prompts_data):
                    _, _, round_verify_results = all_prompts_data[r_num - 1]
                    round_total = len(round_verify_results)
                    if round_total > 0:
                        err_counts = {}
                        for v in round_verify_results:
                            et = v.get("error_type", "unknown")
                            err_counts[et] = err_counts.get(et, 0) + 1

                        # Key categories we care about operationally
                        http_timeout_count = err_counts.get("http_timeout", 0)
                        server_error_count = err_counts.get("server_error", 0)
                        batch_timeout_count = err_counts.get("batch_timeout", 0)
                        extraction_error_count = err_counts.get("extraction_error", 0)
                        exception_count = err_counts.get("exception", 0)
                        unknown_count = err_counts.get("unknown", 0)

                        refinement_metrics[f"{prefix}/http_timeout_count"] = http_timeout_count
                        refinement_metrics[f"{prefix}/http_timeout_rate"] = http_timeout_count / round_total
                        refinement_metrics[f"{prefix}/server_error_count"] = server_error_count
                        refinement_metrics[f"{prefix}/server_error_rate"] = server_error_count / round_total
                        refinement_metrics[f"{prefix}/batch_timeout_count"] = batch_timeout_count
                        refinement_metrics[f"{prefix}/batch_timeout_rate"] = batch_timeout_count / round_total
                        refinement_metrics[f"{prefix}/extraction_error_count"] = extraction_error_count
                        refinement_metrics[f"{prefix}/extraction_error_rate"] = extraction_error_count / round_total
                        refinement_metrics[f"{prefix}/exception_count"] = exception_count
                        refinement_metrics[f"{prefix}/exception_rate"] = exception_count / round_total
                        refinement_metrics[f"{prefix}/unknown_error_count"] = unknown_count
                        refinement_metrics[f"{prefix}/unknown_error_rate"] = unknown_count / round_total
            except Exception:
                # Never let diagnostics break training
                pass
            
            # Mean reward for this round
            if r_num <= len(all_rewards):
                r_rewards = all_rewards[r_num-1]
                avg_reward = sum(r_rewards) / len(r_rewards) if r_rewards else 0.0
                refinement_metrics[f"{prefix}/reward/mean"] = avg_reward
                refinement_metrics[f"{prefix}/reward/total"] = len(r_rewards)
                
                # Calculate format correct count (assuming reward >= format_score means format correct)
                # This is an approximation if exact format status isn't passed back
                format_score = 0.2 # Default from config
                format_correct = sum(1 for r in r_rewards if r >= format_score)
                refinement_metrics[f"{prefix}/format_correct_count"] = format_correct
                refinement_metrics[f"{prefix}/format_correct_rate"] = format_correct / len(r_rewards) if r_rewards else 0.0

            # Data length stats for this round
            if r_num <= len(all_response_ids):
                r_resp_ids = all_response_ids[r_num-1]
                resp_lens = [len(ids) for ids in r_resp_ids]
                if resp_lens:
                    refinement_metrics[f"{prefix}/data/response_length_mean"] = sum(resp_lens) / len(resp_lens)
                    refinement_metrics[f"{prefix}/data/response_length_max"] = max(resp_lens)
                    refinement_metrics[f"{prefix}/data/response_length_min"] = min(resp_lens)
            
            # Improvement metrics
            current_success_rate = refinement_metrics[f"{prefix}/lean4_success_rate"]
            if prev_success_rate is not None:
                improvement = current_success_rate - prev_success_rate
                rel_improvement = improvement / prev_success_rate if prev_success_rate > 0 else 0.0
                refinement_metrics[f"{prefix}/lean4_improvement"] = improvement
                refinement_metrics[f"{prefix}/lean4_relative_improvement"] = rel_improvement
                
                # Last round improvement is overall improvement
                if i == len(per_round_stats) - 1:
                    refinement_metrics["refinement/overall_lean4_improvement"] = improvement
                    refinement_metrics["refinement/overall_lean4_relative_improvement"] = rel_improvement
            
            prev_success_rate = current_success_rate

        # Compute merged/ summary metrics across all rounds
        total_samples = sum(len(r) for r in all_rewards)
        all_rewards_flat = [r for round_rewards in all_rewards for r in round_rewards]
        all_verify_results_flat = []
        for round_prompts in all_prompts_data:
            _, _, round_verify = round_prompts
            all_verify_results_flat.extend(round_verify)
        
        if total_samples > 0:
            # Reward metrics
            refinement_metrics["merged/reward/mean"] = sum(all_rewards_flat) / total_samples
            success_count = sum(1 for r in all_rewards_flat if r == 1.0)
            refinement_metrics["merged/reward/success_rate"] = success_count / total_samples
            refinement_metrics["merged/reward/total"] = total_samples
            
            # Lean4 success metrics
            lean4_success_count = sum(1 for v in all_verify_results_flat if v.get('success', False))
            refinement_metrics["merged/lean4_success_count"] = lean4_success_count
            refinement_metrics["merged/lean4_success_rate"] = lean4_success_count / total_samples
            
            # Timeout metrics
            lean4_timeout_count = sum(1 for v in all_verify_results_flat if v.get('error_type') == 'timeout')
            refinement_metrics["merged/lean4_timeout"] = lean4_timeout_count
            refinement_metrics["merged/lean4_timeout_rate"] = lean4_timeout_count / total_samples

            # Format correct metrics
            format_score = 0.2  # Default format score
            format_correct_count = sum(1 for r in all_rewards_flat if r >= format_score)
            refinement_metrics["merged/format_correct_count"] = format_correct_count
            refinement_metrics["merged/format_correct_rate"] = format_correct_count / total_samples

        # Merge all rounds
        merged_prompt_token_ids = []
        merged_exemplar_ids = []
        merged_response_ids = []
        merged_rewards = []
        merged_verify_results = []
        merged_formal_statements = []
        merged_log_probs = []
        
        total_rounds = len(all_rewards)
        for round_idx in range(total_rounds):
            round_prompt_token_ids, round_exemplar_ids, round_verify_results = all_prompts_data[round_idx]
            
            merged_prompt_token_ids.extend(round_prompt_token_ids)
            merged_exemplar_ids.extend(round_exemplar_ids)
            merged_response_ids.extend(all_response_ids[round_idx])
            merged_rewards.extend(all_rewards[round_idx])
            merged_verify_results.extend(round_verify_results)
            if round_idx < len(all_log_probs):
                merged_log_probs.extend(all_log_probs[round_idx])
            
            # Extend metadata
            if 'formal_statement' in batch.non_tensor_batch:
                stmts = batch.non_tensor_batch['formal_statement']
                for stmt in stmts:
                    merged_formal_statements.extend([stmt] * n_rollouts)
            elif 'lean_code' in batch.non_tensor_batch:
                codes = batch.non_tensor_batch['lean_code']
                for code in codes:
                    merged_formal_statements.extend([code] * n_rollouts)

        # Generate consistent UIDs
        import uuid
        base_uids = [str(uuid.uuid4()) for _ in range(batch_size)]
        rollout_uids = []
        for i in range(batch_size):
            for _ in range(n_rollouts):
                rollout_uids.append(base_uids[i])
        merged_uids = rollout_uids * total_rounds

        # Rebuild batch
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
        
        # Fix metadata and populate DAPO specific fields
        if merged_formal_statements:
            merged_batch.non_tensor_batch['formal_statement'] = np.array(merged_formal_statements, dtype=object)
            merged_batch.non_tensor_batch['lean_code'] = np.array(merged_formal_statements, dtype=object)

        # Sort by UID to ensure all rounds for the same prompt are contiguous
        # This is CRITICAL for compute_advantage when merge_rounds=True, as it expects
        # rollouts for the same prompt to be grouped together.
        if self.config.algorithm.get('merge_rounds_for_update', False):
            uids = merged_batch.non_tensor_batch['uid']
            # Use stable sort to preserve Round order (R1 < R2 < ...) within same UID
            sort_indices = np.argsort(uids, kind='stable')
            merged_batch = merged_batch[sort_indices]
            
        # Populate fields required by DAPO filter
        # DAPO filters using 'lean4_success_rate' which usually comes from RewardManager
        # Since we bypass RM, we must populate it from verify_results
        lean4_success_rates = []
        for r in merged_verify_results:
            # Strictly use binary success (1.0 or 0.0) for this metric name
            # Note: The actual reward (including format score 0.2) is stored in 'merged_rewards'
            # and passed to token_level_scores below.
            is_success = 1.0 if r.get('success', False) else 0.0
            lean4_success_rates.append(is_success)
            
        merged_batch.non_tensor_batch['lean4_success_rate'] = np.array(lean4_success_rates)
        
        # Also populate token_level_scores if not present (rebuild usually does it but check)
        if "token_level_scores" not in merged_batch.batch:
             merged_batch.batch["token_level_scores"] = torch.tensor(merged_rewards, dtype=torch.float32)

        return merged_batch, refinement_metrics

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self.gen_steps = 0
        self._first_refinement_batch_done = False # Track if first batch debug has been done

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        self.gen_steps += 1
        last_val_metrics = None

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        accumulated_metrics = {}

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                # metrics = {} # Move this inside the condition where we actually use it or accumulate
                # Reset per-step metrics but keep accumulated ones if we are building a batch
                current_step_metrics = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                num_gen_batches += 1
                
                # Check for refinement mode
                enable_per_prompt_refinement = self.config.algorithm.get('enable_per_prompt_refinement', False)
                is_last_step = self.global_steps >= self.total_training_steps
                
                if enable_per_prompt_refinement:
                    # Use refinement generator
                    # This replaces the standard generation + repeat + reward computation block
                    # Refinement handles generation (multiple rounds), verification (reward), and batch construction
                    with marked_timer("step", timing_raw):
                        new_batch, refinement_metrics = self._generate_with_refinement(new_batch, timing_raw)
                    
                    # NOTE: _generate_with_refinement already computes rewards and builds token_level_scores
                    # so we don't need to call self.reward_fn again unless for specific metadata
                    # It also sets 'lean4_success_rate' for DAPO filtering
                    
                    # Ensure token_level_rewards is initialized (needed for KL penalty)
                    if "token_level_rewards" not in new_batch.batch:
                         new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]
                    
                    # Log refinement metrics - Accumulate them since we might skip update
                    if refinement_metrics:
                        # Also update the 'main' metrics (representing the latest/current attempt)
                        accumulated_metrics.update(refinement_metrics)

                else:
                    # Standard generation logic
                    # pop those keys for generation
                    if "multi_modal_data" in new_batch.non_tensor_batch.keys():
                        gen_batch = new_batch.pop(
                            batch_keys=["input_ids", "attention_mask", "position_ids"],
                            non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                        )
                    else:
                        gen_batch = new_batch.pop(
                            batch_keys=["input_ids", "attention_mask", "position_ids"],
                            non_tensor_batch_keys=["raw_prompt_ids"],
                        )
                    gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
    
                    with marked_timer("step", timing_raw):
                        # generate a batch
                        with marked_timer("gen", timing_raw, "red"):
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                            timing_raw.update(gen_batch_output.meta_info["timing"])
                            gen_batch_output.meta_info.pop("timing", None)
    
                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            with marked_timer("gen_max", timing_raw, "red"):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info["do_sample"] = False
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
    
                                new_batch = new_batch.union(gen_baseline_output)
                                reward_baseline_tensor = self.reward_fn(new_batch)
                                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)
    
                                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))
    
                                new_batch.batch["reward_baselines"] = reward_baseline_tensor
    
                                del gen_baseline_batch, gen_baseline_output
    
                        new_batch.non_tensor_batch["uid"] = np.array(
                            [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                        )
                        # repeat to align with repeated responses in rollout
                        new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                        new_batch = new_batch.union(gen_batch_output)
    
                        with marked_timer("reward", timing_raw, "yellow"):
                            # compute scores. Support both model and function-based.
                            # We first compute the scores using reward model. Then, we call reward_fn to combine
                            # the results from reward model and rule-based results.
                            if self.use_rm:
                                # we first compute reward model score
                                reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                                new_batch = new_batch.union(reward_tensor)
    
                        # we combine with rule-based rm
                        # Ensure ground_truth is set for RewardManager (mapping from formal_statement)
                        if "ground_truth" not in new_batch.non_tensor_batch:
                            if "formal_statement" in new_batch.non_tensor_batch:
                                new_batch.non_tensor_batch["ground_truth"] = new_batch.non_tensor_batch["formal_statement"]
                            elif "lean_code" in new_batch.non_tensor_batch:
                                new_batch.non_tensor_batch["ground_truth"] = new_batch.non_tensor_batch["lean_code"]

                        reward_extra_infos_dict: dict[str, list]
                        try:
                            reward_result = self.reward_fn(new_batch, return_dict=True)
                            reward_tensor = reward_result["reward_tensor"]
                            reward_extra_infos_dict = reward_result.get("reward_extra_info", {})
                        except Exception as e:
                            print(f"Error in reward_fn: {e}")
                            reward_tensor = self.reward_fn(new_batch)
                            reward_extra_infos_dict = {}
    
                            new_batch.batch["token_level_scores"] = reward_tensor
    
                            if reward_extra_infos_dict:
                                new_batch.non_tensor_batch.update(
                                    {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                                )
    
                        # compute rewards. apply_kl_penalty if available
                        # NOTE: apply_kl_penalty requires response_mask, old_log_prob, ref_log_prob
                        # which are computed after filtering. So we just init token_level_rewards here.
                        new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                # Initialize reward_extra_infos_dict for logging (may not be set in refinement mode)
                reward_extra_infos_dict = {}
                
                if not self.config.algorithm.filter_groups.enable:
                    batch = new_batch
                    # Count unique prompts for non-filter mode
                    unique_uids = set(new_batch.non_tensor_batch["uid"])
                    num_prompt_in_batch = len(unique_uids)
                else:  # NOTE: When prompts after filtering is less than train batch size,
                    # we skip to the next generation batch
                    metric_name = self.config.algorithm.filter_groups.metric
                    if metric_name == "seq_final_reward":
                        # Turn to numpy for easier filtering
                        new_batch.non_tensor_batch["seq_final_reward"] = (
                            new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                        )
                    elif metric_name == "seq_reward":
                        new_batch.non_tensor_batch["seq_reward"] = (
                            new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                        )
                    elif metric_name == "lean4_success_rate":
                        # Already populated by DAPORewardManager
                        pass

                    # Collect the sequence reward for each trajectory
                    prompt_uid2metric_vals = defaultdict(list)
                    for uid, metric_val in zip(
                        new_batch.non_tensor_batch["uid"], new_batch.non_tensor_batch[metric_name], strict=True
                    ):
                        prompt_uid2metric_vals[uid].append(metric_val)

                    # === DEBUG INFO START ===
                    print(f"\n[DAPO Filter Debug] Metric: {metric_name}")
                    total_prompts = len(prompt_uid2metric_vals)
                    std_zero_count = 0
                    std_positive_count = 0
                    all_zeros_count = 0
                    all_ones_count = 0
                    
                    for i, (uid, vals) in enumerate(prompt_uid2metric_vals.items()):
                        std = np.std(vals)
                        if std == 0:
                            std_zero_count += 1
                            if all(v == 0 for v in vals):
                                all_zeros_count += 1
                            elif all(v == 1 for v in vals):
                                all_ones_count += 1
                        else:
                            std_positive_count += 1

                    print(f"[DAPO Filter Debug] Statistics:")
                    print(f"  Generation Attempts (this update): {num_gen_batches}")
                    print(f"  Total Prompts: {total_prompts}")
                    print(f"  Kept (std > 0): {std_positive_count}")
                    print(f"  Filtered (std == 0): {std_zero_count}")
                    print(f"    - All Failures (0.0): {all_zeros_count}")
                    print(f"    - All Successes (1.0): {all_ones_count}")
                    print(f"    - Other Constant: {std_zero_count - all_zeros_count - all_ones_count}")
                    # === DEBUG INFO END ===

                    prompt_uid2metric_std = {}
                    for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                        prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                    kept_prompt_uids = [
                        uid
                        for uid, std in prompt_uid2metric_std.items()
                        if std > 0 or len(prompt_uid2metric_vals[uid]) == 1
                    ]
                    num_prompt_in_batch += len(kept_prompt_uids)

                    kept_traj_idxs = []
                    for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                        if traj_from_prompt_uid in kept_prompt_uids:
                            kept_traj_idxs.append(idx)

                    new_batch = new_batch[kept_traj_idxs]
                    
                    # Remove 'global_token_num' from meta_info if present to avoid conflict during concat
                    if 'global_token_num' in new_batch.meta_info:
                        new_batch.meta_info.pop('global_token_num')

                    if len(new_batch) > 0:
                        batch = new_batch if batch is None else pad_and_concat([batch, new_batch])
                    elif batch is None:
                        pass

                    prompt_bsz = self.config.data.train_batch_size
                    if num_prompt_in_batch < prompt_bsz:
                        print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                        max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                        if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                            print(f"{num_gen_batches=}. Keep generating...")
                            self.gen_steps += 1
                            continue
                        elif max_num_gen_batches > 0 and num_gen_batches >= max_num_gen_batches:
                            if batch is None:
                                print(f"{num_gen_batches=}. Batch is None (all filtered). Skipping this update.")
                                continue

                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            cur_bsz = len(batch)
                            if cur_bsz < traj_bsz:
                                missing = traj_bsz - cur_bsz
                                idx_tensor = torch.randint(0, cur_bsz, (missing,), device="cpu")
                                idx_list = idx_tensor.tolist()
                                pad_proto = batch[idx_list]
                                batch = DataProto.concat([batch, pad_proto])
                            batch = batch[:traj_bsz]
                            print(f"{num_gen_batches=}. Sample from existing data...")
                        else:
                            raise ValueError(
                                f"{num_gen_batches=} >= {max_num_gen_batches=}."
                                + " Generated too many. Please check if your data are too difficult."
                                + " You could also try set max_num_gen_batches=0 to enable endless trials."
                            )
                    else:
                        # Align the batch
                        if self.config.algorithm.get('enable_per_prompt_refinement', False) and \
                           self.config.algorithm.get('merge_rounds_for_update', False):
                            # When merging rounds, the batch size is naturally larger (prompts * rollouts * rounds).
                            # We need to slice based on unique prompts (UIDs) rather than fixed size.
                            target_prompts = self.config.data.train_batch_size
                            uids = batch.non_tensor_batch['uid']
                            
                            current_prompts = 0
                            cutoff_idx = len(batch)
                            last_uid = None
                            
                            # Find the index where we exceed target_prompts
                            for idx, uid in enumerate(uids):
                                if uid != last_uid:
                                    current_prompts += 1
                                    last_uid = uid
                                if current_prompts > target_prompts:
                                    cutoff_idx = idx
                                    break
                            
                            batch = batch[:cutoff_idx]
                        else:
                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            batch = batch[:traj_bsz]

                # === Updating === (moved outside filter branch)
                # Skip update if batch is None (can happen when all data is filtered)
                if batch is None:
                    print("Warning: batch is None, skipping update step")
                    continue

                batch.batch["response_mask"] = compute_response_mask(batch)

                # Balance the number of valid tokens across DP ranks.
                # NOTE: This usually changes the order of data in the `batch`,
                # which won't affect the advantage calculation (since it's based on uid),
                # but might affect the loss calculation (due to the change of mini-batching).
                # TODO: Decouple the DP balancing and mini-batching.
                if self.config.trainer.balance_batch:
                    self._balance_batch(batch, metrics=current_step_metrics)

                # compute global_valid tokens
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                # recompute old_log_probs
                with marked_timer("old_log_prob", timing_raw, "blue"):
                    old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                    entropys = old_log_prob.batch["entropys"]
                    response_masks = batch.batch["response_mask"]
                    loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                    entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                    old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                    current_step_metrics.update(old_log_prob_metrics)
                    old_log_prob.batch.pop("entropys")
                    batch = batch.union(old_log_prob)

                if self.use_reference_policy:
                    # compute reference log_prob
                    with marked_timer("ref", timing_raw, "olive"):
                        ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                        batch = batch.union(ref_log_prob)

                if self.config.algorithm.use_kl_in_reward:
                    batch, kl_metrics = apply_kl_penalty(
                        batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                    )
                    current_step_metrics.update(kl_metrics)

                # compute values
                if self.use_critic:
                    with marked_timer("values", timing_raw, "cyan"):
                        values = self.critic_wg.compute_values(batch)
                        batch = batch.union(values)

                # Compute rollout IS weights and mismatch metrics (inherited from RayPPOTrainer)
                batch, is_metrics = self.compute_rollout_importance_weights_and_add_to_batch(batch)
                # IS and mismatch metrics already have mismatch/ prefix
                current_step_metrics.update(is_metrics)

                with marked_timer("adv", timing_raw, "brown"):
                    # compute advantages, executed on the driver process
                    norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                    # Set global_steps in meta_info for dynamic scheduling (e.g., PKPO k annealing)
                    batch.meta_info["global_steps"] = self.global_steps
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
                    with marked_timer("update_critic", timing_raw, "pink"):
                        critic_output = self.critic_wg.update_critic(batch)
                    critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                    current_step_metrics.update(critic_output_metrics)

                # implement critic warmup
                if self.config.trainer.critic_warmup <= self.global_steps:
                    # update actor
                    with marked_timer("update_actor", timing_raw, "red"):
                        actor_output = self.actor_rollout_wg.update_actor(batch)
                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    current_step_metrics.update(actor_output_metrics)

                # Log rollout generations if enabled
                rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                if rollout_data_dir:
                    self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, "green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    current_step_metrics.update(val_metrics)

                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", timing_raw, "green"):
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

                # collect metrics
                data_metrics = compute_data_metrics(batch=batch, use_critic=self.use_critic)
                timing_metrics = compute_timing_metrics(batch=batch, timing_raw=timing_raw)
                
                # Add 'merged/' prefix if in refinement mode to match log style
                if enable_per_prompt_refinement:
                    data_metrics = {f"merged/{k}": v for k, v in data_metrics.items()}
                    timing_metrics = {f"merged/{k}": v for k, v in timing_metrics.items()}
                
                # Merge accumulated metrics (e.g. from refinement) with current step metrics
                current_step_metrics.update(accumulated_metrics)
                current_step_metrics.update(data_metrics)
                current_step_metrics.update(timing_metrics)
                
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                throughout_metrics = compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus)
                if enable_per_prompt_refinement:
                    throughout_metrics = {f"merged/{k}": v for k, v in throughout_metrics.items()}
                current_step_metrics.update(throughout_metrics)
                timing_raw = defaultdict(float)  # clear timing

                current_step_metrics["train/num_gen_batches"] = num_gen_batches
                batch = None
                num_prompt_in_batch = 0
                num_gen_batches = 0
                accumulated_metrics = {}

                # TODO: make a canonical logger that supports various backend
                logger.log(data=current_step_metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
                self.gen_steps += 1
        # check if last step checkpint exists
        checkpoint_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        if not os.path.exists(checkpoint_dir):
            # save last step checkpoint
            timing_raw = defaultdict(float)
            with marked_timer("save_checkpoint", timing_raw, "green"):
                self._save_checkpoint()
            metrics = {f"timing/{k}": v for k, v in timing_raw.items()}
            logger.log(data=metrics, step=self.global_steps)
