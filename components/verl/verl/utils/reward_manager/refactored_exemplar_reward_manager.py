#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Refactored Exemplar Reward Manager for GRPO

This module orchestrates the entire iterative refinement workflow:
1. Dataset provides base prompts (with RAG)
2. Rollout generates responses
3. Verifier validates responses
4. FeedbackManager collects failures and selects exemplars
5. Chat template utils insert feedback into prompts
6. Repeat for multiple rounds

Key improvements over old version:
- Clean separation of concerns (each module has one job)
- No global state (everything passed through function arguments)
- Proper chat template handling (special tokens preserved)
- Easy to test and debug
- Thread-safe and distributed-friendly
"""

import torch
import logging
import os
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Callable

from verl.utils.reward_score.lean4_verifier import Lean4Verifier
from verl.utils.feedback import FeedbackManager
from verl.utils.data_collection import save_successful_proofs, save_all_proofs_with_verification
from verl.utils.profiler.performance import marked_timer
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


def compute_rewards_with_refinement(
    prompt_token_ids: List[torch.Tensor],
    formal_statements: List[str],
    tokenizer,
    rollout_fn: Callable,
    verifier: Lean4Verifier,
    feedback_manager: FeedbackManager,
    n_rollouts: int = 8,
    max_rounds: int = 3,
    # Backward compatibility
    ground_truths: List[str] = None,
    # New: save successful proofs
    save_successful_dir: Optional[str] = None,
    save_all_dir: Optional[str] = None,
    global_step: int = 0,
    # New: timing statistics
    timing_raw: Optional[Dict[str, float]] = None,
    # New: feedback strategy
    feedback_strategy: str = "per_rollout",
    # New: micro-batch chunking
    chunk_size_prompts: int = 8
) -> Tuple[List[List[float]], List[List[str]], List[List[List[int]]], List[Tuple], Dict, List[List[Optional[torch.Tensor]]]]:
    """
    Main function for multi-round iterative refinement with per-prompt exemplars.
    
    This orchestrates the entire workflow:
    
    Round 1:
      1. Rollout with base prompts (from dataset, with RAG)
      2. Verify all responses using Lean4Verifier
      3. Collect failures per prompt using FeedbackManager
      4. Select best exemplar per prompt using FeedbackManager
      5. Encode exemplars into token IDs using FeedbackManager
    
    Round 2+:
      1. Insert exemplar feedback into prompts using chat_template_utils
      2. Rollout with enhanced prompts
      3. Verify, collect, select (same as Round 1)
      4. Repeat until max_rounds or no more failures
    
    Key features:
    - Each prompt has its own exemplar (per-prompt refinement)
    - GRPO compatible: n responses per prompt for within-group comparison
    - Proper chat template handling: feedback inserted before closing tokens
    - No global state: all state passed through function arguments
    - Returns data for each round separately (for independent model updates)
    
    Args:
        prompt_token_ids: List of prompt token IDs from dataset (already encoded with RAG)
        formal_statements: List of formal theorem statements (for verification)
        tokenizer: Tokenizer instance (for encoding feedback)
        rollout_fn: Rollout function that takes (prompt_ids_list, optional_feedback_ids_list) -> responses
        verifier: Lean4Verifier instance (for proof verification)
        feedback_manager: FeedbackManager instance (for failure collection and exemplar selection)
        n_rollouts: Number of responses per prompt (for GRPO)
        max_rounds: Maximum refinement rounds
        ground_truths: (Deprecated) Use formal_statements instead
        feedback_strategy: "per_rollout" (each rollout sees its own error) or "per_prompt" (all rollouts see same exemplar)
    
    Returns:
        Tuple of:
        - all_rounds_rewards: List[List[float]] - Rewards for each round
        - all_rounds_responses: List[List[str]] - Responses for each round (for logging)
        - all_rounds_response_ids: List[List[List[int]]] - Response token IDs for each round
        - all_rounds_prompts: List[Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]]
                             - (prompt_ids, feedback_ids) for each round
        - info_dict: Dict with statistics
        - all_rounds_log_probs: List[List[Optional[torch.Tensor]]] - Log probs for each round (if computed)
    
    Example:
        verifier = Lean4Verifier(server_port=8002)
        feedback_manager = FeedbackManager(tokenizer, strategy='error_count')
        
        rewards, responses, response_ids, prompts, info, log_probs = compute_rewards_with_refinement(
            prompt_token_ids=dataset_prompts,
            formal_statements=formal_stmts,
            tokenizer=tokenizer,
            rollout_fn=my_rollout_fn,
            verifier=verifier,
            feedback_manager=feedback_manager,
            n_rollouts=8,
            max_rounds=3
        )
    """
    # Backward compatibility
    if formal_statements is None and ground_truths is not None:
        formal_statements = ground_truths
    
    batch_size = len(prompt_token_ids)
    
    # Storage for all rounds
    all_rounds_rewards = []
    all_rounds_responses = []
    all_rounds_response_ids = []
    all_rounds_prompts = []
    all_rounds_log_probs = [] # Store log probs
    per_round_timeout_stats = []
    
    # Per-prompt exemplar feedback token IDs (None initially)
    current_exemplar_ids = [None] * batch_size
    
    for round_num in range(1, max_rounds + 1):
        logger.info("=" * 80)
        logger.info(f"Round {round_num}/{max_rounds} starting...")
        logger.info("=" * 80)
        
        # ============================================================
        # Step 1: Prepare prompts for this round
        # ============================================================
        current_prompt_ids = prompt_token_ids
        
        if round_num == 1:
            logger.info(f"Round 1: Using base prompts from dataset (with RAG)")
        else:
            feedback_count = sum(1 for f in current_exemplar_ids if f is not None)
            logger.info(f"Round {round_num}: Will insert {feedback_count}/{batch_size} exemplars in rollout")
        
        # ============================================================
        # Step 2: Expand for GRPO (n rollouts per prompt)
        # ============================================================
        expanded_prompt_ids = []
        expanded_exemplar_ids_for_rollout = []
        expanded_formal_stmts = []
        prompt_indices = []  # Track which prompt each response belongs to
        
        # - per_rollout mode: current_exemplar_ids is already batch_size*n_rollouts, use directly.
        # - per_prompt mode: current_exemplar_ids has length batch_size; expand to per-rollout.
        if feedback_strategy == "per_rollout" and round_num > 1:
            for i in range(batch_size):
                for j in range(n_rollouts):
                    expanded_prompt_ids.append(current_prompt_ids[i])
                    rollout_idx = i * n_rollouts + j
                    expanded_exemplar_ids_for_rollout.append(current_exemplar_ids[rollout_idx])
                    expanded_formal_stmts.append(formal_statements[i])
                    prompt_indices.append(i)
        else:
            for i in range(batch_size):
                for _ in range(n_rollouts):
                    expanded_prompt_ids.append(current_prompt_ids[i])
                    expanded_exemplar_ids_for_rollout.append(current_exemplar_ids[i])
                    expanded_formal_stmts.append(formal_statements[i])
                    prompt_indices.append(i)
        
        logger.info(f"Expanded to {len(expanded_prompt_ids)} samples ({batch_size} prompts × {n_rollouts} rollouts)")
        
        # ============================================================
        # Step 3 & 4: Pipelined Rollout and Verification (Micro-Batching)
        # ============================================================
        # Split batch into chunks to overlap VLLM generation and Lean4 verification
        # Default chunk size: 8 prompts (8 * n_rollouts samples)
        # This allows VLLM to generate chunk N while Lean4 verifies chunk N-1
        
        # Use the passed parameter (or default 8)
        # If chunk_size_prompts is None or <= 0, use batch_size (no chunking)
        if chunk_size_prompts is None or chunk_size_prompts <= 0:
            chunk_size_prompts = batch_size
            
        num_chunks = (batch_size + chunk_size_prompts - 1) // chunk_size_prompts
        
        if num_chunks > 1:
            logger.info(f"Using PIPELINED execution with {num_chunks} chunks (chunk size: {chunk_size_prompts} prompts)")
        else:
            logger.info(f"Using STANDARD execution (single chunk)")

        responses = []
        response_log_probs = [] # Collect log probs
        truncated_prompt_ids = []
        interrupted_flags = []
        verify_results = []
        
        # Thread pool for async verification
        # Use num_chunks workers to allow all chunks to verify in parallel
        # This avoids Head-of-Line blocking where a slow chunk prevents fast chunks from starting verification
        verify_futures = []
        
        with ThreadPoolExecutor(max_workers=num_chunks) as executor:
            for i in range(num_chunks):
                start_idx = i * chunk_size_prompts
                end_idx = min((i + 1) * chunk_size_prompts, batch_size)
                
                # 3.1 Prepare chunk prompts
                chunk_prompt_indices = list(range(start_idx, end_idx))
                chunk_expanded_prompts = []
                chunk_expanded_exemplars = []
                chunk_expanded_stmts = []
                chunk_sample_ids = []
                chunk_prompt_indices_expanded = []
                
                # Expand prompts for this chunk
                for p_idx in chunk_prompt_indices:
                    if feedback_strategy == "per_rollout" and round_num > 1:
                        for r_idx in range(n_rollouts):
                            chunk_expanded_prompts.append(current_prompt_ids[p_idx])
                            rollout_idx = p_idx * n_rollouts + r_idx
                            chunk_expanded_exemplars.append(current_exemplar_ids[rollout_idx])
                            chunk_expanded_stmts.append(formal_statements[p_idx])
                            chunk_sample_ids.append(f"r{round_num}_p{p_idx}_s{r_idx}")
                            chunk_prompt_indices_expanded.append(p_idx)
                    else:
                        for r_idx in range(n_rollouts):
                            chunk_expanded_prompts.append(current_prompt_ids[p_idx])
                            chunk_expanded_exemplars.append(current_exemplar_ids[p_idx])
                            chunk_expanded_stmts.append(formal_statements[p_idx])
                            chunk_sample_ids.append(f"r{round_num}_p{p_idx}_s{r_idx}")
                            chunk_prompt_indices_expanded.append(p_idx)
                
                # 3.2 Rollout (Blocking VLLM call)
                logger.info(f"  [Chunk {i+1}/{num_chunks}] Generating {len(chunk_expanded_prompts)} responses...")
                
                if timing_raw is not None:
                    with marked_timer(f"r{round_num}_c{i}_rollout", timing_raw, color="yellow"):
                        chunk_rollout_res = rollout_fn(chunk_expanded_prompts, chunk_expanded_exemplars)
                else:
                    chunk_rollout_res = rollout_fn(chunk_expanded_prompts, chunk_expanded_exemplars)
                
                # Unpack results - handle varying return values robustly
                chunk_interrupted = None
                chunk_response_ids = None
                chunk_log_probs = None # Placeholder
                
                if isinstance(chunk_rollout_res, tuple):
                    if len(chunk_rollout_res) == 5: # responses, ids, log_probs, prompts, interrupted
                        chunk_responses, chunk_response_ids, chunk_log_probs, chunk_truncated_prompts, chunk_interrupted = chunk_rollout_res
                    elif len(chunk_rollout_res) == 4:
                        # Check if element 2 is log_probs or truncated_prompts
                        # Usually log_probs is a list of tensors, truncated_prompts is list of tensors.
                        # This is ambiguous if both are present.
                        # Based on dapo_ray_trainer.py rollout_fn implementation (which we will update):
                        # It returns: responses, response_ids, log_probs, truncated_prompts, interrupted
                        # Or previously: responses, response_ids, truncated_prompts, interrupted
                        
                        # Let's assume if we are modifying rollout_fn, we will return 5.
                        # If 4, assume old behavior: responses, response_ids, truncated_prompts, interrupted
                        # But wait, we might have added log_probs.
                        # Let's check type of 3rd element (index 2)
                        elem2 = chunk_rollout_res[2]
                        if isinstance(elem2, list) and len(elem2) > 0 and isinstance(elem2[0], torch.Tensor) and elem2[0].dtype == torch.float:
                             # Likely log probs
                             chunk_responses, chunk_response_ids, chunk_log_probs, chunk_truncated_prompts = chunk_rollout_res
                             chunk_interrupted = None
                        else:
                             chunk_responses, chunk_response_ids, chunk_truncated_prompts, chunk_interrupted = chunk_rollout_res
                    elif len(chunk_rollout_res) == 3:
                        # Try to detect structure
                        elem1 = chunk_rollout_res[1]
                        if isinstance(elem1, list) and len(elem1) > 0 and isinstance(elem1[0], (int, list)):
                             # Assumed to be response_ids
                             chunk_responses, chunk_response_ids, chunk_truncated_prompts = chunk_rollout_res
                             chunk_interrupted = None 
                        else:
                             # Legacy: responses, prompts, interrupted
                             chunk_responses, chunk_truncated_prompts, chunk_interrupted = chunk_rollout_res
                    elif len(chunk_rollout_res) == 2:
                        chunk_responses, chunk_truncated_prompts = chunk_rollout_res
                    else:
                        chunk_responses = chunk_rollout_res
                        chunk_truncated_prompts = chunk_expanded_prompts
                else:
                    chunk_responses = chunk_rollout_res
                    chunk_truncated_prompts = chunk_expanded_prompts
                
                # Store results
                responses.extend(chunk_responses)
                if chunk_response_ids:
                    if 'response_ids_list' not in locals():
                        response_ids_list = []
                    response_ids_list.extend(chunk_response_ids)
                
                if chunk_log_probs:
                    response_log_probs.extend(chunk_log_probs)
                
                truncated_prompt_ids.extend(chunk_truncated_prompts)
                if chunk_interrupted is not None:
                    if isinstance(chunk_interrupted, np.ndarray):
                        interrupted_flags.extend(chunk_interrupted.tolist())
                    else:
                        interrupted_flags.extend(chunk_interrupted)
                
                # 3.3 Submit Verification (Async/Non-blocking)
                logger.info(f"  [Chunk {i+1}/{num_chunks}] Submitting {len(chunk_responses)} for verification...")
                
                def verify_task(resps, stmts, s_ids, chunk_idx):
                    if timing_raw is not None:
                        with marked_timer(f"r{round_num}_c{chunk_idx}_verify", timing_raw, color="orange"):
                            # Use full max_workers for each chunk - no need to divide by num_chunks
                            # 
                            # Reasons:
                            # 1. HTTP connection pool (aiohttp.TCPConnector) already limits connections per host
                            # 2. Lean4 server has REPL capacity limits that naturally control server-side concurrency
                            # 3. Server queue management handles overload gracefully (returns 503/queue_full)
                            #
                            # The original division (max_workers // num_chunks) was causing near-serial execution
                            # within each chunk, which is the root cause of slow verification and batch timeouts.
                            # Using full max_workers allows proper parallelism within each chunk.
                            return verifier.verify_batch(resps, stmts, s_ids, max_workers_override=None)
                    else:
                        # Use full max_workers - server-side limits will handle global concurrency
                        return verifier.verify_batch(resps, stmts, s_ids, max_workers_override=None)

                future = executor.submit(verify_task, chunk_responses, chunk_expanded_stmts, chunk_sample_ids, i)
                verify_futures.append(future)
            
            # 3.4 Collect Verification Results (Blocking wait)
            logger.info("  Waiting for all verification tasks to complete...")
            for future in verify_futures:
                verify_results.extend(future.result())
        
        logger.info(f"Round {round_num} pipeline complete. Total responses: {len(responses)}")
        
        # ============================================================
        # Step 4.5: Debug output (first 2 samples in round 1)
        # ============================================================
        if round_num == 1:
            for idx in range(min(2, len(verify_results))):
                result = verify_results[idx]
                prompt_idx = prompt_indices[idx]
                logger.info(f"\n[VERIFICATION DEBUG] Sample {idx} (Prompt {prompt_idx}, Round {round_num}):")
                logger.info(f"  Response (len={len(responses[idx])}):")
                logger.info(f"    {responses[idx][:300]}..." if len(responses[idx]) > 300 else f"    {responses[idx]}")
                if result.get('proof'):
                    logger.info(f"  Extracted proof (len={len(result['proof'])}):")
                    logger.info(f"    {result['proof'][:300]}..." if len(result['proof']) > 300 else f"    {result['proof']}")
                logger.info(f"  Success: {result.get('success', False)}")
                logger.info(f"  Score: {result.get('score', 0.0)}")
                if result.get('error_message'):
                    error_msg = result['error_message']
                    logger.info(f"  Error: {error_msg[:200]}..." if len(error_msg) > 200 else f"  Error: {error_msg}")
        
        # ============================================================
        # Step 5: Extract rewards and encode responses
        # ============================================================
        rewards = [result['score'] for result in verify_results]
        
        # Encode responses for training
        # Use tokenizer(responses) for batch encoding (standard HF API, efficient)
        if 'response_ids_list' in locals() and len(response_ids_list) == len(responses):
            logger.info(f"Using pre-computed response_ids from rollout (avoiding re-tokenization)")
            response_ids = response_ids_list
        elif hasattr(tokenizer, '__call__'):
            # Returns BatchEncoding. We take input_ids (List[List[int]])
            # NOTE: We do NOT use padding=True or return_tensors='pt' here because
            # the downstream logic (DataProto) expects variable-length List[List[int]], not padded tensors.
            # This is equivalent to batch_encode_plus and handles batching internally (often in Rust).
            response_ids = tokenizer(responses, add_special_tokens=False)['input_ids']
        else:
            response_ids = [
                tokenizer.encode(resp, add_special_tokens=False) 
                for resp in responses
            ]
        
        # ============================================================
        # Step 6: Log round statistics
        # ============================================================
        round_error_stats = _log_round_statistics(
            round_num, verify_results, rewards, 
            batch_size, n_rollouts, verifier,
            interrupted_flags=interrupted_flags
        )
        per_round_timeout_stats.append(round_error_stats)
        
        # ============================================================
        # Step 6.5: Save successful proofs to file (if enabled)
        # ============================================================
        # Now using ASYNC saving! Offloads I/O to background threads
        # Expected overhead: ~2-3s (data copy + serialization) vs ~110s+ (synchronous I/O)
        # Performance gain: ~95-97% reduction in save overhead
        if save_successful_dir or save_all_dir:
            try:
                # Decode prompts for saving
                # Optimization: Use batch_decode instead of list comprehension (approx 10x faster)
                if hasattr(tokenizer, 'batch_decode'):
                    decoded_prompts = tokenizer.batch_decode(expanded_prompt_ids, skip_special_tokens=False)
                else:
                    decoded_prompts = [tokenizer.decode(pid, skip_special_tokens=False) for pid in expanded_prompt_ids]
                
                # Additional info to save
                additional_info = {
                    'formal_statement': expanded_formal_stmts,
                    'prompt_index': prompt_indices,
                }
                
                # Import async save functions
                from verl.utils.data_collection.save_successful_proofs import (
                    save_successful_proofs_async,
                    save_all_proofs_with_verification_async
                )
                
                # Submit async save tasks - returns immediately after copying data (~1-2s)
                if save_successful_dir:
                    save_successful_proofs_async(
                        prompts=decoded_prompts,
                        responses=responses,
                        verify_results=verify_results,
                        rewards=rewards,
                        round_num=round_num,
                        global_step=global_step,
                        save_dir=save_successful_dir,
                        additional_info=additional_info
                    )
                
                if save_all_dir:
                    save_all_proofs_with_verification_async(
                        prompts=decoded_prompts,
                        responses=responses,
                        verify_results=verify_results,
                        rewards=rewards,
                        round_num=round_num,
                        global_step=global_step,
                        save_dir=save_all_dir,
                        additional_info=additional_info,
                        response_token_ids=response_ids  # Pass token IDs.
                    )
            except Exception as e:
                # Don't fail training if saving fails
                logger.warning(f"Failed to submit async save task (non-critical): {e}")
        
        # ============================================================
        # Step 7: Save round data (including verification results for debugging).
        # ============================================================
        all_rounds_rewards.append(rewards)
        all_rounds_responses.append(responses)
        all_rounds_response_ids.append(response_ids)
        all_rounds_log_probs.append(response_log_probs) # Store log probs
        # Save (truncated_prompt_ids, exemplar_ids, verify_results) for batch rebuild and debugging.
        all_rounds_prompts.append((truncated_prompt_ids, expanded_exemplar_ids_for_rollout, verify_results))
        
        # ============================================================
        # Step 8: Prepare for next round (if not last round)
        # ============================================================
        if round_num < max_rounds:
            if feedback_strategy == "per_rollout":
                logger.info(f"Using per-rollout feedback strategy")
                feedbacks = feedback_manager.collect_per_rollout_feedback(verify_results, n_rollouts)
                current_exemplar_ids = feedback_manager.encode_per_rollout_feedbacks(feedbacks)
                
                # Check if we should continue
                exemplar_count = sum(1 for e in current_exemplar_ids if e is not None)
                if exemplar_count == 0:
                    logger.info("No more failures to refine, stopping early.")
                    break
                
                logger.info(f"Prepared {exemplar_count} per-rollout feedbacks for next round")
                
            else:  # "per_prompt" or legacy
                logger.info(f"Using per-prompt exemplar strategy")
                # Collect failures using FeedbackManager
                failures = feedback_manager.collect_failures(verify_results, n_rollouts)
                
                # Select exemplars using FeedbackManager
                exemplars = feedback_manager.select_exemplars(failures, formal_statements)
                
                # Encode exemplars using FeedbackManager
                current_exemplar_ids = feedback_manager.encode_exemplars(exemplars)
                
                # Check if we should continue
                exemplar_count = sum(1 for e in current_exemplar_ids if e is not None)
                if exemplar_count == 0:
                    logger.info("No more failures to refine, stopping early.")
                    break
                
                logger.info(f"Prepared {exemplar_count}/{batch_size} exemplars for next round")
        
        logger.info("=" * 80)
    
    # ============================================================
    # Step 9: Compute overall statistics
    # ============================================================
    # NOTE:
    # `all_rounds_prompts` stores (truncated_prompt_ids, exemplar_ids, verify_results) per round.
    # We compute success-related metrics from `verify_results[*]['success']` so that
    # `lean4_success_rate/count` reflect pure Lean4 pass rate (not format-aware reward).
    all_rounds_verify_results = [round_tuple[2] for round_tuple in all_rounds_prompts]
    info_dict = _compute_overall_statistics(
        all_rounds_rewards, all_rounds_responses,
        all_rounds_verify_results,
        batch_size, n_rollouts, verifier,
        per_round_timeout_stats=per_round_timeout_stats
    )
    
    logger.info("=" * 80)
    logger.info("Iterative Refinement Complete!")
    logger.info("=" * 80)
    logger.info(f"Total rounds: {info_dict['total_rounds']}")
    logger.info(f"Total samples: {info_dict['total_samples']}")
    logger.info(f"Overall success rate: {info_dict['overall_success_rate']:.1f}%")
    logger.info("")
    logger.info("Per-Round Summary:")
    for round_num in range(1, info_dict['total_rounds'] + 1):
        round_stats = info_dict['per_round_stats'][round_num - 1]
        logger.info(f"  Round {round_num}: "
                   f"Success={round_stats['success_count']}/{round_stats['total']} "
                   f"({round_stats['success_rate']:.1f}%), "
                   f"Lean4Timeout={round_stats['lean4_timeout_count']} "
                   f"({round_stats.get('lean4_timeout_rate_percent', round_stats.get('lean4_timeout_rate', 0.0) * 100):.1f}%) "
                   f"Interrupted={round_stats.get('interrupted_count', 0)} "
                   f"({round_stats.get('interrupted_rate_percent', round_stats.get('interrupted_rate', 0.0) * 100):.1f}%)")
    logger.info("=" * 80)
    
    return all_rounds_rewards, all_rounds_responses, all_rounds_response_ids, all_rounds_prompts, info_dict, all_rounds_log_probs


def _log_round_statistics(
    round_num: int,
    verify_results: List[Dict],
    rewards: List[float],
    batch_size: int,
    n_rollouts: int,
    verifier: Lean4Verifier,
    interrupted_flags: Optional[List[bool]] = None
) -> Dict[str, Any]:
    """Log detailed statistics for a single round."""
    total = len(rewards)
    success_count = sum(1 for r in verify_results if r['success'])
    failure_count = total - success_count
    lean4_timeout_count = sum(1 for r in verify_results if r.get('error_type') == 'timeout')
    lean4_timeout_rate = lean4_timeout_count / total if total > 0 else 0.0
    
    interrupted_count = 0
    interrupted_rate = 0.0
    if interrupted_flags:
        interrupted_count = sum(1 for f in interrupted_flags if f)
        interrupted_rate = interrupted_count / total if total > 0 else 0.0
    
    logger.info(f"Round {round_num} Results:")
    logger.info(f"  Total: {total}")
    logger.info(f"  Success: {success_count} ({success_count/total*100:.1f}%)")
    logger.info(f"  Failure: {failure_count} ({failure_count/total*100:.1f}%)")
    logger.info(f"  Lean4 timeouts: {lean4_timeout_count} ({lean4_timeout_rate*100:.1f}%)")
    if interrupted_flags:
        logger.info(f"  Interrupted: {interrupted_count} ({interrupted_rate*100:.1f}%)")
    
    # Per-prompt statistics
    logger.info(f"  Per-prompt breakdown:")
    for prompt_idx in range(batch_size):
        start_idx = prompt_idx * n_rollouts
        end_idx = start_idx + n_rollouts
        prompt_results = verify_results[start_idx:end_idx]
        
        prompt_success = sum(1 for r in prompt_results if r['success'])
        prompt_failure = n_rollouts - prompt_success
        
        logger.info(f"    Prompt {prompt_idx}: "
                   f"Success={prompt_success}, Failure={prompt_failure} "
                   f"({prompt_success/n_rollouts*100:.0f}%)")

    return {
        "round": round_num,
        "lean4_timeout_count": lean4_timeout_count,
        "lean4_timeout_rate": lean4_timeout_rate,
        "interrupted_count": interrupted_count,
        "interrupted_rate": interrupted_rate,
    }


def _compute_overall_statistics(
    all_rounds_rewards: List[List[float]],
    all_rounds_responses: List[List[str]],
    all_rounds_verify_results: List[List[Dict]],
    batch_size: int,
    n_rollouts: int,
    verifier: Lean4Verifier,
    per_round_timeout_stats: Optional[List[Dict[str, Any]]] = None
) -> Dict:
    """Compute overall statistics across all rounds."""
    total_rounds = len(all_rounds_rewards)
    # Prefer verify_results lengths as the true sample count for success-related metrics.
    # This keeps `lean4_success_rate/count` aligned with pure Lean4 pass results even when
    # enable_format_reward=True (reward != success).
    if all_rounds_verify_results and all(len(v) >= 0 for v in all_rounds_verify_results):
        total_samples = sum(len(v) for v in all_rounds_verify_results)
    else:
        total_samples = sum(len(rewards) for rewards in all_rounds_rewards)
    
    per_round_stats = []
    total_lean4_timeout = 0
    total_interrupted = 0
    # IMPORTANT:
    # Success metrics must reflect pure Lean4 verification results, not reward values.
    # When enable_format_reward=True, a Lean4-successful but format-incorrect sample gets score=0.8,
    # which would be incorrectly counted as failure if we used `reward == verifier.success_score`.
    for round_num, rewards in enumerate(all_rounds_rewards, 1):
        round_verify_results = all_rounds_verify_results[round_num - 1] if len(all_rounds_verify_results) >= round_num else []

        # Use verify_results as the source of truth for Lean4 success metrics.
        if round_verify_results:
            total = len(round_verify_results)
            success_count = sum(1 for r in round_verify_results if r.get('success', False) is True)
        else:
            # Should not happen in the main refinement pipeline, but keep a safe fallback
            # that does NOT depend on reward value (reward may include format shaping).
            total = len(rewards)
            success_count = 0
        
        round_stat = {
            'round': round_num,
            'total': total,
            'success_count': success_count,
            'success_rate': success_count / total * 100 if total > 0 else 0
        }

        if (
            per_round_timeout_stats is not None
            and len(per_round_timeout_stats) >= round_num
        ):
            timeout_info = per_round_timeout_stats[round_num - 1]
            lean4_timeout_count = timeout_info.get('lean4_timeout_count', 0)
            lean4_timeout_rate = timeout_info.get('lean4_timeout_rate', 0.0)
            interrupted_count = timeout_info.get('interrupted_count', 0)
            interrupted_rate = timeout_info.get('interrupted_rate', 0.0)
        else:
            lean4_timeout_count = 0
            lean4_timeout_rate = 0.0
            interrupted_count = 0
            interrupted_rate = 0.0

        round_stat['lean4_timeout_count'] = lean4_timeout_count
        # IMPORTANT: keep `*_rate` in [0, 1] fraction units (consistent with other training metrics),
        # and provide an explicit `*_rate_percent` for human readability.
        round_stat['lean4_timeout_rate'] = lean4_timeout_rate
        round_stat['lean4_timeout_rate_percent'] = lean4_timeout_rate * 100
        round_stat['interrupted_count'] = interrupted_count
        round_stat['interrupted_rate'] = interrupted_rate
        round_stat['interrupted_rate_percent'] = interrupted_rate * 100
        
        total_lean4_timeout += lean4_timeout_count
        total_interrupted += interrupted_count

        per_round_stats.append(round_stat)
    
    total_success = sum(stats['success_count'] for stats in per_round_stats)
    overall_success_rate = total_success / total_samples * 100 if total_samples > 0 else 0
    overall_lean4_timeout_rate = total_lean4_timeout / total_samples if total_samples > 0 else 0
    overall_lean4_timeout_rate_percent = overall_lean4_timeout_rate * 100
    overall_interrupted_rate = total_interrupted / total_samples if total_samples > 0 else 0
    overall_interrupted_rate_percent = overall_interrupted_rate * 100
    
    return {
        'total_rounds': total_rounds,
        'batch_size': batch_size,
        'n_rollouts': n_rollouts,
        'total_samples': total_samples,
        'total_success': total_success,
        'overall_success_rate': overall_success_rate,
        'per_round_stats': per_round_stats,
        'total_lean4_timeout': total_lean4_timeout,
        'overall_lean4_timeout_rate': overall_lean4_timeout_rate,
        'overall_lean4_timeout_rate_percent': overall_lean4_timeout_rate_percent,
        'total_interrupted': total_interrupted,
        'overall_interrupted_rate': overall_interrupted_rate,
        'overall_interrupted_rate_percent': overall_interrupted_rate_percent,
    }


# ============================================================
# Simplified single-round functions for testing
# ============================================================

def compute_rewards_single_round(
    prompt_token_ids: List[torch.Tensor],
    formal_statements: List[str],
    tokenizer,
    rollout_fn: Callable,
    verifier: Lean4Verifier,
    n_rollouts: int = 8
) -> Tuple[List[float], List[str], List[List[int]]]:
    """
    Simplified single-round verification without refinement.
    
    Useful for testing or when refinement is not needed.
    
    Args:
        prompt_token_ids: List of prompt token IDs
        formal_statements: List of formal statements
        tokenizer: Tokenizer instance
        rollout_fn: Rollout function
        verifier: Lean4Verifier instance
        n_rollouts: Number of rollouts per prompt
    
    Returns:
        Tuple of (rewards, responses, response_ids)
    """
    batch_size = len(prompt_token_ids)
    
    # Expand for GRPO
    expanded_prompt_ids = []
    expanded_formal_stmts = []
    for i in range(batch_size):
        for _ in range(n_rollouts):
            expanded_prompt_ids.append(prompt_token_ids[i])
            expanded_formal_stmts.append(formal_statements[i])
    
    # Rollout
    logger.info(f"Generating {len(expanded_prompt_ids)} responses...")
    responses = rollout_fn(expanded_prompt_ids)
    
    # Verify
    logger.info(f"Verifying {len(responses)} responses...")
    verify_results = verifier.verify_batch(responses, expanded_formal_stmts)
    
    # Extract rewards
    rewards = [result['score'] for result in verify_results]
    
    # Encode responses
    if hasattr(tokenizer, '__call__'):
        response_ids = tokenizer(responses, add_special_tokens=False)['input_ids']
    else:
        response_ids = [tokenizer.encode(resp, add_special_tokens=False) for resp in responses]
    
    # Log statistics
    success_count = sum(1 for r in verify_results if r['success'])
    logger.info(f"Results: {success_count}/{len(rewards)} successful ({success_count/len(rewards)*100:.1f}%)")
    
    return rewards, responses, response_ids


# ============================================================
# Backward compatibility with old API
# ============================================================

def compute_rewards_and_collect_failures(
    responses: List[str],
    formal_statements: List[str],
    n_rollouts: int,
    verifier: Lean4Verifier,
    tokenizer=None,
    server_port: int = 8002,
    **kwargs
) -> Tuple[List[float], Dict[int, Dict]]:
    """
    Backward compatible function for computing rewards and collecting failures.
    
    This maintains compatibility with old code.
    """
    # Verify all responses
    verify_results = verifier.verify_batch(responses, formal_statements)
    
    # Extract rewards
    rewards = [result['score'] for result in verify_results]
    
    # Collect failures (grouped by prompt)
    batch_size = len(responses) // n_rollouts
    failures = {i: {'responses': [], 'errors': [], 'codes': []} for i in range(batch_size)}
    
    for idx, result in enumerate(verify_results):
        if not result['success']:
            prompt_idx = idx // n_rollouts
            failures[prompt_idx]['responses'].append(responses[idx])
            failures[prompt_idx]['errors'].append(result['error_messages'])
            failures[prompt_idx]['codes'].append(result['extracted_code'])
    
    return rewards, failures

