#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utility for saving successful proof data during training
"""
import os
import json
import logging
import copy
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, Future
import threading
import time

logger = logging.getLogger(__name__)

# Global thread pool for async saving
_save_executor = None
_executor_lock = threading.Lock()
_pending_futures = []
_futures_lock = threading.Lock()

# Limit pending saves to avoid OOM
MAX_PENDING_SAVES = 4  

def get_save_executor():
    """Get or create global thread pool for async saving"""
    global _save_executor
    with _executor_lock:
        if _save_executor is None:
            # Use 2 workers for async I/O operations
            _save_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="proof_saver")
            logger.info("🚀 Initialized async proof saver with 2 worker threads")
    return _save_executor


def _track_future(future: Future):
    """Track pending futures for cleanup and backpressure"""
    with _futures_lock:
        # Simple backpressure: if too many pending, wait for one to finish
        # This prevents memory explosion if disk I/O is slower than generation
        if len(_pending_futures) >= MAX_PENDING_SAVES:
            logger.warning(f"⚠️  Too many pending save tasks ({len(_pending_futures)} >= {MAX_PENDING_SAVES}). waiting...")
            # We need to wait for at least one to finish.
            # Since we are in the main thread (submitting), we can just wait for the oldest one.
            oldest_future = _pending_futures[0]
            
        else:
            oldest_future = None
            
        _pending_futures.append(future)
    
    if oldest_future:
        try:
            # Wait outside the lock
            oldest_future.result(timeout=300)
        except Exception as e:
            logger.error(f"❌ Error waiting for pending save task: {e}")

    def cleanup(f):
        with _futures_lock:
            if f in _pending_futures:
                _pending_futures.remove(f)
        # Log any exceptions
        try:
            f.result()
        except Exception as e:
            logger.error(f"❌ Async save task failed: {e}")
    
    future.add_done_callback(cleanup)


def wait_for_pending_saves():
    """Wait for all pending save operations to complete. Call this before program exit."""
    with _futures_lock:
        futures_to_wait = list(_pending_futures)
        
    if futures_to_wait:
        logger.info(f"⏳ Waiting for {len(futures_to_wait)} pending save operations...")
        for future in futures_to_wait:
            try:
                future.result(timeout=60)  # Wait up to 60 seconds per task
            except Exception as e:
                logger.error(f"❌ Failed to complete save task: {e}")
        
        # Double check and clear
        with _futures_lock:
            _pending_futures.clear()
        logger.info("✅ All save operations completed")


def shutdown_save_executor():
    """Shutdown the save executor and wait for pending tasks"""
    global _save_executor
    wait_for_pending_saves()
    with _executor_lock:
        if _save_executor is not None:
            _save_executor.shutdown(wait=True)
            _save_executor = None
            logger.info("🛑 Proof saver executor shut down")


def clean_qwen3_template(text: str) -> str:
    """
    Remove Qwen3 chat template tokens and role markers.
    
    Qwen3 template format:
    <|im_start|>user
    {user message}<|im_end|>
    <|im_start|>assistant
    {assistant response}<|im_end|>
    
    This function removes:
    - <|im_start|>
    - <|im_end|>
    - Role names (user, assistant, system)
    - Extra whitespace
    """
    import re
    
    # Remove <|im_start|>role pattern (e.g., <|im_start|>user, <|im_start|>assistant)
    text = re.sub(r'<\|im_start\|>\s*(user|assistant|system)\s*\n?', '', text)
    
    # Remove standalone <|im_end|>
    text = re.sub(r'<\|im_end\|>\s*', '', text)
    
    # Remove other common special tokens (if any)
    text = re.sub(r'<\|endoftext\|>', '', text)
    
    # Clean up excessive newlines (keep at most 2 consecutive newlines)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Strip leading/trailing whitespace
    return text.strip()


def save_successful_proofs(
    prompts: List[str],
    responses: List[str],
    verify_results: List[Dict],
    rewards: List[float],
    round_num: int,
    global_step: int,
    save_dir: str,
    additional_info: Dict[str, Any] = None,
    clean_template: bool = True
):
    """
    Save only successful proofs to JSONL file.
    
    Args:
        prompts: List of full prompts
        responses: List of full responses
        verify_results: List of verification results from Lean4Verifier
        rewards: List of reward scores
        round_num: Current refinement round number
        global_step: Current training step
        save_dir: Directory to save the successful proofs
        additional_info: Additional information to save (e.g., formal_statements)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Filter successful proofs
    successful_data = []
    for i, (prompt, response, result, reward) in enumerate(zip(prompts, responses, verify_results, rewards)):
        if result.get('success', False):
            # Clean Qwen3 template if requested
            cleaned_prompt = clean_qwen3_template(prompt) if clean_template else prompt
            cleaned_response = clean_qwen3_template(response) if clean_template else response
            
            entry = {
                'global_step': global_step,
                'round': round_num,
                'sample_id': f"step{global_step}_round{round_num}_sample{i}",
                'prompt': cleaned_prompt,
                'response': cleaned_response,
                'prompt_raw': prompt,  # Keep raw version for reference
                'response_raw': response,  # Keep raw version for reference
                'extracted_code': result.get('extracted_code', ''),
                'extraction_method': result.get('extraction_method', ''),
                'reward': reward,
                'error_messages': result.get('error_messages', ''),  # Should be empty for success
                'error_type': result.get('error_type', 'none'),
            }
            
            # Add additional info if provided
            if additional_info:
                for key, values in additional_info.items():
                    if isinstance(values, list) and i < len(values):
                        entry[key] = values[i]
                    elif not isinstance(values, list):
                        entry[key] = values
            
            successful_data.append(entry)
    
    # Save to file
    if successful_data:
        filename = os.path.join(save_dir, f"successful_proofs_step{global_step}_round{round_num}.jsonl")
        with open(filename, 'w', encoding='utf-8') as f:
            for entry in successful_data:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        logger.info(f"✅ Saved {len(successful_data)} successful proofs to {filename}")
        return len(successful_data)
    else:
        logger.info(f"⚠️  No successful proofs in step {global_step} round {round_num}")
        return 0


def save_all_proofs_with_verification(
    prompts: List[str],
    responses: List[str],
    verify_results: List[Dict],
    rewards: List[float],
    round_num: int,
    global_step: int,
    save_dir: str,
    additional_info: Dict[str, Any] = None,
    clean_template: bool = True,
    response_token_ids: List[List[int]] = None
):
    """
    Save all proofs (both successful and failed) with detailed verification info.
    
    Args:
        prompts: List of full prompts
        responses: List of full responses
        verify_results: List of verification results from Lean4Verifier
        rewards: List of reward scores
        round_num: Current refinement round number
        global_step: Current training step
        save_dir: Directory to save the proofs
        additional_info: Additional information to save
        response_token_ids: List of response token IDs (for debugging)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    all_data = []
    success_count = 0
    
    for i, (prompt, response, result, reward) in enumerate(zip(prompts, responses, verify_results, rewards)):
        is_success = result.get('success', False)
        if is_success:
            success_count += 1
        
        # Clean Qwen3 template if requested
        cleaned_prompt = clean_qwen3_template(prompt) if clean_template else prompt
        cleaned_response = clean_qwen3_template(response) if clean_template else response
        
        # Calculate response token length if available
        response_token_length = len(response_token_ids[i]) if response_token_ids and i < len(response_token_ids) else None
        
        entry = {
            'global_step': global_step,
            'round': round_num,
            'sample_id': f"step{global_step}_round{round_num}_sample{i}",
            'success': is_success,
            'prompt': cleaned_prompt,
            'response': cleaned_response,
            'prompt_raw': prompt,  # Keep raw version
            'response_raw': response,  # Keep raw version
            'extracted_code': result.get('extracted_code', ''),
            'extraction_method': result.get('extraction_method', ''),
            'reward': reward,
            'error_messages': result.get('error_messages', ''),
            'error_type': result.get('error_type', 'none'),
            'valid': result.get('valid', True),
            'response_str_length': len(response),
            'response_token_length': response_token_length,
        }
        
        # Add additional info
        if additional_info:
            for key, values in additional_info.items():
                if isinstance(values, list) and i < len(values):
                    entry[key] = values[i]
                elif not isinstance(values, list):
                    entry[key] = values
        
        all_data.append(entry)
    
    # Save to file
    filename = os.path.join(save_dir, f"all_proofs_step{global_step}_round{round_num}.jsonl")
    with open(filename, 'w', encoding='utf-8') as f:
        for entry in all_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    logger.info(f"📝 Saved {len(all_data)} proofs ({success_count} successful) to {filename}")
    return len(all_data), success_count


def save_successful_proofs_async(
    prompts: List[str],
    responses: List[str],
    verify_results: List[Dict],
    rewards: List[float],
    round_num: int,
    global_step: int,
    save_dir: str,
    additional_info: Dict[str, Any] = None,
    clean_template: bool = True
) -> Future:
    """
    Asynchronously save successful proofs to JSONL file.
    Returns a Future that can be used to check completion status.
    
    This function deep-copies all data before submitting to the thread pool
    to avoid race conditions with the main training loop.
    """
    # Check pending limit before copy to avoid memory usage if blocked
    # Note: _track_future handles the waiting, but we want to avoid copy if blocked?
    # No, we must copy before submit. _track_future is called after submit.
    # So we might accumulate ONE extra copy in memory before blocking.
    
    # Deep copy all data to avoid race conditions
    # This adds ~1-2 seconds overhead but ensures thread safety
    prompts_copy = copy.deepcopy(prompts)
    responses_copy = copy.deepcopy(responses)
    verify_results_copy = copy.deepcopy(verify_results)
    rewards_copy = copy.deepcopy(rewards)
    additional_info_copy = copy.deepcopy(additional_info) if additional_info else None
    
    # Submit to thread pool
    executor = get_save_executor()
    future = executor.submit(
        save_successful_proofs,
        prompts=prompts_copy,
        responses=responses_copy,
        verify_results=verify_results_copy,
        rewards=rewards_copy,
        round_num=round_num,
        global_step=global_step,
        save_dir=save_dir,
        additional_info=additional_info_copy,
        clean_template=clean_template
    )
    
    # Track the future for cleanup
    _track_future(future)
    
    logger.debug(f"📤 Submitted async save task for step {global_step} round {round_num}")
    return future


def save_all_proofs_with_verification_async(
    prompts: List[str],
    responses: List[str],
    verify_results: List[Dict],
    rewards: List[float],
    round_num: int,
    global_step: int,
    save_dir: str,
    additional_info: Dict[str, Any] = None,
    clean_template: bool = True,
    response_token_ids: List[List[int]] = None
) -> Future:
    """
    Asynchronously save all proofs (successful and failed) to JSONL file.
    Returns a Future that can be used to check completion status.
    
    This function deep-copies all data before submitting to the thread pool
    to avoid race conditions with the main training loop.
    """
    # Deep copy all data to avoid race conditions
    prompts_copy = copy.deepcopy(prompts)
    responses_copy = copy.deepcopy(responses)
    verify_results_copy = copy.deepcopy(verify_results)
    rewards_copy = copy.deepcopy(rewards)
    additional_info_copy = copy.deepcopy(additional_info) if additional_info else None
    response_token_ids_copy = copy.deepcopy(response_token_ids) if response_token_ids else None
    
    # Submit to thread pool
    executor = get_save_executor()
    future = executor.submit(
        save_all_proofs_with_verification,
        prompts=prompts_copy,
        responses=responses_copy,
        verify_results=verify_results_copy,
        rewards=rewards_copy,
        round_num=round_num,
        global_step=global_step,
        save_dir=save_dir,
        additional_info=additional_info_copy,
        clean_template=clean_template,
        response_token_ids=response_token_ids_copy
    )
    
    # Track the future for cleanup
    _track_future(future)
    
    logger.debug(f"📤 Submitted async save task (all proofs) for step {global_step} round {round_num}")
    return future


def create_summary_stats(save_dir: str):
    """
    Create a summary statistics file for all saved proofs.
    
    Args:
        save_dir: Directory containing the saved proof files
    """
    import glob
    
    successful_files = glob.glob(os.path.join(save_dir, "successful_proofs_*.jsonl"))
    all_files = glob.glob(os.path.join(save_dir, "all_proofs_*.jsonl"))
    
    stats = {
        'total_files': len(all_files) + len(successful_files),
        'successful_proof_files': len(successful_files),
        'all_proof_files': len(all_files),
        'total_successful_proofs': 0,
        'total_proofs': 0,
        'success_rate': 0.0,
    }
    
    # Count successful proofs
    for filepath in successful_files:
        with open(filepath, 'r', encoding='utf-8') as f:
            stats['total_successful_proofs'] += sum(1 for _ in f)
    
    # Count all proofs
    for filepath in all_files:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                stats['total_proofs'] += 1
                data = json.loads(line)
                if data.get('success', False):
                    stats['total_successful_proofs'] += 1
    
    if stats['total_proofs'] > 0:
        stats['success_rate'] = stats['total_successful_proofs'] / stats['total_proofs']
    
    # Save stats
    stats_file = os.path.join(save_dir, 'summary_stats.json')
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    logger.info(f"📊 Summary stats saved to {stats_file}")
    logger.info(f"   Total proofs: {stats['total_proofs']}")
    logger.info(f"   Successful: {stats['total_successful_proofs']} ({stats['success_rate']*100:.1f}%)")
    
    return stats
