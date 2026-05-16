#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feedback Manager for Iterative Refinement

This module manages feedback collection, exemplar selection, and encoding
for iterative refinement in reinforcement learning.

Key features:
- Collect failures from verification results
- Select best exemplar from failures using different strategies
- Encode feedback into token IDs for prompt insertion
- Thread-safe and stateless (no global state)
"""

import torch
import logging
import random
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)


class FeedbackManager:
    """
    Manages feedback for iterative refinement.
    
    This class is stateless - all state is passed through function arguments.
    It provides clean interfaces for:
    1. Collecting failures from verification results
    2. Selecting the best exemplar from failures
    3. Encoding feedback into token IDs
    
    Usage:
        manager = FeedbackManager(tokenizer, strategy='error_count')
        
        # After verification
        failures = manager.collect_failures(verify_results, n_rollouts)
        
        # Select exemplars
        exemplars = manager.select_exemplars(failures, formal_statements)
        
        # Encode for next round
        feedback_ids = manager.encode_exemplars(exemplars)
    """
    
    def __init__(
        self,
        tokenizer,
        strategy: str = 'error_count',
        max_feedbacks_per_sample: int = 3,
        include_timeout_as_feedback: bool = True
    ):
        """
        Initialize FeedbackManager.
        
        Args:
            tokenizer: The tokenizer instance for encoding feedback
            strategy: Exemplar selection strategy:
                - 'random': Randomly select one failure
                - 'error_count': Select the failure with fewest errors
                - 'shortest': Select the shortest failed proof
            max_feedbacks_per_sample: Maximum number of feedback entries per sample
            include_timeout_as_feedback: Whether to include timeout errors as valid feedback.
                - True: Timeout errors are treated as valid feedback (default)
                - False: Only Lean4 verification errors are used as feedback
        """
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.max_feedbacks_per_sample = max_feedbacks_per_sample
        self.include_timeout_as_feedback = include_timeout_as_feedback
        
        logger.info(f"FeedbackManager initialized:")
        logger.info(f"  - Strategy: {strategy}")
        logger.info(f"  - Max feedbacks per sample: {max_feedbacks_per_sample}")
        logger.info(f"  - Include timeout as feedback: {include_timeout_as_feedback}")
    
    def collect_failures(
        self,
        verify_results: List[Dict],
        n_rollouts: int
    ) -> Dict[int, Dict[str, List[str]]]:
        """
        Collect failures from verification results, grouped by prompt.
        
        1. Prefer verification errors (genuine Lean4 errors).
        3. Always exclude server errors (HTTP 500, etc.).
        
        Args:
            verify_results: List of verification results from Lean4Verifier
                Each result should have: {'success': bool, 'extracted_code': str, 'error_messages': str, 'error_type': str, ...}
            n_rollouts: Number of rollouts per prompt
        
        Returns:
            Dictionary mapping prompt_idx to failure information:
            {
                0: {'codes': ['code1', 'code2'], 'errors': ['error1', 'error2']},
                1: {'codes': ['code3'], 'errors': ['error3']},
                ...
            }
        """
        batch_size = len(verify_results) // n_rollouts
        
        # Bucket verification errors and timeouts separately.
        verification_failures = {i: {'codes': [], 'errors': []} for i in range(batch_size)}
        timeout_failures = {i: {'codes': [], 'errors': []} for i in range(batch_size)}
        
        server_errors = 0
        verification_error_count = 0
        timeout_error_count = 0
        
        for idx, result in enumerate(verify_results):
            if not result['success']:
                error_type = result.get('error_type', 'unknown')
                prompt_idx = idx // n_rollouts
                
                # Skip server errors.
                if error_type in ['server_error', 'exception']:
                    server_errors += 1
                    continue
                
                if error_type == 'timeout':
                    timeout_failures[prompt_idx]['codes'].append(result['extracted_code'])
                    timeout_failures[prompt_idx]['errors'].append(result['error_messages'])
                    timeout_error_count += 1
                else:
                    # Real verification errors.
                    verification_failures[prompt_idx]['codes'].append(result['extracted_code'])
                    verification_failures[prompt_idx]['errors'].append(result['error_messages'])
                    verification_error_count += 1
        
        failures = {i: {'codes': [], 'errors': []} for i in range(batch_size)}
        prompts_using_timeout = 0
        timeout_used_as_fallback = 0
        
        for prompt_idx in range(batch_size):
            if verification_failures[prompt_idx]['codes']:
                # Prefer verification errors when available.
                failures[prompt_idx] = verification_failures[prompt_idx]
            elif timeout_failures[prompt_idx]['codes']:
                # Fall back to timeouts when no verification errors are present.
                failures[prompt_idx] = timeout_failures[prompt_idx]
                prompts_using_timeout += 1
                timeout_used_as_fallback += len(timeout_failures[prompt_idx]['codes'])
        
        # Log statistics
        total_failures = sum(len(f['codes']) for f in failures.values())
        prompts_with_failures = sum(1 for f in failures.values() if f['codes'])
        timeout_skipped = timeout_error_count - timeout_used_as_fallback
        
        logger.info(f"Collected failures (smart priority): {verification_error_count} verification errors "
                   f"from {sum(1 for f in verification_failures.values() if f['codes'])}/{batch_size} prompts")
        if prompts_using_timeout > 0:
            logger.info(f"  + {timeout_used_as_fallback} timeout errors as fallback "
                       f"for {prompts_using_timeout} prompts without verification errors")
        if timeout_skipped > 0:
            logger.info(f"  - Excluded {timeout_skipped} timeout errors "
                       f"(prompts already have verification errors)")
        logger.info(f"  - Excluded {server_errors} server errors")
        logger.info(f"Total usable feedback: {total_failures} from {prompts_with_failures}/{batch_size} prompts")
        
        return failures
    
    def collect_per_rollout_feedback(
        self,
        verify_results: List[Dict],
        n_rollouts: int
    ) -> List[Optional[Tuple[str, str]]]:
        """
        Collect per-rollout feedback (proof + error).
        
        1. Prefer verification errors (genuine Lean4 errors).
        2. Fall back to timeouts if a rollout has no verification error.
        3. Always exclude server errors.
        
        Args:
            verify_results: Verification results (length = batch_size * n_rollouts).
            n_rollouts: Rollouts per prompt.
        
        Returns:
            List of (code, error) tuples for each rollout, or None if success/server error
            Length = batch_size * n_rollouts.
        """
        import random
        
        # Bucket verification errors and timeouts separately.
        verification_feedbacks = []
        timeout_feedbacks = []
        server_errors = 0
        successes = 0
        verification_count = 0
        timeout_count = 0
        
        for result in verify_results:
            if result['success']:
                verification_feedbacks.append(None)
                timeout_feedbacks.append(None)
                successes += 1
            else:
                error_type = result.get('error_type', 'unknown')
                
                # Skip server errors.
                if error_type in ['server_error', 'exception']:
                    verification_feedbacks.append(None)
                    timeout_feedbacks.append(None)
                    server_errors += 1
                elif error_type == 'timeout':
                    verification_feedbacks.append(None)
                    code = result['extracted_code']
                    error = result['error_messages']
                    timeout_feedbacks.append((code, error))
                    timeout_count += 1
                else:
                    # Real verification errors.
                    code = result['extracted_code']
                    error = result['error_messages']
                    verification_feedbacks.append((code, error))
                    timeout_feedbacks.append(None)
                    verification_count += 1
        
        feedbacks = []
        timeout_used_as_fallback = 0
        
        for i in range(len(verify_results)):
            if verification_feedbacks[i] is not None:
                # Prefer verification error when available.
                feedbacks.append(verification_feedbacks[i])
            elif timeout_feedbacks[i] is not None:
                # Fall back to timeout if no verification error.
                feedbacks.append(timeout_feedbacks[i])
                timeout_used_as_fallback += 1
            else:
                # Success or server error.
                feedbacks.append(None)
        
        collected_feedbacks = verification_count + timeout_used_as_fallback
        timeout_skipped = timeout_count - timeout_used_as_fallback
        
        # Backfill: reuse valid feedback for samples lost to server errors.
        if server_errors > 0:
            batch_size = len(verify_results) // n_rollouts
            reused_count = 0
            
            for prompt_idx in range(batch_size):
                start_idx = prompt_idx * n_rollouts
                end_idx = start_idx + n_rollouts
                prompt_feedbacks = feedbacks[start_idx:end_idx]
                
                valid_feedbacks = [
                    fb for fb in prompt_feedbacks 
                    if fb is not None
                ]
                
                if valid_feedbacks and None in prompt_feedbacks:
                    for i in range(len(prompt_feedbacks)):
                        global_idx = start_idx + i
                        if feedbacks[global_idx] is None and not verify_results[global_idx]['success']:
                            reused_feedback = random.choice(valid_feedbacks)
                            feedbacks[global_idx] = reused_feedback
                            reused_count += 1
            
            if reused_count > 0:
                logger.info(f"  Reused {reused_count} valid feedbacks to replace server errors (maintaining data volume)")
        
        # Log statistics
        logger.info(f"Collected per-rollout feedback (smart priority):")
        logger.info(f"  - {verification_count} verification errors (high quality)")
        if timeout_used_as_fallback > 0:
            logger.info(f"  + {timeout_used_as_fallback} timeout errors as fallback")
        if timeout_skipped > 0:
            logger.info(f"  - Excluded {timeout_skipped} timeouts (already have verification errors)")
        logger.info(f"  - {server_errors} server errors (reused from valid if available)")
        logger.info(f"  = Total: {collected_feedbacks} feedbacks, {successes} successes")
        logger.info(f"  Each rollout will see its own error (or reused error if server failed)")
        
        return feedbacks
    
    def select_exemplars(
        self,
        failures: Dict[int, Dict[str, List[str]]],
        formal_statements: Optional[List[str]] = None
    ) -> List[Optional[Tuple[str, str]]]:
        """
        Select best exemplar from failures for each prompt.
        
        Args:
            failures: Failure information from collect_failures()
            formal_statements: Optional list of formal statements (for custom strategies)
        
        Returns:
            List of (exemplar_code, exemplar_error) tuples, or None if no failures
            Length equals number of prompts (batch_size)
        """
        batch_size = len(failures)
        exemplars = []
        
        for prompt_idx in range(batch_size):
            failure_info = failures[prompt_idx]
            
            if not failure_info['codes']:
                # No failures for this prompt
                exemplars.append(None)
                continue
            
            # Select best exemplar using strategy
            idx = self._select_best_index(
                failure_info['codes'],
                failure_info['errors'],
                formal_statements[prompt_idx] if formal_statements else None
            )
            
            exemplar_code = failure_info['codes'][idx]
            exemplar_error = failure_info['errors'][idx]
            exemplars.append((exemplar_code, exemplar_error))
            
            logger.debug(f"Prompt {prompt_idx}: Selected exemplar {idx}/{len(failure_info['codes'])} using {self.strategy}")
        
        # Log statistics
        selected_count = sum(1 for e in exemplars if e is not None)
        logger.info(f"Selected exemplars: {selected_count}/{batch_size} prompts")
        
        return exemplars
    
    def _select_best_index(
        self,
        codes: List[str],
        errors: List[str],
        formal_statement: Optional[str] = None
    ) -> int:
        """
        Select the best exemplar index using the configured strategy.
        
        Args:
            codes: List of failed proof codes
            errors: List of corresponding error messages
            formal_statement: Optional formal statement for custom strategies
        
        Returns:
            Index of the selected exemplar
        """
        if not codes:
            return 0
        
        try:
            if self.strategy == 'random':
                return random.randint(0, len(codes) - 1)
            
            elif self.strategy == 'error_count':
                # Select the one with fewest errors
                error_counts = [self._count_errors(err) for err in errors]
                return error_counts.index(min(error_counts))
            
            elif self.strategy == 'shortest':
                # Select the shortest code
                code_lengths = [len(code) for code in codes]
                return code_lengths.index(min(code_lengths))
            
            else:
                logger.warning(f"Unknown strategy '{self.strategy}', using random")
                return random.randint(0, len(codes) - 1)
        
        except Exception as e:
            logger.error(f"Error in exemplar selection: {e}, falling back to random")
            return random.randint(0, len(codes) - 1)
    
    def _count_errors(self, error_msg: str) -> int:
        """
        Count the number of errors in an error message.
        
        This is a heuristic that counts:
        - Number of "Line X" mentions in Lean errors
        - Number of sorry warnings
        - Number of sorry details
        
        Args:
            error_msg: Error message string
        
        Returns:
            Estimated error count
        """
        count = 0
        
        if "Lean errors:" in error_msg:
            count += error_msg.count("Line ")
        
        if "Sorry warnings:" in error_msg:
            count += error_msg.count("declaration uses 'sorry'")
        
        if "Sorry details:" in error_msg:
            count += error_msg.count("Sorry #")
        
        # At least 1 error
        return max(1, count)
    
    def encode_exemplars(
        self,
        exemplars: List[Optional[Tuple[str, str]]]
    ) -> List[Optional[torch.Tensor]]:
        """
        Encode exemplars into token IDs.
        
        Args:
            exemplars: List of (exemplar_code, exemplar_error) tuples or None
        
        Returns:
            List of token ID tensors or None
        """
        encoded = [None] * len(exemplars)
        
        # 1. Collect valid texts and their indices
        valid_indices = []
        valid_texts = []
        
        for idx, exemplar in enumerate(exemplars):
            if exemplar is not None:
                code, error = exemplar
                feedback_text = self.build_feedback_text(code, error)
                valid_indices.append(idx)
                valid_texts.append(feedback_text)
        
        # 2. Batch encode if there are any valid texts
        if valid_texts:
            try:
                # Use batch encoding (efficient)
                if hasattr(self.tokenizer, '__call__'):
                    # tokenizer(texts) returns BatchEncoding, we take input_ids
                    # We do NOT use padding=True here because we want raw token IDs for insertion
                    # Downstream (add_exemplar_feedback_to_batch) handles insertion length
                    encoded_ids_list = self.tokenizer(
                        valid_texts, 
                        add_special_tokens=False
                    )['input_ids']
                else:
                    # Fallback for simple tokenizers
                    encoded_ids_list = [
                        self.tokenizer.encode(text, add_special_tokens=False) 
                        for text in valid_texts
                    ]
                
                # 3. Fill the result list
                for i, original_idx in enumerate(valid_indices):
                    ids = encoded_ids_list[i]
                    # Convert to tensor as required by token_batch_utils
                    encoded[original_idx] = torch.tensor(ids, dtype=torch.long)
                    
            except Exception as e:
                logger.error(f"Batch encoding failed: {e}, falling back to serial")
                # Fallback to serial encoding
                for i, original_idx in enumerate(valid_indices):
                    try:
                        ids = self.tokenizer.encode(
                            valid_texts[i],
                            add_special_tokens=False
                        )
                        encoded[original_idx] = torch.tensor(ids, dtype=torch.long)
                    except Exception as inner_e:
                        logger.error(f"Failed to encode feedback for prompt {original_idx}: {inner_e}")
                        encoded[original_idx] = None
        
        # Log statistics
        encoded_count = sum(1 for e in encoded if e is not None)
        total_tokens = sum(len(e) for e in encoded if e is not None)
        avg_tokens = total_tokens / encoded_count if encoded_count > 0 else 0
        
        logger.info(f"Encoded feedbacks: {encoded_count}/{len(exemplars)} prompts, avg {avg_tokens:.1f} tokens")
        
        return encoded
    
    def encode_per_rollout_feedbacks(
        self,
        feedbacks: List[Optional[Tuple[str, str]]]
    ) -> List[Optional[torch.Tensor]]:
        """
        
        Difference from encode_exemplars:
        - encode_exemplars encodes one exemplar per prompt (length=batch_size).
        - encode_per_rollout_feedbacks encodes feedback per rollout (length=batch_size * n_rollouts).
        
        Args:
            feedbacks: List of (code, error) tuples for each rollout, or None
                      Length = batch_size * n_rollouts.
        
        Returns:
            List of token ID tensors or None (Length = batch_size * n_rollouts.)
        """
        encoded = [None] * len(feedbacks)
        
        # 1. Collect valid texts and their indices
        valid_indices = []
        valid_texts = []
        
        for idx, feedback in enumerate(feedbacks):
            if feedback is not None:
                code, error = feedback
                feedback_text = self.build_feedback_text(code, error)
                valid_indices.append(idx)
                valid_texts.append(feedback_text)
        
        # 2. Batch encode
        if valid_texts:
            try:
                if hasattr(self.tokenizer, '__call__'):
                    encoded_ids_list = self.tokenizer(
                        valid_texts, 
                        add_special_tokens=False
                    )['input_ids']
                else:
                    encoded_ids_list = [
                        self.tokenizer.encode(text, add_special_tokens=False) 
                        for text in valid_texts
                    ]
                
                # 3. Fill result
                for i, original_idx in enumerate(valid_indices):
                    ids = encoded_ids_list[i]
                    encoded[original_idx] = torch.tensor(ids, dtype=torch.long)
                    
            except Exception as e:
                logger.error(f"Batch encoding failed: {e}, falling back to serial")
                for i, original_idx in enumerate(valid_indices):
                    try:
                        ids = self.tokenizer.encode(valid_texts[i], add_special_tokens=False)
                        encoded[original_idx] = torch.tensor(ids, dtype=torch.long)
                    except Exception as inner_e:
                        logger.error(f"Failed to encode feedback for rollout {original_idx}: {inner_e}")
                        encoded[original_idx] = None
        
        # Log statistics
        encoded_count = sum(1 for e in encoded if e is not None)
        total_tokens = sum(len(e) for e in encoded if e is not None)
        avg_tokens = total_tokens / encoded_count if encoded_count > 0 else 0
        
        logger.info(f"Encoded per-rollout feedbacks: {encoded_count}/{len(feedbacks)} rollouts, avg {avg_tokens:.1f} tokens")
        
        return encoded
    
    def build_feedback_text(self, code: str, error: str) -> str:
        """
        Build feedback text from code and error message.
        
        This follows the proof_cot_feedback.yaml format but with clear delimiters:
        ```
        
        Please learn from the previous failed attempt and error messages to avoid similar mistakes. 

        **Previous Failed Attempt:**

        ```lean4
        {code}
        ```

        **Error Messages:**
        
        {error}
        
        ---
        ```
        
        Args:
            code: Failed proof code
            error: Error message
        
        Returns:
            Formatted feedback text with clear start/end delimiters
        """
        # Trailing \n\n---\n keeps the exemplar separated from <|im_end|>.
        feedback_text = f"""\n\nPlease learn from the previous failed attempt and error messages to avoid similar mistakes. 

**Previous Failed Attempt:**

```lean4
{code}
```

**Error Messages:**

{error}

---
"""
        
        return feedback_text
    
    def get_statistics(self, failures: Dict[int, Dict[str, List[str]]]) -> Dict[str, Any]:
        """
        Get statistics about failures.
        
        Args:
            failures: Failure information from collect_failures()
        
        Returns:
            Dictionary with statistics
        """
        total_failures = sum(len(f['codes']) for f in failures.values())
        prompts_with_failures = sum(1 for f in failures.values() if f['codes'])
        
        failure_counts = [len(f['codes']) for f in failures.values()]
        avg_failures_per_prompt = total_failures / len(failures) if failures else 0
        
        return {
            'total_failures': total_failures,
            'prompts_with_failures': prompts_with_failures,
            'total_prompts': len(failures),
            'avg_failures_per_prompt': avg_failures_per_prompt,
            'min_failures': min(failure_counts) if failure_counts else 0,
            'max_failures': max(failure_counts) if failure_counts else 0,
        }


# Utility function for backward compatibility with old code
def select_exemplar_failed_attempt(
    failed_attempts: List[str],
    error_messages: List[str],
    formal_statements: List[str] = None,
    strategy: str = 'random'
) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    """
    Legacy function for backward compatibility.
    
    Select an exemplar from failed attempts.
    
    Args:
        failed_attempts: List of failed proof codes
        error_messages: List of corresponding error messages
        formal_statements: Optional list of formal statements
        strategy: Selection strategy
    
    Returns:
        (selected_index, selected_attempt, selected_error) or (None, None, None)
    """
    if not failed_attempts:
        return None, None, None
    
    # Create a temporary FeedbackManager (not efficient, but maintains compatibility)
    # In new code, users should create FeedbackManager instance
    class DummyTokenizer:
        pass
    
    manager = FeedbackManager(DummyTokenizer(), strategy=strategy)
    
    try:
        idx = manager._select_best_index(failed_attempts, error_messages, None)
        return idx, failed_attempts[idx], error_messages[idx]
    except Exception as e:
        logger.error(f"Error in exemplar selection: {e}")
        return None, None, None

