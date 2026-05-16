#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chat Template Utilities for Feedback Insertion (Qwen3/ChatML Support)

This module provides utilities to correctly insert feedback into chat templates
while preserving special tokens for Qwen3 models.

Qwen3 uses ChatML format:
    <|im_start|>user\n{content}<|im_end|>

Key principles:
1. Feedback should be inserted BEFORE the closing <|im_end|> token
2. The chat template structure must be preserved
3. Currently only supports Qwen3 (ChatML format)
"""

import torch
import logging
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


# Qwen3/ChatML special tokens
QWEN3_USER_END_TOKEN = '<|im_end|>'


def find_chat_template_insertion_point(
    prompt_token_ids: torch.Tensor,
    tokenizer
) -> Optional[int]:
    """
    Find the correct position to insert feedback in Qwen3 chat template.
    
    Qwen3 uses ChatML format:
        <|im_start|>user\n{content}<|im_end|>
                                      ^
                                      Insert here (before <|im_end|>)
    
    Args:
        prompt_token_ids: Token IDs of the prompt (shape: [seq_len])
        tokenizer: The tokenizer instance (Qwen3 tokenizer)
    
    Returns:
        Position index where feedback should be inserted, or None if <|im_end|> not found
    """
    # Encode the <|im_end|> token
    try:
        user_end_ids = tokenizer.encode(QWEN3_USER_END_TOKEN, add_special_tokens=False)
        if not user_end_ids:
            logger.warning(f"Failed to encode <|im_end|> token")
            return None
    except Exception as e:
        logger.warning(f"Error encoding <|im_end|> token: {e}")
        return None
    
    # Search for the <|im_end|> token from the end of the prompt
    # We search backwards because the user message is typically at the end
    prompt_ids = prompt_token_ids.tolist() if torch.is_tensor(prompt_token_ids) else list(prompt_token_ids)
    user_end_len = len(user_end_ids)
    
    for i in range(len(prompt_ids) - user_end_len, -1, -1):
        if prompt_ids[i:i + user_end_len] == user_end_ids:
            # Found the <|im_end|> token, insert before it
            logger.debug(f"Found <|im_end|> token at position {i}, inserting feedback before it")
            return i
    
    logger.warning(f"Could not find <|im_end|> token in prompt, appending to end")
    return None


def insert_feedback_into_chat_template(
    prompt_token_ids: torch.Tensor,
    feedback_token_ids: torch.Tensor,
    tokenizer
) -> torch.Tensor:
    """
    Insert feedback token IDs into the correct position in Qwen3 chat template.
    
    This function preserves the ChatML template structure by inserting feedback
    BEFORE the closing <|im_end|> token of the user message.
    
    Example (ChatML format):
        Original: <|im_start|>user\n{question}<|im_end|>
        With feedback: <|im_start|>user\n{question}\n{feedback}<|im_end|>
    
    Args:
        prompt_token_ids: Original prompt token IDs (shape: [seq_len])
        feedback_token_ids: Feedback token IDs to insert (shape: [feedback_len])
        tokenizer: The tokenizer instance (Qwen3)
    
    Returns:
        New prompt token IDs with feedback inserted (shape: [seq_len + feedback_len])
    """
    # Find insertion point (before <|im_end|>)
    insertion_point = find_chat_template_insertion_point(prompt_token_ids, tokenizer)
    
    # Convert to lists for easier manipulation
    prompt_ids = prompt_token_ids.tolist() if torch.is_tensor(prompt_token_ids) else list(prompt_token_ids)
    feedback_ids = feedback_token_ids.tolist() if torch.is_tensor(feedback_token_ids) else list(feedback_token_ids)
    
    if insertion_point is None:
        # Append to the end (fallback if <|im_end|> not found)
        new_prompt_ids = prompt_ids + feedback_ids
        logger.debug(f"Appending feedback to end: {len(prompt_ids)} + {len(feedback_ids)} = {len(new_prompt_ids)} tokens")
    else:
        # Insert before the <|im_end|> token
        new_prompt_ids = prompt_ids[:insertion_point] + feedback_ids + prompt_ids[insertion_point:]
        logger.debug(f"Inserting feedback at position {insertion_point}: "
                    f"{len(prompt_ids)} + {len(feedback_ids)} = {len(new_prompt_ids)} tokens")
    
    # Convert back to tensor
    return torch.tensor(new_prompt_ids, dtype=prompt_token_ids.dtype)


def insert_feedback_batch(
    prompt_token_ids_list: List[torch.Tensor],
    feedback_token_ids_list: List[Optional[torch.Tensor]],
    tokenizer
) -> List[torch.Tensor]:
    """
    Insert feedback into a batch of prompts (Qwen3/ChatML format).
    
    Args:
        prompt_token_ids_list: List of prompt token IDs
        feedback_token_ids_list: List of feedback token IDs (can contain None)
        tokenizer: The tokenizer instance (Qwen3)
    
    Returns:
        List of new prompt token IDs with feedback inserted
    """
    new_prompt_ids_list = []
    
    for prompt_ids, feedback_ids in zip(prompt_token_ids_list, feedback_token_ids_list):
        if feedback_ids is None or len(feedback_ids) == 0:
            # No feedback, keep original prompt
            new_prompt_ids_list.append(prompt_ids)
        else:
            # Insert feedback before <|im_end|>
            new_prompt_ids = insert_feedback_into_chat_template(
                prompt_ids, feedback_ids, tokenizer
            )
            new_prompt_ids_list.append(new_prompt_ids)
    
    return new_prompt_ids_list


def validate_chat_template_insertion(
    original_prompt_ids: torch.Tensor,
    new_prompt_ids: torch.Tensor,
    feedback_ids: torch.Tensor,
    tokenizer
) -> bool:
    """
    Validate that feedback was inserted correctly.
    
    This checks:
    1. New prompt is longer than original
    2. Feedback tokens are present in new prompt
    3. Original prompt structure is preserved
    
    Args:
        original_prompt_ids: Original prompt token IDs
        new_prompt_ids: New prompt with feedback inserted
        feedback_ids: Feedback token IDs
        tokenizer: The tokenizer instance
    
    Returns:
        True if validation passes, False otherwise
    """
    orig_len = len(original_prompt_ids)
    new_len = len(new_prompt_ids)
    feedback_len = len(feedback_ids)
    
    # Check 1: New prompt should be longer
    if new_len <= orig_len:
        logger.error(f"Validation failed: new prompt ({new_len}) is not longer than original ({orig_len})")
        return False
    
    # Check 2: Length should match
    expected_len = orig_len + feedback_len
    if new_len != expected_len:
        logger.warning(f"Length mismatch: expected {expected_len}, got {new_len}")
    
    # Check 3: Feedback tokens should be present
    new_ids_list = new_prompt_ids.tolist() if torch.is_tensor(new_prompt_ids) else list(new_prompt_ids)
    feedback_ids_list = feedback_ids.tolist() if torch.is_tensor(feedback_ids) else list(feedback_ids)
    
    # Simple check: feedback should be a subsequence of new prompt
    feedback_str = ' '.join(map(str, feedback_ids_list))
    new_str = ' '.join(map(str, new_ids_list))
    if feedback_str not in new_str:
        logger.warning("Validation warning: feedback tokens may not be properly inserted")
        return False
    
    logger.debug(f"Validation passed: {orig_len} -> {new_len} tokens (inserted {feedback_len} feedback tokens)")
    return True


# Utility function for debugging
def decode_and_print_prompt(
    prompt_ids: torch.Tensor,
    tokenizer,
    prefix: str = "Prompt"
):
    """
    Decode and print prompt for debugging.
    
    Args:
        prompt_ids: Token IDs to decode
        tokenizer: The tokenizer instance
        prefix: Prefix for the print statement
    """
    try:
        text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
        logger.info(f"{prefix} ({len(prompt_ids)} tokens):")
        logger.info(text)
    except Exception as e:
        logger.error(f"Failed to decode prompt: {e}")

