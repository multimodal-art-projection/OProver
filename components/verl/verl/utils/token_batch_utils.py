#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Token-level batch utilities for multi-round refinement RL training.

These helpers operate directly on token ids (no decode/encode round-trip),
support inserting exemplar feedback into chat prompts, and rebuild DataProto
batches from already-tokenized prompts/responses.
"""

import uuid
import torch
import numpy as np
import logging
from typing import List, Optional, Dict, Tuple, Union

from verl import DataProto

logger = logging.getLogger(__name__)


def add_exemplar_feedback_to_batch(
    batch: DataProto,
    exemplar_feedback_ids_list: List[Optional[torch.Tensor]],
    tokenizer,
    max_prompt_length: Optional[int] = None,
    truncation: str = "middle"
) -> DataProto:
    """
    Insert exemplar feedback into each prompt at the chat-template boundary.

    Operates at the token level (no decode/encode), inserting exemplar tokens
    immediately before the appropriate ``<|im_end|>`` of the user turn. If the
    resulting sequence exceeds ``max_prompt_length``, the tail is truncated.

    Args:
        batch: Source batch.
        exemplar_feedback_ids_list: Per-sample exemplar token ids; ``None`` skips that sample.
        tokenizer: Tokenizer used to locate chat-template special tokens.
        max_prompt_length: Hard cap on prompt length after insertion (``None`` = no cap).
        truncation: Accepted for backward compatibility; right-truncation is always used.
    """
    batch_size = len(batch.batch['input_ids'])
    new_input_ids = []
    new_attention_mask = []

    # Qwen2/2.5/3 chat template:
    #   <|im_start|>system\n...<|im_end|><|im_start|>user\n...<|im_end|>
    # Insertion point: right before the user's <|im_end|>.
    im_end_token_id = None
    im_start_token_id = None

    if hasattr(tokenizer, 'im_end_token_id'):
        im_end_token_id = tokenizer.im_end_token_id
    if hasattr(tokenizer, 'im_start_token_id'):
        im_start_token_id = tokenizer.im_start_token_id

    if im_end_token_id is None or im_start_token_id is None:
        vocab = tokenizer.get_vocab()
        if '<|im_end|>' in vocab:
            im_end_token_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
        if '<|im_start|>' in vocab:
            im_start_token_id = tokenizer.convert_tokens_to_ids('<|im_start|>')

    if im_end_token_id is None:
        raise ValueError(
            "Cannot find <|im_end|> token in tokenizer. "
            "This code only supports Qwen-style chat templates."
        )

    logger.info(f"Qwen3 tokens detected - im_start: {im_start_token_id}, im_end: {im_end_token_id}")

    truncation_stats = {'count': 0, 'original_lengths': [], 'truncated_lengths': []}

    for i in range(batch_size):
        input_ids = batch.batch['input_ids'][i]
        attention_mask = batch.batch['attention_mask'][i]

        # Strip padding on both ends.
        valid_idx = (attention_mask == 1).nonzero(as_tuple=True)[0]
        if len(valid_idx) > 0:
            start_idx = valid_idx[0].item()
            end_idx = valid_idx[-1].item() + 1
            input_ids_no_pad = input_ids[start_idx:end_idx]
            attention_mask_no_pad = attention_mask[start_idx:end_idx]
        else:
            logger.warning(f"Sample {i}: attention_mask is all zeros!")
            input_ids_no_pad = input_ids
            attention_mask_no_pad = attention_mask

        if exemplar_feedback_ids_list[i] is not None:
            exemplar_ids = exemplar_feedback_ids_list[i]
            im_end_positions = (input_ids_no_pad == im_end_token_id).nonzero(as_tuple=True)[0]

            if len(im_end_positions) == 0:
                raise ValueError(
                    f"Sample {i}: Cannot find <|im_end|> token in input. "
                    f"Please ensure the input follows the Qwen chat template format."
                )

            # Prefer the last <|im_end|> when the prompt contains both system and user blocks.
            if im_start_token_id is not None:
                im_start_positions = (input_ids_no_pad == im_start_token_id).nonzero(as_tuple=True)[0]
                if len(im_start_positions) >= 2 and len(im_end_positions) >= 2:
                    insert_pos = im_end_positions[-1].item()
                else:
                    insert_pos = im_end_positions[0].item()
            else:
                insert_pos = im_end_positions[-1].item()

            new_ids = torch.cat([
                input_ids_no_pad[:insert_pos],
                exemplar_ids,
                input_ids_no_pad[insert_pos:],
            ])
            new_mask = torch.ones_like(new_ids)
        else:
            new_ids = input_ids_no_pad
            new_mask = attention_mask_no_pad

        # Always right-truncate when over the prompt cap: head (question + feedback) is more important
        # than the tail (often just the closing tokens) for RAG + feedback prompts.
        if max_prompt_length is not None and len(new_ids) > max_prompt_length:
            original_len = len(new_ids)
            new_ids = new_ids[:max_prompt_length]
            new_mask = new_mask[:max_prompt_length]
            truncation_stats['count'] += 1
            truncation_stats['original_lengths'].append(original_len)
            truncation_stats['truncated_lengths'].append(len(new_ids))

        new_input_ids.append(new_ids)
        new_attention_mask.append(new_mask)

    if truncation_stats['count'] > 0:
        avg_original = sum(truncation_stats['original_lengths']) / truncation_stats['count']
        max_original = max(truncation_stats['original_lengths'])
        min_original = min(truncation_stats['original_lengths'])
        truncation_rate = (truncation_stats['count'] / batch_size) * 100
        logger.warning(
            f"Prompt truncation summary: {truncation_stats['count']}/{batch_size} samples truncated "
            f"({truncation_rate:.1f}%) | "
            f"Original length - avg: {avg_original:.0f}, max: {max_original}, min: {min_original} | "
            f"Truncated to: {max_prompt_length} tokens"
        )

    # Left-pad to a uniform length for generation.
    max_len = max(len(ids) for ids in new_input_ids)
    padded_input_ids = []
    padded_attention_mask = []

    for ids, mask in zip(new_input_ids, new_attention_mask):
        pad_len = max_len - len(ids)
        if pad_len > 0:
            padded_ids = torch.cat([
                torch.full((pad_len,), tokenizer.pad_token_id, dtype=ids.dtype),
                ids,
            ])
            padded_mask = torch.cat([torch.zeros(pad_len, dtype=mask.dtype), mask])
        else:
            padded_ids = ids
            padded_mask = mask

        padded_input_ids.append(padded_ids)
        padded_attention_mask.append(padded_mask)

    new_input_ids_tensor = torch.stack(padded_input_ids)
    new_attention_mask_tensor = torch.stack(padded_attention_mask)

    from verl.utils.model import compute_position_id_with_mask
    position_ids = compute_position_id_with_mask(new_attention_mask_tensor)

    new_batch = DataProto.from_single_dict({
        'input_ids': new_input_ids_tensor,
        'attention_mask': new_attention_mask_tensor,
        'position_ids': position_ids,
    })

    for key in batch.non_tensor_batch.keys():
        new_batch.non_tensor_batch[key] = batch.non_tensor_batch[key]
    for key in batch.meta_info.keys():
        new_batch.meta_info[key] = batch.meta_info[key]

    return new_batch


def extract_responses_from_output(
    output: DataProto,
    tokenizer,
    return_token_ids: bool = False,
    return_log_probs: bool = False
) -> Union[List[str], Tuple[List[str], List[torch.Tensor]], Tuple[List[str], List[torch.Tensor], List[torch.Tensor]]]:
    """
    Extract responses from a generate_sequences output.

    All modern rollout backends (vLLM/SGLang/HF/Naive) expose a pre-separated
    ``responses`` field, so we use it directly to avoid bug-prone manual
    splitting from ``sequences``.

    Args:
        output: Output of ``generate_sequences``; must contain ``responses``.
        tokenizer: Tokenizer used for decoding.
        return_token_ids: If ``True``, also return token ids (avoids re-encoding).
        return_log_probs: If ``True``, also return log probs when present.

    Returns:
        Strings, or ``(strings, ids)``, or ``(strings, ids, log_probs)``.

    Raises:
        ValueError: If ``output`` lacks the ``responses`` field.
    """
    if 'responses' not in output.batch:
        raise ValueError(
            "Output does not contain 'responses' field. "
            "All rollout implementations (vLLM, SGLang, HF, Naive) should provide this field."
        )

    response_sequences = output.batch['responses']

    has_log_probs = 'rollout_log_probs' in output.batch
    if return_log_probs and not has_log_probs:
        logger.warning("return_log_probs=True but 'rollout_log_probs' not found in output batch.")

    responses = []
    response_token_ids = [] if return_token_ids else None
    response_log_probs = [] if return_log_probs and has_log_probs else None

    for idx, response_ids in enumerate(response_sequences):
        if not isinstance(response_ids, torch.Tensor):
            response_ids = torch.tensor(response_ids)

        if len(response_ids) == 0:
            logger.warning(f"Sample {idx}: No response generated (empty response_ids)")

        text = tokenizer.decode(response_ids, skip_special_tokens=True)
        responses.append(text)

        if return_token_ids:
            valid_ids = response_ids
            log_probs = None

            if return_log_probs and has_log_probs:
                log_probs = output.batch['rollout_log_probs'][idx]
                if not isinstance(log_probs, torch.Tensor):
                    log_probs = torch.tensor(log_probs)

            # Strip padding first.
            if hasattr(tokenizer, 'pad_token_id') and tokenizer.pad_token_id is not None:
                pad_id = tokenizer.pad_token_id
                non_pad_mask = valid_ids != pad_id
                valid_ids = valid_ids[non_pad_mask]
                if log_probs is not None:
                    log_probs = log_probs[non_pad_mask]

            # Truncate at the first EOS to avoid trailing tokens that can break Lean4 verification.
            if hasattr(tokenizer, 'eos_token_id') and tokenizer.eos_token_id is not None:
                eos_id = tokenizer.eos_token_id
                eos_indices = (valid_ids == eos_id).nonzero(as_tuple=True)[0]
                if len(eos_indices) > 0:
                    first_eos_idx = eos_indices[0].item()
                    valid_ids = valid_ids[:first_eos_idx]
                    if log_probs is not None:
                        log_probs = log_probs[:first_eos_idx]

            response_token_ids.append(valid_ids)
            if response_log_probs is not None:
                response_log_probs.append(log_probs)

    if return_token_ids:
        if return_log_probs:
            return responses, response_token_ids, response_log_probs
        return responses, response_token_ids
    return responses


def rebuild_batch_from_token_ids(
    prompt_ids_list: List[torch.Tensor],
    response_ids_list: List[torch.Tensor],
    rewards: List[float],
    original_batch: DataProto,
    tokenizer,
    n_rollouts: int,
    max_length: int = 2048
) -> DataProto:
    """
    Rebuild a DataProto batch by concatenating prompt and response token ids.

    Args:
        prompt_ids_list: Per-sample prompt token ids.
        response_ids_list: Per-sample response token ids.
        rewards: Per-sample scalar rewards.
        original_batch: Original batch, used to propagate metadata.
        tokenizer: Tokenizer (for ``pad_token_id``).
        n_rollouts: Number of rollouts per prompt (for uid grouping).
        max_length: Hard cap on full sequence length.
    """
    batch_size = len(prompt_ids_list)

    full_sequences = []
    prompt_lengths = []

    for prompt_ids, response_ids in zip(prompt_ids_list, response_ids_list):
        if not isinstance(prompt_ids, torch.Tensor):
            prompt_ids = torch.tensor(prompt_ids)
        if not isinstance(response_ids, torch.Tensor):
            response_ids = torch.tensor(response_ids)

        full_seq = torch.cat([prompt_ids, response_ids])
        if len(full_seq) > max_length:
            full_seq = full_seq[:max_length]

        full_sequences.append(full_seq)
        prompt_lengths.append(len(prompt_ids))

    max_len = min(max([len(seq) for seq in full_sequences]), max_length)
    padded_sequences = []
    attention_masks = []

    for seq in full_sequences:
        pad_len = max_len - len(seq)
        if pad_len > 0:
            padded_seq = torch.cat([
                seq,
                torch.full((pad_len,), tokenizer.pad_token_id, dtype=seq.dtype),
            ])
            attention_mask = torch.cat([
                torch.ones(len(seq), dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ])
        else:
            padded_seq = seq
            attention_mask = torch.ones(len(seq), dtype=torch.long)

        padded_sequences.append(padded_seq)
        attention_masks.append(attention_mask)

    input_ids = torch.stack(padded_sequences)
    attention_mask = torch.stack(attention_masks)

    max_prompt_len = max(len(p) for p in prompt_ids_list)
    max_response_len = max(len(r) for r in response_ids_list)

    if max_response_len == 0:
        logger.warning("All response ids are empty! Setting min length to 1.")
        max_response_len = 1

    prompts_tensor = torch.full((batch_size, max_prompt_len), tokenizer.pad_token_id, dtype=torch.long)
    for i, p_ids in enumerate(prompt_ids_list):
        if not isinstance(p_ids, torch.Tensor):
            p_ids = torch.tensor(p_ids)
        start_idx = max_prompt_len - len(p_ids)
        prompts_tensor[i, start_idx:] = p_ids

    responses_tensor = torch.full((batch_size, max_response_len), tokenizer.pad_token_id, dtype=torch.long)
    for i, r_ids in enumerate(response_ids_list):
        if not isinstance(r_ids, torch.Tensor):
            r_ids = torch.tensor(r_ids)
        if len(r_ids) > 0:
            responses_tensor[i, :len(r_ids)] = r_ids

    from verl.utils.model import compute_position_id_with_mask
    position_ids = compute_position_id_with_mask(attention_mask)

    new_batch = DataProto.from_single_dict({
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'position_ids': position_ids,
        'sequences': input_ids,
        'prompts': prompts_tensor,
        'responses': responses_tensor,
    })

    # response_mask must match the responses tensor dimensions, not attention_mask.
    response_length = responses_tensor.size(1)
    response_mask = torch.zeros((batch_size, response_length), dtype=torch.long)
    for i in range(batch_size):
        prompt_len = min(prompt_lengths[i], max_len)
        seq_len = attention_mask[i].sum().item()
        if prompt_len < seq_len:
            actual_response_len = min(seq_len - prompt_len, response_length)
            response_mask[i, :actual_response_len] = 1

    new_batch.batch['response_mask'] = response_mask

    # Same uid for the n responses sampled from the same prompt.
    num_unique_prompts = batch_size // n_rollouts
    uids = []
    for i in range(num_unique_prompts):
        uid = str(uuid.uuid4())
        uids.extend([uid] * n_rollouts)

    new_batch.non_tensor_batch["uid"] = np.array(uids, dtype=object)

    _copy_metadata_to_batch(new_batch, original_batch, batch_size, n_rollouts)

    new_batch.meta_info["global_token_num"] = torch.sum(new_batch.batch["attention_mask"], dim=-1).tolist()
    for key in original_batch.meta_info.keys():
        if key not in new_batch.meta_info:
            new_batch.meta_info[key] = original_batch.meta_info[key]

    return new_batch


def rebuild_batch_from_responses(
    prompt_token_ids: List[torch.Tensor],
    exemplar_ids: List[Optional[torch.Tensor]],
    response_token_ids: List[List[int]],
    rewards: List[float],
    original_batch: DataProto,
    tokenizer,
    n_rollouts: int,
    max_length: int = 2048,
    max_response_length: Optional[int] = None,
    max_prompt_length: Optional[int] = None,
    truncation: str = "middle",
    uids: Optional[List[str]] = None,
    rollout_log_probs: Optional[List[torch.Tensor]] = None
) -> DataProto:
    """
    Rebuild a batch from already-tokenized prompts/exemplars/responses (zero re-encode).

    All inputs are token ids. ``prompt_token_ids`` come from the dataset, while
    ``exemplar_ids`` and ``response_token_ids`` come from
    ``exemplar_reward_manager``. Encoding stays in that module; this function
    only assembles the DataProto. Per-prompt ``uid``s are propagated to enable
    GRPO grouping.

    Args:
        prompt_token_ids: Per-sample prompt token ids (length ``batch_size * n_rollouts``).
        exemplar_ids: Per-sample exemplar token ids; ``None`` to skip.
        response_token_ids: Per-sample response token ids.
        rewards: Per-sample scalar rewards.
        original_batch: Original batch, used to propagate metadata.
        tokenizer: Tokenizer (only ``pad_token_id`` and chat-template handling).
        n_rollouts: Rollouts per prompt.
        max_length: Hard cap on full sequence length.
        max_response_length: If set, fixes the response tensor width to avoid dim mismatches.
        rollout_log_probs: Optional rollout-time log probs for importance sampling.
    """
    batch_size = len(prompt_token_ids)

    # prompt_token_ids are already truncated upstream; reuse as-is so rollout and training
    # see exactly the same prompt.
    final_prompt_token_ids = []
    for prompt_ids in prompt_token_ids:
        if isinstance(prompt_ids, torch.Tensor):
            prompt_tokens = prompt_ids.tolist() if prompt_ids.dim() > 0 else [prompt_ids.item()]
        else:
            prompt_tokens = prompt_ids
        final_prompt_token_ids.append(prompt_tokens)
    prompt_token_ids = final_prompt_token_ids

    prompt_lengths = []
    prompt_tokens_list = []
    response_tokens_list = []
    log_probs_list = []

    empty_response_count = 0
    for idx, (prompt_ids, response_ids) in enumerate(zip(prompt_token_ids, response_token_ids)):
        prompt_tokens = prompt_ids.tolist() if isinstance(prompt_ids, torch.Tensor) else prompt_ids
        response_tokens = response_ids if isinstance(response_ids, list) else response_ids.tolist()

        if len(response_tokens) == 0:
            empty_response_count += 1

        prompt_tokens_list.append(prompt_tokens)
        response_tokens_list.append(response_tokens)
        prompt_lengths.append(len(prompt_tokens))

        if rollout_log_probs is not None:
            lp = rollout_log_probs[idx]
            if not isinstance(lp, torch.Tensor):
                lp = torch.tensor(lp)
            log_probs_list.append(lp)

    # Build input_ids by left-padding prompts to a uniform length so responses align to the
    # tail of input_ids; megatron_actor relies on this layout to extract logprobs.
    max_prompt_len = max(prompt_lengths)
    max_response_len = max_response_length

    target_response_len = max_response_len
    target_full_len = max_prompt_len + target_response_len

    if target_full_len > max_length:
        logger.warning(f"target_full_len={target_full_len} > max_length={max_length}, using max_length")
        target_full_len = max_length
        target_response_len = max_length - max_prompt_len
        if target_response_len < 0:
            raise ValueError(f"max_prompt_len={max_prompt_len} exceeds max_length={max_length}")

    max_len = target_full_len
    if max_len == 0:
        raise ValueError("max_len is 0! Check max_response_length configuration.")

    full_sequences = []
    seq_masks = []

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        logger.warning("Tokenizer.pad_token_id is None! Using 0 as padding id.")
        pad_token_id = 0

    for p_tokens, r_tokens in zip(prompt_tokens_list, response_tokens_list):
        pad_len_p = max_prompt_len - len(p_tokens)
        padded_p = [pad_token_id] * pad_len_p + p_tokens

        full_seq = padded_p + r_tokens
        full_sequences.append(torch.tensor(full_seq, dtype=torch.long))

        mask = [0] * pad_len_p + [1] * len(p_tokens) + [1] * len(r_tokens)
        seq_masks.append(torch.tensor(mask, dtype=torch.long))

    if len(full_sequences) == 0:
        raise ValueError("No sequences to process! Check if responses are empty.")

    padded_sequences = []
    attention_masks = []

    for seq, mask in zip(full_sequences, seq_masks):
        if len(seq) > max_len:
            seq = seq[:max_len]
            mask = mask[:max_len]

        pad_len = max_len - len(seq)
        if pad_len > 0:
            padded_seq = torch.cat([seq, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            padded_mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)])
        else:
            padded_seq = seq
            padded_mask = mask

        padded_sequences.append(padded_seq)
        attention_masks.append(padded_mask)

    input_ids = torch.stack(padded_sequences)
    attention_mask = torch.stack(attention_masks)

    actual_max_len = max(len(r) for r in response_tokens_list) if response_tokens_list else 0
    if actual_max_len > max_response_len:
        truncated = sum(1 for r in response_tokens_list if len(r) > max_response_len)
        logger.warning(
            f"{truncated} responses exceed max_response_length={max_response_len}, will be truncated"
        )

    prompts_tensor = torch.full((batch_size, max_prompt_len), tokenizer.pad_token_id, dtype=torch.long)
    for i, p_tokens in enumerate(prompt_tokens_list):
        start_idx = max_prompt_len - len(p_tokens)
        prompts_tensor[i, start_idx:] = torch.tensor(p_tokens, dtype=torch.long)

    responses_tensor = torch.full((batch_size, max_response_len), tokenizer.pad_token_id, dtype=torch.long)
    rollout_log_probs_tensor = None
    if rollout_log_probs is not None:
        rollout_log_probs_tensor = torch.zeros((batch_size, max_response_len), dtype=torch.float32)

    for i, r_tokens in enumerate(response_tokens_list):
        if len(r_tokens) > 0:
            actual_len = min(len(r_tokens), max_response_len)
            responses_tensor[i, :actual_len] = torch.tensor(r_tokens[:actual_len], dtype=torch.long)

            if rollout_log_probs_tensor is not None:
                lp = log_probs_list[i]
                if len(lp) > actual_len:
                    lp = lp[:actual_len]
                elif len(lp) < actual_len:
                    actual_len = len(lp)

                rollout_log_probs_tensor[i, :actual_len] = lp

    from verl.utils.model import compute_position_id_with_mask
    position_ids = compute_position_id_with_mask(attention_mask)

    prompt_lengths_tensor = torch.tensor(prompt_lengths, dtype=torch.long)

    new_batch_dict = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'position_ids': position_ids,
        'sequences': input_ids,
        'prompts': prompts_tensor,
        'responses': responses_tensor,
        'prompt_lengths': prompt_lengths_tensor,
    }

    if rollout_log_probs_tensor is not None:
        new_batch_dict['rollout_log_probs'] = rollout_log_probs_tensor

    new_batch = DataProto.from_single_dict(new_batch_dict)

    # response_mask must match the responses tensor (entropy is computed on it),
    # not attention_mask.
    response_mask = torch.zeros((batch_size, max_response_len), dtype=torch.long)
    for i in range(batch_size):
        response_len = min(len(response_tokens_list[i]), max_response_len)
        if response_len > 0:
            response_mask[i, :response_len] = 1

    new_batch.batch['response_mask'] = response_mask

    # GRPO needs (batch, response_length) reward tensors. Place the scalar reward on
    # the last valid token rather than broadcasting across the whole response.
    reward_scalars = torch.tensor(rewards, dtype=torch.float32)
    token_level_rewards = torch.zeros_like(response_mask, dtype=torch.float32)

    lengths = response_mask.sum(dim=-1).long()
    lengths = torch.max(lengths, torch.tensor(1, device=lengths.device))

    batch_indices = torch.arange(reward_scalars.size(0), device=response_mask.device)
    last_token_indices = lengths - 1
    token_level_rewards[batch_indices, last_token_indices] = reward_scalars.to(token_level_rewards.device)
    token_level_rewards = token_level_rewards * response_mask.float()
    token_level_scores = token_level_rewards.clone()

    new_batch.batch['token_level_rewards'] = token_level_rewards
    new_batch.batch['token_level_scores'] = token_level_scores

    # Same uid for the n responses sampled from the same prompt (required for GRPO).
    if uids is None:
        num_unique_prompts = batch_size // n_rollouts
        uids = []
        for i in range(num_unique_prompts):
            uid = str(uuid.uuid4())
            uids.extend([uid] * n_rollouts)
    elif len(uids) != batch_size:
        raise ValueError(
            f"Provided uids length ({len(uids)}) does not match batch_size ({batch_size})"
        )

    new_batch.non_tensor_batch["uid"] = np.array(uids, dtype=object)

    _copy_metadata_to_batch(new_batch, original_batch, batch_size, n_rollouts)

    new_batch.meta_info["global_token_num"] = torch.sum(new_batch.batch["attention_mask"], dim=-1).tolist()
    for key in original_batch.meta_info.keys():
        if key not in new_batch.meta_info:
            new_batch.meta_info[key] = original_batch.meta_info[key]

    return new_batch


def _copy_metadata_to_batch(
    new_batch: DataProto,
    original_batch: DataProto,
    batch_size: int,
    n_rollouts: int
):
    """
    Copy non-tensor metadata from ``original_batch`` to ``new_batch``.

    Handles both single-round (``new_size = original_size * n_rollouts``) and
    multi-round (``new_size`` is a multiple of that) cases by repeating rollout
    and round dimensions.
    """
    original_batch_size = len(original_batch.batch['input_ids'])
    expected_single_round_size = original_batch_size * n_rollouts

    if batch_size >= expected_single_round_size and batch_size % expected_single_round_size == 0:
        num_repeats = batch_size // expected_single_round_size
    else:
        num_repeats = 1
        if batch_size > expected_single_round_size:
            logger.warning(
                f"Batch size {batch_size} is not a multiple of {expected_single_round_size}. "
                "Metadata alignment may be incorrect."
            )
            num_repeats = (batch_size + expected_single_round_size - 1) // expected_single_round_size

    for key in original_batch.non_tensor_batch.keys():
        if key == 'uid' and key in new_batch.non_tensor_batch:
            continue

        original_items = original_batch.non_tensor_batch[key]
        if isinstance(original_items, (np.ndarray, list)):
            if len(original_items) != original_batch_size:
                logger.warning(
                    f"Metadata key '{key}' length {len(original_items)} != original batch size "
                    f"{original_batch_size}. Skipping."
                )
                continue

            # Expand rollout dim: [A, B] -> [A, A, B, B] (n_rollouts=2)
            expanded_items = []
            for item in original_items:
                expanded_items.extend([item] * n_rollouts)
            # Expand round dim: [A, A, B, B] -> [A, A, B, B, A, A, B, B] (num_repeats=2)
            final_items = expanded_items * num_repeats
            final_items = final_items[:batch_size]
            new_batch.non_tensor_batch[key] = np.array(final_items, dtype=object)

    # Keep formal_statement and lean_code in sync for backward compatibility.
    has_stmt = 'formal_statement' in new_batch.non_tensor_batch
    has_code = 'lean_code' in new_batch.non_tensor_batch

    if has_stmt and not has_code:
        new_batch.non_tensor_batch['lean_code'] = new_batch.non_tensor_batch['formal_statement']
    elif has_code and not has_stmt:
        new_batch.non_tensor_batch['formal_statement'] = new_batch.non_tensor_batch['lean_code']


def create_batch_from_prompts(
    prompts: Union[List[str], List[torch.Tensor]],
    tokenizer,
    max_length: int = 2048
) -> DataProto:
    """
    Create a DataProto batch from a list of prompts (strings or token ids).

    Passing token ids skips encoding entirely; pass strings to tokenize here.
    """
    from verl.utils.model import compute_position_id_with_mask

    if prompts and isinstance(prompts[0], torch.Tensor):
        prompt_ids_list = prompts

        max_len = min(max([len(ids) for ids in prompt_ids_list]), max_length)
        padded_ids = []
        attention_masks = []

        for ids in prompt_ids_list:
            if len(ids) > max_len:
                ids = ids[:max_len]

            pad_len = max_len - len(ids)
            if pad_len > 0:
                padded = torch.cat([
                    torch.full((pad_len,), tokenizer.pad_token_id, dtype=ids.dtype),
                    ids,
                ])
                mask = torch.cat([
                    torch.zeros(pad_len, dtype=torch.long),
                    torch.ones(len(ids), dtype=torch.long),
                ])
            else:
                padded = ids
                mask = torch.ones(len(ids), dtype=torch.long)

            padded_ids.append(padded)
            attention_masks.append(mask)

        input_ids = torch.stack(padded_ids)
        attention_mask = torch.stack(attention_masks)

        batch_dict = {'input_ids': input_ids, 'attention_mask': attention_mask}
    else:
        encoded = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        )
        batch_dict = {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
        }

    position_ids = compute_position_id_with_mask(batch_dict['attention_mask'])
    batch_dict['position_ids'] = position_ids

    return DataProto.from_single_dict(batch_dict)


def extract_prompt_ids_from_batch(batch: DataProto) -> List[torch.Tensor]:
    """Extract per-sample prompt token ids from a batch, stripping padding."""
    prompt_ids_list = []

    input_ids = batch.batch['input_ids']
    attention_mask = batch.batch['attention_mask']

    for ids, mask in zip(input_ids, attention_mask):
        valid_idx = (mask == 1).nonzero(as_tuple=True)[0]
        if len(valid_idx) > 0:
            start_idx = valid_idx[0].item()
            end_idx = valid_idx[-1].item() + 1
            valid_ids = ids[start_idx:end_idx]
        else:
            valid_ids = ids

        prompt_ids_list.append(valid_ids)

    return prompt_ids_list

