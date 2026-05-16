"""
Pass@K Policy Optimization (PKPO) - Reward Transformations and Advantage Estimators.

Reference: "Pass@K Policy Optimization: Solving Harder Reinforcement Learning Problems"
           Walder & Karkhanis, Google DeepMind, 2025.
           https://arxiv.org/abs/2505.15201v4

This module implements the PKPO reward transformation that enables direct optimization
of the pass@k metric. The key function `sloo_minus_one` transforms per-sample rewards
to optimize for the expected maximum reward over k samples.

Key features:
- Supports arbitrary k <= n (not just k=n as in prior work [TZSM25])
- Dynamic k annealing during training (e.g., start with k=16, anneal to k=1)
- Low-variance unbiased gradient estimation via subset averaging
- Drop-in replacement for standard RL reward transformations

Usage (from shell script):
    algorithm.adv_estimator=pkpo
    ++algorithm.pkpo_k=8                              # Fixed k
    ++algorithm.pkpo_k_schedule="0:16,100:4,200:1"   # Dynamic k annealing
"""

import logging
from collections import defaultdict
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ============================================================================
# Core PKPO Transformation Functions
# Ported from Paper Listing 1 (Appendix B)
# ============================================================================


def _m_normed(N: int, K: int, i: int, j: int) -> float:
    """Compute normalized matrix element m_{ij} / C(n, k).

    This computes the weight contributions for the max@k gradient estimator.
    See Equations (20) and (21) in the paper.

    Args:
        N: Total number of samples in the group.
        K: The k value for pass@k.
        i: Row index (sample index, 0-based).
        j: Column index (reward index, 0-based).

    Returns:
        The normalized weight m_{ij} / C(n, k).
    """
    if i == j and i >= K - 1:
        # Diagonal: Equation (20), normalized via Equation (14)
        numer = np.arange(i - K + 2, i + 1, dtype=np.float64)
        denom = np.arange(N - K + 2, N + 1, dtype=np.float64)
        prod_val = np.prod(numer / denom) if len(numer) > 0 else 1.0
        return float(K / (N - K + 1) * prod_val)
    elif j > i and j >= K - 1 and K >= 2:
        # Off-diagonal: Equation (21), normalized
        numer = np.arange(j - K + 2, j, dtype=np.float64)
        denom = np.arange(N - K + 2, N, dtype=np.float64)
        prod_val = np.prod(numer / denom) if len(numer) > 0 else 1.0
        return float(K / (N - K + 1) * (K - 1) / N * prod_val)
    return 0.0


def _m_diagonal(N: int, K: int) -> np.ndarray:
    """Compute diagonal elements of the normalized M matrix.

    Returns array of m_{ii} / C(n, k) for i = 0, ..., N-1.
    See Line 14 of Listing 1.
    """
    return np.array([_m_normed(N, K, i, i) for i in range(N)], dtype=np.float64)


def _delta(N: int, K: int, i: int) -> float:
    """Compute delta for the recursion: m_{i,i+1} - m_{i+1,i+1} (normalized).

    See Line 21 of Listing 1.
    """
    return _m_normed(N, K, i, i + 1) - _m_normed(N, K, i + 1, i + 1)


def _deltas(N: int, K: int) -> np.ndarray:
    """Compute all deltas for the recursion.

    See Line 24 of Listing 1.
    """
    if N < 2:
        return np.array([], dtype=np.float64)
    return np.array([_delta(N - 1, K, i) for i in range(N - 2)], dtype=np.float64)


def _sorted_apply(func):
    """Decorator: sort input ascending, apply func, unsort output.

    This ensures the mathematical derivation (which assumes sorted rewards)
    is correctly applied to unsorted input. See Line 27 of Listing 1.
    """

    def inner(x: np.ndarray, *args, **kwargs) -> np.ndarray:
        i_sort = np.argsort(x)
        func_x = np.zeros_like(x, dtype=np.float64)
        sorted_x = x[i_sort].astype(np.float64)
        func_x[i_sort] = func(sorted_x, *args, **kwargs)
        return func_x

    return inner


@_sorted_apply
def _s(g: np.ndarray, K: int) -> np.ndarray:
    """Compute s_i from Equation (19) - the base PKPO gradient estimator.

    Assumes g is sorted (handled by @_sorted_apply decorator).
    See Line 36 of Listing 1.

    Args:
        g: Sorted reward vector, shape (N,).
        K: The k value for pass@k (K >= 1).

    Returns:
        Transformed rewards s_i, shape (N,).
    """
    N = len(g)
    if N == 0:
        return np.zeros(0, dtype=np.float64)

    c = g * _m_diagonal(N, K)
    deltas = _deltas(N + 1, K)
    if len(deltas) > 0 and N > 1:
        c[: (N - 1)] += g[1:] * deltas
    return np.cumsum(c[::-1])[::-1]


@_sorted_apply
def _b(g: np.ndarray, K: int) -> np.ndarray:
    """Compute b_i^{(K)} baseline from the proof of Theorem 6.

    Assumes g is sorted (handled by @_sorted_apply decorator).
    See Line 44 of Listing 1.

    Args:
        g: Sorted reward vector, shape (N,).
        K: The k value for the baseline statistic (K >= 1).

    Returns:
        Baseline values b_i^{(K)}, shape (N,).
    """
    N = len(g)
    if N <= 1:
        return np.zeros(N, dtype=np.float64)

    w = (_m_diagonal(N - 1, K) * np.arange(1, N)).astype(np.float64)
    deltas = _deltas(N, K)
    if len(deltas) > 0 and N > 2:
        w[1:] += deltas * np.arange(1, N - 1)

    c1 = np.array([(w * g[1:]).sum()], dtype=np.float64)
    c2 = (g[:-1] - g[1:]) * w
    return np.cumsum(np.concatenate((c1, c2)))


def sloo(g: np.ndarray, K: int) -> np.ndarray:
    """PKPO transformation with leave-one-out baseline: s_i^{(loo)} from Equation (29).

    Args:
        g: Reward vector for a single group (unsorted), shape (n,).
        K: The k value for pass@k optimization (K >= 2).

    Returns:
        Transformed rewards, shape (n,).
    """
    return _s(g, K) - _b(g, K) / (len(g) - 1)


def sloo_minus_one(g: np.ndarray, K: int) -> np.ndarray:
    """PKPO transformation with max@(k-1) leave-one-out baseline: s_i^{(loo-1)} from Equation (33).

    This is the RECOMMENDED transformation from the paper. It uses max_g@(k-1) subsets
    as the baseline, which provides lower variance than the LOO baseline (sloo) while
    retaining unbiasedness. See Figure 4 in the paper for variance comparison.

    This is the main entry point for PKPO reward transformation.

    Args:
        g: Reward vector for a single group/prompt (unsorted), shape (n,).
           n must be >= K.
        K: The k value for pass@k optimization (K >= 2).
           For K=1, use standard advantage computation instead.

    Returns:
        Transformed rewards, shape (n,). These transformed rewards serve directly
        as the advantages in the policy gradient, replacing standard GRPO advantage.

    Raises:
        AssertionError: If K < 2 or n < K.
    """
    assert K >= 2, f"sloo_minus_one requires K >= 2 (got K={K}). For K=1, use standard GRPO."
    N = len(g)
    assert N >= K, f"Need n >= k, got n={N}, k={K}"

    s_val = _s(g, K)
    b_val = _b(g, K - 1)
    return s_val - b_val * K / (K - 1) / N


def rho(g: np.ndarray, K: int) -> float:
    """Unbiased estimator of max_g@k from Equation (12).

    Useful for evaluation metrics, not for training.

    Args:
        g: Reward vector (unsorted), shape (n,).
        K: The k value.

    Returns:
        Estimated max_g@k value (scalar).
    """
    return float((np.sort(g) * _m_diagonal(len(g), K)).sum())


# ============================================================================
# Dynamic K Schedule
# ============================================================================


def resolve_pkpo_k(pkpo_k: int, pkpo_k_schedule: Optional[str], global_steps: int) -> int:
    """Resolve the current PKPO k value based on the schedule and current step.

    Supports dynamic k annealing as described in Section 5.2.3 of the paper.
    The paper demonstrates that starting with high k (exploration phase) and
    annealing to k=1 (consolidation phase) improves both pass@k and pass@1.

    Args:
        pkpo_k: Default/fixed k value (used when no schedule is provided).
        pkpo_k_schedule: Schedule string in format "step1:k1,step2:k2,...".
            Example: "0:16,100:4,200:1" means:
                - Steps 0-99:  k=16 (exploration phase)
                - Steps 100-199: k=4  (transition phase)
                - Steps 200+:  k=1  (consolidation phase)
            If None or empty, uses pkpo_k as fixed value.
        global_steps: Current training step number.

    Returns:
        The resolved k value for the current step (always >= 1).
    """
    if not pkpo_k_schedule:
        return max(1, pkpo_k)

    # Parse schedule: "step1:k1,step2:k2,..."
    schedule = []
    for entry in pkpo_k_schedule.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) == 2:
            try:
                step, k = int(parts[0].strip()), int(parts[1].strip())
                schedule.append((step, k))
            except ValueError:
                logger.warning(f"Invalid PKPO schedule entry: '{entry}', skipping")
                continue

    if not schedule:
        return max(1, pkpo_k)

    # Sort by step (ascending)
    schedule.sort(key=lambda x: x[0])

    # Find the entry with the largest step <= global_steps
    current_k = schedule[0][1]  # default to first entry's k
    for step, k in schedule:
        if step <= global_steps:
            current_k = k
        else:
            break

    return max(1, current_k)


# ============================================================================
# PKPO Advantage Estimator (registered in core_algos.py)
# ============================================================================


def compute_pkpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    config=None,
    global_steps: int = 0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute advantage using PKPO (Pass@K Policy Optimization).

    For k=1: Falls back to standard GRPO vectorized advantage (no transformation).
    For k>=2: Applies the sloo_minus_one transformation per group, then optionally
              normalizes by batch standard deviation.

    This function groups samples by prompt UID, applies the PKPO transformation
    to each group's rewards, and returns the transformed advantages.

    Args:
        token_level_rewards: Token-level reward scores, shape (bs, response_length).
        response_mask: Response mask, shape (bs, response_length).
        index: UID array for grouping samples by prompt, shape (bs,).
        epsilon: Small value for numerical stability. Default: 1e-6.
        norm_adv_by_std_in_grpo: Whether to normalize advantages. Default: True.
        config: Algorithm configuration (AlgoConfig or DictConfig).
            Expected keys: pkpo_k, pkpo_k_schedule, adv_norm_mode.
        global_steps: Current training step (for dynamic k scheduling).
        **kwargs: Additional keyword arguments (ignored, for compatibility).

    Returns:
        advantages: Transformed advantages, shape (bs, response_length).
        returns: Same as advantages (for API compatibility).
    """
    from verl.trainer.ppo.core_algos import get_config_value

    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1)  # (bs,)

        # Resolve current k from config + schedule
        pkpo_k = get_config_value(config, "pkpo_k", 8)
        pkpo_k_schedule = get_config_value(config, "pkpo_k_schedule", None)
        current_k = resolve_pkpo_k(pkpo_k, pkpo_k_schedule, global_steps)

        logger.info(f"[PKPO] step={global_steps}, current_k={current_k}")

        if current_k <= 1:
            # For k=1, fall back to standard GRPO vectorized advantage
            # (PKPO with k=1 is equivalent to standard pass@1 optimization)
            from verl.trainer.ppo.core_algos import compute_grpo_vectorized_outcome_advantage

            return compute_grpo_vectorized_outcome_advantage(
                token_level_rewards=token_level_rewards,
                response_mask=response_mask,
                index=index,
                epsilon=epsilon,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                config=config,
            )

        # Group rewards by prompt UID
        bsz = scores.shape[0]
        id2indices = defaultdict(list)
        for i in range(bsz):
            id2indices[index[i]].append(i)

        # Apply PKPO transformation per group
        transformed_scores = torch.zeros_like(scores)
        pkpo_applied_count = 0
        pkpo_fallback_count = 0

        for uid, indices in id2indices.items():
            group_rewards = scores[indices].cpu().numpy().astype(np.float64)
            n = len(group_rewards)

            if n < 2:
                # Single sample: can't apply PKPO, set advantage to 0
                transformed_scores[indices[0]] = 0.0
                pkpo_fallback_count += 1
                continue

            # Clamp k to group size (need k <= n)
            k_effective = min(current_k, n)

            if k_effective < 2:
                # k_effective < 2 after clamping: fall back to group mean subtraction
                group_mean = group_rewards.mean()
                for j, idx in enumerate(indices):
                    transformed_scores[idx] = float(group_rewards[j] - group_mean)
                pkpo_fallback_count += 1
                continue

            # Apply PKPO sloo_minus_one transformation
            try:
                pkpo_rewards = sloo_minus_one(group_rewards, k_effective)
                for j, idx in enumerate(indices):
                    transformed_scores[idx] = float(pkpo_rewards[j])
                pkpo_applied_count += 1
            except Exception as e:
                # Fallback to group mean subtraction on error
                logger.warning(f"[PKPO] sloo_minus_one failed for group {uid} "
                               f"(n={n}, k={k_effective}): {e}. Falling back to mean subtraction.")
                group_mean = group_rewards.mean()
                for j, idx in enumerate(indices):
                    transformed_scores[idx] = float(group_rewards[j] - group_mean)
                pkpo_fallback_count += 1

        if pkpo_applied_count > 0 or pkpo_fallback_count > 0:
            logger.info(f"[PKPO] Applied PKPO to {pkpo_applied_count} groups, "
                        f"fallback for {pkpo_fallback_count} groups")

        # Optional normalization
        # Modes:
        #   "batch"     (ScaleRL): divide by batch std only
        #   "decoupled" (REINFORCE++w/Baseline, BroRL): subtract batch mean, then divide by batch std
        #   "group"     (Standard GRPO): divide by group std
        #   other/none: no normalization
        adv_norm_mode = get_config_value(config, "adv_norm_mode", "batch")

        if norm_adv_by_std_in_grpo:
            # Identify near-zero samples (from groups where all rewards are identical)
            non_zero_mask = transformed_scores.abs() > epsilon

            if adv_norm_mode == "batch":
                # ScaleRL: Normalize by global batch standard deviation
                # a_i = transformed_i / std_batch
                if non_zero_mask.any():
                    batch_std = torch.std(transformed_scores[non_zero_mask])
                    if batch_std > epsilon:
                        transformed_scores = transformed_scores / (batch_std + epsilon)
                    zero_var_mask = ~non_zero_mask
                    if zero_var_mask.any():
                        response_mask[zero_var_mask] = 0

            elif adv_norm_mode == "decoupled":
                # REINFORCE++w/Baseline (BroRL): Subtract batch mean, then divide by batch std
                # a_i = (transformed_i - mean_batch) / std_batch
                #
                # Rationale: sloo_minus_one already applies a per-group LOO baseline,
                # but the batch-level mean of these transformed scores may not be zero
                # (different groups have different reward distributions / PKPO weights).
                # Subtracting batch mean centers the advantages globally, improving
                # gradient stability — same principle as REINFORCE++w/Baseline (Eq.6+7).
                if non_zero_mask.any():
                    batch_mean = torch.mean(transformed_scores[non_zero_mask])
                    batch_std = torch.std(transformed_scores[non_zero_mask])
                    if batch_std > epsilon:
                        transformed_scores = torch.where(
                            non_zero_mask,
                            (transformed_scores - batch_mean) / (batch_std + epsilon),
                            torch.zeros_like(transformed_scores),
                        )
                    else:
                        transformed_scores = torch.where(
                            non_zero_mask,
                            transformed_scores - batch_mean,
                            torch.zeros_like(transformed_scores),
                        )
                    zero_var_mask = ~non_zero_mask
                    if zero_var_mask.any():
                        response_mask[zero_var_mask] = 0

            elif adv_norm_mode == "group":
                # Standard GRPO: Normalize by group standard deviation
                from verl.utils import as_torch_index, group_mean_std

                g = as_torch_index(index, device=scores.device)
                # Note: transformed_scores are already centered by PKPO transformation
                # We only divide by group std, no additional centering
                _, std_g, _ = group_mean_std(transformed_scores, g, eps=epsilon)
                group_std = std_g[g]
                valid = group_std > epsilon
                transformed_scores = torch.where(
                    valid,
                    transformed_scores / (group_std + epsilon),
                    torch.zeros_like(transformed_scores),
                )
                response_mask[~valid] = 0
            # adv_norm_mode == "none" or other: no normalization

        advantages = transformed_scores.unsqueeze(-1) * response_mask
        return advantages, advantages


def compute_hybrid_pkpo_short_rl_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    config=None,
    global_steps: int = 0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hybrid PKPO + Short-RL advantage estimator.

    Applies Short-RL length penalty to rewards first, then applies PKPO transformation.
    This combines exploration benefits of PKPO with the length optimization of Short-RL.

    Args:
        Same as compute_pkpo_outcome_advantage.

    Returns:
        Same as compute_pkpo_outcome_advantage.
    """
    from verl.trainer.ppo.core_algos import get_config_value

    # First apply Short-RL length penalty if configured
    apply_length_penalty = get_config_value(config, "apply_length_penalty", False)

    if apply_length_penalty:
        from verl.utils import as_torch_index

        scores = token_level_rewards.sum(dim=-1)
        g = as_torch_index(index, device=scores.device)
        tau_rel = get_config_value(config, "short_rl_tau_rel", 0.1)
        tau_abs = get_config_value(config, "short_rl_tau_abs", 0.0)
        beta = get_config_value(config, "short_rl_beta", 0.5)

        lengths = response_mask.sum(dim=-1).float()
        is_correct = scores > 0.5
        G = int(torch.max(g).item()) + 1 if g.numel() > 0 else 0

        if G > 0 and is_correct.any():
            l_min_g = torch.full((G,), float("inf"), device=scores.device, dtype=scores.dtype)
            l_max_g = torch.full((G,), float("-inf"), device=scores.device, dtype=scores.dtype)
            g_c = g[is_correct]
            l_c = lengths[is_correct]

            if hasattr(l_min_g, "index_reduce_"):
                l_min_g.index_reduce_(0, g_c, l_c, reduce="amin", include_self=True)
                l_max_g.index_reduce_(0, g_c, l_c, reduce="amax", include_self=True)
            else:
                l_min_g.scatter_reduce_(0, g_c, l_c, reduce="amin", include_self=True)
                l_max_g.scatter_reduce_(0, g_c, l_c, reduce="amax", include_self=True)

            l_min_s = l_min_g[g]
            l_max_s = l_max_g[g]
            tolerance = tau_abs + l_min_s * tau_rel
            safe_length = l_min_s + tolerance
            valid_mask = is_correct & (l_min_s != float("inf"))
            length_rewards = torch.zeros_like(scores)

            if valid_mask.any():
                l_curr = lengths[valid_mask]
                l_min = l_min_s[valid_mask]
                l_max = l_max_s[valid_mask]
                safe = safe_length[valid_mask]
                bonus_mask = l_curr <= safe
                denom = l_max - l_min
                denom = torch.where(denom < 1e-3, torch.ones_like(denom), denom)
                penalty_ratio = (l_curr - l_min) / denom
                r_penalty = beta - penalty_ratio
                r_final = torch.where(
                    bonus_mask,
                    torch.tensor(beta, device=scores.device, dtype=scores.dtype),
                    r_penalty,
                )
                length_rewards[valid_mask] = r_final

            # Modify token_level_rewards in-place (add length penalty to last token)
            token_level_rewards = token_level_rewards.clone()
            # Find last valid token position for each sample
            last_pos = response_mask.sum(dim=-1).long() - 1
            last_pos = last_pos.clamp(min=0)
            for i in range(token_level_rewards.shape[0]):
                token_level_rewards[i, last_pos[i]] += length_rewards[i]

    # Then apply PKPO transformation
    return compute_pkpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
        epsilon=epsilon,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        config=config,
        global_steps=global_steps,
        **kwargs,
    )
