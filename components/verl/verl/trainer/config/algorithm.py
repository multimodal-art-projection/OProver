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

from dataclasses import dataclass, field
from typing import Any, Optional

from verl.base_config import BaseConfig

__all__ = ["AlgoConfig", "FilterGroupsConfig", "KLControlConfig"]


@dataclass
class KLControlConfig(BaseConfig):
    """Configuration for KL control.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        type (str): Type of KL control. Can be "fixed" or "adaptive".
        kl_coef (float): Initial coefficient for KL penalty.
        horizon (int): Horizon value for adaptive controller.
        target_kl (float): Target KL divergence for adaptive controller.
    """

    type: str = "fixed"
    kl_coef: float = 0.001
    horizon: int = 10000
    target_kl: float = 0.1


@dataclass
class FilterGroupsConfig(BaseConfig):
    """Configuration for filter groups (used in DAPO and Entropy).

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        enable (bool): Whether to enable filter groups.
        metric (Optional[str]): Metric to use for filtering: "acc", "score", "seq_reward", "seq_final_reward", etc.
        max_num_gen_batches (int): Non-positive values mean no upper limit.
    """

    enable: bool = False
    metric: Optional[str] = None
    max_num_gen_batches: int = 0


@dataclass
class AlgoConfig(BaseConfig):
    """Configuration for the algorithm.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        gamma (float): Discount factor for future rewards.
        lam (float): Trade-off between bias and variance in the GAE estimator.
        adv_estimator (str): Advantage estimator type: "gae", "grpo", "reinforce_plus_plus", etc.
        norm_adv_by_std_in_grpo (bool): Whether to normalize advantages by std (specific to GRPO).
        adv_norm_mode (str): Advantage normalization mode: "group" (standard GRPO, normalize by group std),
            "batch" (ScaleRL, normalize by batch std after group centering),
            or "decoupled" (BroRL-style, group centering then global batch mean/std). Default: "group".
        use_kl_in_reward (bool): Whether to enable in-reward KL penalty.
        kl_penalty (str): How to estimate KL divergence: "kl", "abs", "mse", "low_var_kl", or "full".
        kl_ctrl (KLControlConfig): KL control configuration.
        use_pf_ppo (bool): Whether to enable preference feedback PPO.
        pf_ppo (dict[str, Any]): Preference feedback PPO settings.
        filter_groups (Optional[FilterGroupsConfig]): Filter groups configuration, used in DAPO and Entropy
        rollout_is_threshold (Optional[float]): Upper threshold for IS weights. null = disabled,
            float value = enabled (compute weights and metrics). This is the main on/off switch.
        rollout_is_threshold_lower (Optional[float]): Lower threshold for IS weights. If None, defaults to 1/upper.
        rollout_is_level (str): Aggregation level: "token", "sequence", or "geometric".
        rollout_is_mode (str): Bounding mode: "truncate" (cap upper only), "clip" (zero outside bounds),
            or "none" (no truncation/clipping; unbiased, for PG-Seq-IS).
        rollout_is_veto_threshold (float): Per-token veto threshold for catastrophic outliers.
        rollout_is (bool): Whether to apply IS weights to policy loss. True = apply weights,
            False = compute metrics only (useful for monitoring before enabling correction). Default: False.
        apply_length_penalty (bool): Whether to apply Short-RL length penalty to rewards. Default: False.
        short_rl_tau_rel (float): Relative threshold for Short-RL length penalty. Default: 0.1.
        short_rl_tau_abs (float): Absolute threshold for Short-RL length penalty. Default: 0.0.
        short_rl_beta (float): Beta parameter for Short-RL length penalty. Default: 0.5.
        clip_ratio_c (float): Lower bound of the ratio for dual-clip PPO. Default: 3.0.
        minirl_epsilon_high (float): Upper epsilon for MiniRL policy loss. Default: 0.27.
        minirl_epsilon_low (float): Lower epsilon for MiniRL policy loss. Default: 0.2.
        minirl_tis_threshold (float): TIS threshold for MiniRL/CISPO. Default: 5.0.
        cispo_epsilon (Optional[float]): Epsilon for CISPO policy loss. If None, uses minirl_tis_threshold.
        enable_per_prompt_refinement (bool): Whether to enable per-prompt refinement (multi-round RL). Default: False.
        max_refinement_rounds (int): Maximum number of refinement rounds per prompt. Default: 3.
        exemplar_strategy (str): Strategy for selecting exemplars: "random" or "error_count". Default: "random".
        max_exemplars_per_prompt (int): Maximum number of exemplars to include per prompt. Default: 1.
        feedback_strategy (str): Feedback strategy: "per_rollout" or "per_prompt". Default: "per_rollout".
        merge_rounds_for_update (bool): Whether to merge data from multiple rounds for a single update. Default: False.
    """

    gamma: float = 1.0
    lam: float = 1.0
    adv_estimator: str = "gae"
    norm_adv_by_std_in_grpo: bool = True
    # Advantage normalization mode: "group" (GRPO default), "batch" (ScaleRL), or "decoupled" (BroRL)
    adv_norm_mode: str = "group"
    use_kl_in_reward: bool = False
    kl_penalty: str = "kl"
    kl_ctrl: KLControlConfig = field(default_factory=KLControlConfig)
    use_pf_ppo: bool = False
    pf_ppo: dict[str, Any] = field(default_factory=dict)
    filter_groups: Optional[FilterGroupsConfig] = None
    # Rollout Importance Sampling (replaces legacy tis_imp_ratio_cap)
    # Controls computation of IS weights and mismatch metrics
    rollout_is_threshold: Optional[float] = None  # null = disabled, float = enabled
    rollout_is_threshold_lower: Optional[float] = None
    rollout_is_level: str = "token"
    rollout_is_mode: str = "truncate"
    rollout_is_veto_threshold: Optional[float] = 1e-4
    # Controls whether to apply IS weights to policy loss (only if rollout_is_threshold is set)
    # True = apply weights to loss, False = compute metrics only (no weight application)
    rollout_is: bool = False
    # Short-RL length penalty settings
    apply_length_penalty: bool = False
    short_rl_tau_rel: float = 0.1
    short_rl_tau_abs: float = 0.0
    short_rl_beta: float = 0.5
    # Dual-clip PPO settings
    clip_ratio_c: float = 3.0
    # MiniRL / CISPO settings
    minirl_epsilon_high: float = 0.27
    minirl_epsilon_low: float = 0.2
    minirl_tis_threshold: float = 5.0
    cispo_epsilon: Optional[float] = None
    # Per-prompt refinement settings (multi-round RL)
    enable_per_prompt_refinement: bool = False
    max_refinement_rounds: int = 3
    exemplar_strategy: str = "random"  # "random" or "error_count"
    max_exemplars_per_prompt: int = 1
    feedback_strategy: str = "per_rollout"  # "per_rollout" or "per_prompt"
    merge_rounds_for_update: bool = False
    # PKPO (Pass@K Policy Optimization) settings
    # Reference: https://arxiv.org/abs/2505.15201v4
    pkpo_k: int = 8  # Fixed k value for pass@k optimization (used when pkpo_k_schedule is None)
    pkpo_k_schedule: Optional[str] = None  # Dynamic k schedule: "step1:k1,step2:k2,..." e.g. "0:16,100:4,200:1"
