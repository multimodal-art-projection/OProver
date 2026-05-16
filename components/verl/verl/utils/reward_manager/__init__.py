"""
Reward managers for iterative refinement and exemplar-based learning.

This module was moved from verl.trainer.ppo.reward_manager to verl.utils.reward_manager
as it's algorithm-agnostic and can be used by PPO, GRPO, SPPO and other RL algorithms.
"""

from .refactored_exemplar_reward_manager import (
    compute_rewards_with_refinement
)

__all__ = [
    'compute_rewards_with_refinement'
]

