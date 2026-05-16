"""
Data collection utilities for RL training.

This module was moved from verl.trainer.ppo.utils to verl.utils.data_collection
as it's algorithm-agnostic and can be used by any RL trainer.
"""

from .save_successful_proofs import (
    save_successful_proofs,
    save_all_proofs_with_verification,
    create_summary_stats,
    clean_qwen3_template
)

__all__ = [
    'save_successful_proofs',
    'save_all_proofs_with_verification',
    'create_summary_stats',
    'clean_qwen3_template'
]

