"""
Feedback management for iterative refinement.

This module was moved from verl.trainer.ppo.feedback to verl.utils.feedback
as it's algorithm-agnostic and can be used by PPO, GRPO, SPPO and other RL algorithms.
"""

from .feedback_manager import FeedbackManager
from .chat_template_utils import (
    insert_feedback_into_chat_template,
    find_chat_template_insertion_point,
    insert_feedback_batch,
    validate_chat_template_insertion,
    decode_and_print_prompt
)

__all__ = [
    'FeedbackManager',
    'insert_feedback_into_chat_template',
    'find_chat_template_insertion_point',
    'insert_feedback_batch',
    'validate_chat_template_insertion',
    'decode_and_print_prompt'
]

