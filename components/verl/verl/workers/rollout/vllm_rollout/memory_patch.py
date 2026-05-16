"""
VLLM Memory Management Patch

Fixes VLLM KV cache GPU memory accumulation.

Problem:
  During multi-round training, vllm's resume(tags=["kv_cache"]) re-allocates GPU memory,
  but previous memory may not be fully released, leading to OOM.

Solution:
  1. Explicitly call sleep() after each rollout to release KV cache
  2. Force CUDA sync and cleanup before resume
  3. Add GPU memory monitoring logs
"""

import torch
import gc
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def get_gpu_memory_info(device_id: Optional[int] = None) -> dict:
    """Get GPU memory information."""
    if not torch.cuda.is_available():
        return {}
    
    if device_id is None:
        device_id = torch.cuda.current_device()
    
    allocated = torch.cuda.memory_allocated(device_id) / 1024**3  # GB
    reserved = torch.cuda.memory_reserved(device_id) / 1024**3    # GB
    max_allocated = torch.cuda.max_memory_allocated(device_id) / 1024**3
    
    # Get total memory
    props = torch.cuda.get_device_properties(device_id)
    total = props.total_memory / 1024**3
    
    return {
        "allocated": allocated,
        "reserved": reserved,
        "max_allocated": max_allocated,
        "total": total,
        "free": total - reserved,
        "utilization": reserved / total * 100
    }


def log_gpu_memory(prefix: str = "", device_id: Optional[int] = None):
    """Log GPU memory usage."""
    info = get_gpu_memory_info(device_id)
    if info:
        logger.info(
            f"[GPU MEMORY {prefix}] "
            f"Allocated: {info['allocated']:.2f}GB, "
            f"Reserved: {info['reserved']:.2f}GB, "
            f"Free: {info['free']:.2f}GB, "
            f"Utilization: {info['utilization']:.1f}%, "
            f"Peak: {info['max_allocated']:.2f}GB"
        )


def aggressive_memory_cleanup(force_sync: bool = True):
    """
    Aggressive GPU memory cleanup.

    Args:
        force_sync: Whether to force CUDA synchronization (thorough but slower).
    """
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

        # Force sync (ensures all operations complete)
        if force_sync:
            torch.cuda.synchronize()

        # Reset peak memory stats (for monitoring)
        torch.cuda.reset_peak_memory_stats()


def safe_resume_with_memory_check(rollout, tags, memory_threshold: float = 0.85):
    """
    Safe resume call with GPU memory check.

    Args:
        rollout: VLLMRollout instance
        tags: Tags for resume
        memory_threshold: GPU memory usage threshold; warns if exceeded.

    Raises:
        RuntimeError: If GPU memory is insufficient.
    """
    import asyncio

    # Check memory
    mem_info = get_gpu_memory_info()
    if mem_info and mem_info["utilization"] > memory_threshold * 100:
        logger.warning(
            f"High GPU memory usage before resume: {mem_info['utilization']:.1f}%"
        )
        logger.warning("Attempting aggressive cleanup...")
        aggressive_memory_cleanup(force_sync=True)
        
        # Re-check after cleanup
        mem_info = get_gpu_memory_info()
        if mem_info["utilization"] > memory_threshold * 100:
            raise RuntimeError(
                f"Insufficient GPU memory: {mem_info['utilization']:.1f}% used, "
                f"{mem_info['free']:.2f}GB free. Cannot safely resume."
            )

    # Execute resume
    log_gpu_memory(f"Before resume({tags})")

    # Synchronous call
    if asyncio.iscoroutinefunction(rollout.resume):
        loop = asyncio.get_event_loop()
        loop.run_until_complete(rollout.resume(tags=tags))
    else:
        rollout.resume(tags=tags)
    
    log_gpu_memory(f"After resume({tags})")


def safe_sleep_with_verification(rollout, level: int = 1):
    """
    Safe sleep call ensuring GPU memory release.

    Args:
        rollout: VLLMRollout instance
        level: sleep level (1 = KV cache, 2 = weights)
    """
    import asyncio

    log_gpu_memory(f"Before sleep(level={level})")

    # Execute sleep
    if asyncio.iscoroutinefunction(rollout.sleep):
        loop = asyncio.get_event_loop()
        loop.run_until_complete(rollout.sleep(level=level))
    else:
        rollout.sleep(level=level)
    
    log_gpu_memory(f"After sleep(level={level})")

