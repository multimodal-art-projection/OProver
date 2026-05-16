#!/usr/bin/env python3
"""
Torchrun utilities for verl

Adapted from steptron.utils.stepmind.spawn_tasks for single-node multi-GPU torchrun.
"""

import os
import subprocess
from pathlib import Path


def spawn_torchrun_task(
    exp,
    command: str,
    background: bool = True,
    log_file: str = None,
):
    """
    Launch a torchrun task.

    Args:
        exp: BaseExp instance
        command: Command to run (config file path)
        background: Whether to run in the background
        log_file: Path to log file

    Returns:
        subprocess.Popen object (if background=True)
        subprocess.CompletedProcess object (if background=False)
    """
    # Build torchrun command
    torchrun_cmd = exp.build_torchrun_command()

    # Set environment variables
    env = exp.get_environment()

    # Print info
    print("=" * 80)
    print("Spawning Torchrun Task")
    print("=" * 80)
    print(f"Config file: {command}")
    print(f"GPU count: {exp.nproc_per_node}")
    print(f"Background: {background}")
    if log_file:
        print(f"Log file: {log_file}")
    print()
    print("Command:")
    print(" ".join(torchrun_cmd))
    print("=" * 80)
    print()

    # Execute command
    if background:
        # Run in background, redirect output to log file
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, 'w') as f:
                process = subprocess.Popen(
                    torchrun_cmd,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=Path.cwd()
                )
            print(f"Task started in background (PID: {process.pid})")
            print(f"\nMonitor logs:")
            print(f"  tail -f {log_file}")
            return process
        else:
            # Run in background without redirecting output
            process = subprocess.Popen(
                torchrun_cmd,
                env=env,
                cwd=Path.cwd()
            )
            print(f"Task started in background (PID: {process.pid})")
            return process
    else:
        # Run in foreground
        result = subprocess.run(
            torchrun_cmd,
            env=env,
            cwd=Path.cwd()
        )
        return result



