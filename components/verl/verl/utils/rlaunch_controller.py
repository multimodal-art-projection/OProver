#!/usr/bin/env python3
"""
Rlaunch Controller for verl

Fully mirrors steptron.utils.stepmind.RlaunchController.
Used to build and execute rlaunch commands.
"""

import os
import atexit
from subprocess import Popen


class RlaunchController:
    """
    Rlaunch Controller

    Mirrors steptron's RlaunchController.
    Builds and runs rlaunch commands.
    """

    def __init__(self, cfg):
        """
        Args:
            cfg: ResourceConfig instance
        """
        self.cfg = cfg

    def quote(self, s):
        """Quote a string if it contains spaces."""
        if " " in s:
            return f'"{s}"'
        return s

    def get_prefix(self) -> list[str]:
        """
        Build the rlaunch command prefix.

        Mirrors steptron's RlaunchController.get_prefix().
        """
        # Base resource config
        prefix = [
            f"rlaunch --private-machine {self.cfg.private_machine if hasattr(self.cfg, 'private_machine') else 'group'}",
            f"--cpu {self.cfg.cpu}",
            f"--gpu {self.cfg.gpu}",
            f"--memory {self.cfg.mem_gb * 1000}",
        ]

        # Replica config (maps to steptron's -P flag)
        if self.cfg.replica is not None and self.cfg.replica > 1:
            prefix.append(f"-P {self.cfg.replica}")

        # Restart strategy
        if hasattr(self.cfg, 'restart_on') and self.cfg.restart_on == "any":
            prefix.append(f"--replica-restart restart-all-on-failure")
        else:
            prefix.append(f"--replica-restart never")

        # GPU tags (positive/negative tags)
        if hasattr(self.cfg, 'positive_tags') and self.cfg.positive_tags:
            prefix.append(f"--positive-tags {','.join(self.cfg.positive_tags)}")
        if hasattr(self.cfg, 'negative_tags') and self.cfg.negative_tags:
            prefix.append(f"--negative-tags {','.join(self.cfg.negative_tags)}")

        # Network config
        if hasattr(self.cfg, 'host_network') and self.cfg.host_network:
            prefix.append(f"--host-network=true")

        # Resource waste flag
        if hasattr(self.cfg, 'i_know_i_am_wasting_resource') and self.cfg.i_know_i_am_wasting_resource:
            prefix.append(f"--i-know-i-am-wasting-resource=true")

        # Environment variables
        prefix += [f"-e {k}={self.quote(v)}" for k, v in self.cfg.envs.items()]

        # Preemptible
        if hasattr(self.cfg, 'preemptible') and self.cfg.preemptible is not None:
            prefix.append(f"--preemptible {'yes' if self.cfg.preemptible else 'no'}")

        # Custom resources (RDMA, etc.)
        if hasattr(self.cfg, 'custom_resources'):
            for res in self.cfg.custom_resources:
                prefix.append(f"--custom-resources {res.replace(':', '=')}")

        # Mounts
        if hasattr(self.cfg, 'mounts') and self.cfg.mounts:
            for mount in set(self.cfg.mounts):
                prefix.append(f'--mount "{mount}"')

        return prefix

    def run(
        self,
        command: str,
        charged_group: str,
        image: str = None,
        code_mount_point: str = None,
    ):
        """
        Execute the rlaunch command.

        Mirrors steptron's RlaunchController.run().

        Args:
            command: Command to run (e.g., "examples/sft/gsm8k/oprover_sft_config.py")
            charged_group: Billing group (e.g., "buffer")
            image: Docker image (optional)
            code_mount_point: Code mount point (optional)

        Returns:
            subprocess.Popen object
        """
        # Build command prefix
        prefix = self.get_prefix()
        prefix.append(f"--charged-group {charged_group}")

        # If using an image
        if image is not None:
            prefix += [
                f"--image {image}",
                f"--volume {self.quote(os.getcwd())}:{code_mount_point}",
                f"-w {code_mount_point}",
                f"-e PYTHONPATH={code_mount_point}",
            ]
            prefix_str = " ".join(x for x in prefix if x)

            # Create log directory
            os.makedirs("logs", exist_ok=True)

            # Build full command with logging
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_name = "oprover_sft"
            command_with_log = f"{command} 2>&1 | tee logs/{exp_name}_{timestamp}.log"
            full_command = f"{prefix_str} --entrypoint \"\" -- {command_with_log}"
        else:
            # No image (default)
            prefix_str = " ".join(x for x in prefix if x)

            # Use self.cfg.command template (mirrors steptron logic)
            # Placeholder substitutions:
            #   {COMMAND} -> python verl/tools/smartrun.py <config_file>
            # Note: {TORCHRUN} is not needed in verl since smartrun handles it internally
            actual_command = f"python verl/tools/smartrun.py {command}"

            # Apply command template if defined
            if hasattr(self.cfg, 'command') and self.cfg.command:
                # Replace placeholders
                wrapped_command = self.cfg.command.replace("{COMMAND}", actual_command)
                wrapped_command = wrapped_command.replace("{TORCHRUN}", "")
                full_command = f"{prefix_str} -- {wrapped_command}"
            else:
                # Default behavior (backward compatible)
                full_command = f"{prefix_str} -- {actual_command}"

        # Print command
        print(f"\n{'='*80}")
        print(f"Running Rlaunch Command:")
        print(f"{'='*80}")
        print(f"{full_command}")
        print(f"{'='*80}\n")

        # Execute command
        worker = Popen(
            full_command,
            shell=True,
            env=os.environ | self.cfg.envs
        )

        # Register cleanup handler
        atexit.register(worker.kill)

        return worker
