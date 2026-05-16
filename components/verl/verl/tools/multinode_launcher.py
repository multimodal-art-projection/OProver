#!/usr/bin/env python3
"""
Multi-Node Launcher for verl

Launch distributed training automatically across multiple machines
"""

import os
import sys
import time
import subprocess
import argparse
from pathlib import Path
from typing import List

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))


class MultiNodeLauncher:
    """
    Multi-node launcher
    
    Automatically start torchrun across multiple machines to coordinate distributed training
    """
    
    def __init__(self, exp, log_dir: str = None):
        """
        InitializeMulti-node launcher
        
        Args:
            exp: BaseExp instance
            log_dir: log dir
        """
        self.exp = exp
        self.resource_cfg = exp.resource_cfg
        self.log_dir = log_dir or "./logs"
        
        # Check if multi-node config
        if not self.resource_cfg.is_multi_node():
            raise ValueError("MultiNodeLauncher Only for multi-node training (replica > 1)")
    
    def launch_all_nodes(self):
        """Start training on all nodes"""
        print("\n" + "=" * 80)
        print("🚀 Starting multi-node distributed training")
        print("=" * 80)
        
        # Print resource config
        self.resource_cfg.print_summary()
        
        # Print config summary
        self.exp.print_summary()
        
        # Sanity check
        from verl.exp.base_exp import sanity_check
        err = sanity_check(self.exp)
        if err is not None:
            print(f"\n⛔ Sanity Check failed:")
            print(err)
            response = input("\nPress Enter to ignore and continue, or Ctrl+C to cancel: ")
        
        # All nodes launched
        processes = []
        
        if len(self.resource_cfg.nodes) > 0:
            # Have explicit node list, launching one by one
            for node_rank, node_addr in enumerate(self.resource_cfg.nodes):
                process = self._launch_on_node(node_rank, node_addr)
                processes.append(process)
                time.sleep(2)  # Stagger launches to avoid contention
        else:
            # No node list, launching current node only
            print(f"\n⚠️  WARN: no nodes list, launching current node only (rank={self.resource_cfg.node_rank})")
            process = self._launch_local_node(self.resource_cfg.node_rank)
            processes.append(process)
        
        print("\n" + "=" * 80)
        print("✅ All nodes started")
        print("=" * 80)
        
        # Waiting for all processes
        if processes:
            print(f"\nWaiting for training to complete... (Ctrl+C to stop)")
            try:
                for process in processes:
                    if process:
                        process.wait()
            except KeyboardInterrupt:
                print("\n\n🛑 Interrupt signal received, stopping all processes...")
                for process in processes:
                    if process and process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)
    
    def _launch_on_node(self, node_rank: int, node_addr: str):
        """
        Start training on specified node
        
        Args:
            node_rank: node rank
            node_addr: node address
        
        Returns:
            subprocess.Popen object
        """
        is_master = (node_rank == 0)
        marker = "🎯 Master" if is_master else "📡 Worker"
        
        print(f"\n{marker} node #{node_rank}: {node_addr}")
        
        # Build command
        cmd = self.exp.build_torchrun_command(node_rank=node_rank)
        cmd_str = " ".join(cmd)
        
        # Set environment variables
        env = self.exp.get_environment()
        
        # Prepare log file
        os.makedirs(self.log_dir, exist_ok=True)
        log_file = os.path.join(self.log_dir, f"node_{node_rank}_{node_addr.replace('.', '_')}.log")
        
        if node_addr == "localhost" or node_addr == "127.0.0.1":
            # localnode
            print(f"  execute: {cmd_str}")
            print(f"  log: {log_file}")
            
            with open(log_file, 'w') as f:
                process = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=project_root
                )
            
            print(f"  ✓ started (PID: {process.pid})")
            return process
        else:
            # Remote node, launch via SSH
            ssh_cmd = self._build_ssh_command(node_addr, cmd_str, env, log_file)
            print(f"  SSH: {ssh_cmd}")
            print(f"  log: {log_file} (remote))")
            
            process = subprocess.Popen(
                ssh_cmd,
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
            print(f"  ✓ launched via SSH")
            return process
    
    def _launch_local_node(self, node_rank: int):
        """Start training on the local node (no SSH)."""
        print(f"\nLaunching local node (rank={node_rank})")
        
        # Build command
        cmd = self.exp.build_torchrun_command(node_rank=node_rank)
        cmd_str = " ".join(cmd)
        
        # Set environment variables
        env = self.exp.get_environment()
        
        # Prepare log file
        os.makedirs(self.log_dir, exist_ok=True)
        log_file = os.path.join(self.log_dir, f"node_{node_rank}_local.log")
        
        print(f"  execute: {cmd_str}")
        print(f"  log: {log_file}")
        
        with open(log_file, 'w') as f:
            process = subprocess.Popen(
                cmd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=project_root
            )
        
        print(f"  ✓ started (PID: {process.pid})")
        return process
    
    def _build_ssh_command(self, node_addr: str, remote_cmd: str, env: dict, log_file: str):
        """
        Build SSH command
        
        Args:
            node_addr: node address
            remote_cmd: Remote command
            env: environment variables
            log_file: log file path
        
        Returns:
            SSH command string
        """
        # Build environment variables setup
        env_str = " ".join([f"{k}={v}" for k, v in env.items()])
        
        # SSH user
        ssh_user = self.resource_cfg.ssh_user or os.getenv("USER")
        
        # SSH key
        ssh_key_opt = ""
        if self.resource_cfg.ssh_key:
            ssh_key_opt = f"-i {self.resource_cfg.ssh_key}"
        
        # work dir
        work_dir = project_root
        
        # Build remote command
        remote_full_cmd = f"cd {work_dir} && {env_str} {remote_cmd}"
        
        # Build SSH command
        ssh_cmd = (
            f"ssh {ssh_key_opt} -o StrictHostKeyChecking=no "
            f"{ssh_user}@{node_addr} "
            f"'{remote_full_cmd} > {log_file} 2>&1' &"
        )
        
        return ssh_cmd


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Multi-node distributed training launcher",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        "exp",
        help="Config file path"
    )
    
    parser.add_argument(
        "--log-dir",
        default="./logs",
        help="log dir"
    )
    
    args, extra_args = parser.parse_known_args()
    
    # Load config file
    from verl.utils.general import get_object_from_file
    from verl.exp.base_exp import BaseExp
    
    exp: BaseExp = get_object_from_file(args.exp, "Exp")()
    
    # Apply CLI args
    exp.update_from_args(extra_args)
    
    # Check for resource_cfg
    if not hasattr(exp, 'resource_cfg'):
        print("❌ Error: exp config must define resource_cfg (ResourceConfig)")
        sys.exit(1)
    
    # Start multi-node training
    launcher = MultiNodeLauncher(exp, log_dir=args.log_dir)
    launcher.launch_all_nodes()


if __name__ == "__main__":
    main()

