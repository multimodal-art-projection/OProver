#!/usr/bin/env python3
"""
Utility script to run commands uniformly across all nodes on a Ray cluster.

Usage:
    python run_commands_on_ray_cluster.py "nvidia-smi"
    python run_commands_on_ray_cluster.py "pkill -f llamafactory"
    python run_commands_on_ray_cluster.py "hostname" --address "<head-ip>:6379"

Notes:
    - The command runs once on each cluster node.
    - The master IP is auto-detected from the default route (must run on the head node).
    - The cluster address can also be specified via --address.
    - Network connection mode is used to avoid Unix socket issues.
"""

import argparse
import os
import socket
import subprocess
import time
import uuid
from typing import Any, Dict, List

import ray


@ray.remote
def run_command_on_node(command: str, stream_output: bool = False) -> Dict[str, Any]:
    """Execute a shell command on a single node."""
    try:
        hostname = socket.gethostname()
        node_ip = ray.util.get_node_ip_address()

        if stream_output:
            print(f"[{hostname}] Starting command (streaming)...")
            result = subprocess.run(
                command,
                shell=True,
                executable='/bin/bash',
                capture_output=False,
                text=True,
                timeout=18000,
            )
            return {
                "hostname": hostname,
                "node_ip": node_ip,
                "command": command,
                "returncode": result.returncode,
                "stdout": "(Streaming output redirected to log file)",
                "stderr": "",
                "success": result.returncode == 0,
            }
        else:
            result = subprocess.run(
                command,
                shell=True,
                executable='/bin/bash',
                capture_output=True,
                text=True,
                timeout=18000,
            )
            return {
                "hostname": hostname,
                "node_ip": node_ip,
                "command": command,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "success": result.returncode == 0,
            }
    except subprocess.TimeoutExpired:
        return {
            "hostname": socket.gethostname(),
            "node_ip": ray.util.get_node_ip_address(),
            "command": command,
            "returncode": -1,
            "stdout": "",
            "stderr": "Command timed out",
            "success": False,
        }
    except Exception as e:
        return {
            "hostname": socket.gethostname(),
            "node_ip": ray.util.get_node_ip_address(),
            "command": command,
            "returncode": -1,
            "stdout": "",
            "stderr": str(e),
            "success": False,
        }


def _auto_detect_head_address() -> str:
    """Auto-detect the head node's address from the default route."""
    try:
        result = subprocess.run(
            ['ip', 'route', 'get', '8.8.8.8'],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            import re
            match = re.search(r'src\s+([\d.]+)', result.stdout)
            if match:
                host_ip = match.group(1)
                print(f"Auto-detected head IP (default route): {host_ip}")
                return f"{host_ip}:6380"
        raise ValueError("ip route command failed")
    except Exception as e:
        print(f"Default route failed ({e}), trying hostname -I")
        try:
            result = subprocess.run(
                ['hostname', '-I'],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                host_ip = result.stdout.strip().split()[0]
                print(f"Warning: using first IP from hostname -I: {host_ip} (may be inaccurate)")
                return f"{host_ip}:6379"
        except Exception as e2:
            print(f"Failed to get local IP: {e2}, using 'auto' mode")
        return 'auto'


def run_command_on_all_nodes(
    command: str,
    address: str = None,
    batch_size: int = None,
    batch_delay: int = 15,
    distributed_mode: bool = False,
) -> List[Dict[str, Any]]:
    """Run a command on all nodes of a Ray cluster."""
    if not ray.is_initialized():
        if address is None:
            address = _auto_detect_head_address()
        print(f"Connecting to Ray cluster: {address}")
        os.environ['RAY_RAYLET_CLIENT_CONNECT_TIMEOUT_MILLISECONDS'] = '20000'
        # Force network connection mode to avoid Unix socket issues.
        # See: https://github.com/ray-project/ray/issues/44431
        ray.init(
            address=address,
            _node_ip_address='127.0.0.1',
            ignore_reinit_error=True,
        )

    nodes = ray.nodes()
    alive_nodes = [node for node in nodes if node['Alive']]

    head_ip = None
    exp_id = None
    if distributed_mode:
        if address:
            head_ip = address.split(':')[0]
        # Put the head node first, then sort the rest by IP.
        alive_nodes.sort(key=lambda x: (
            0 if head_ip and x.get('NodeManagerAddress') == head_ip else 1,
            x.get('NodeManagerAddress', ''),
        ))
        exp_id = str(uuid.uuid4())[:8]
        print(f"\nDistributed training enabled, EXP_ID: {exp_id}")
        if head_ip:
            print(f"Head node ({head_ip}) will be assigned Rank 0")
        print("RLAUNCH_REPLICA will be assigned 0, 1, 2, ... in IP order")

    print(f"\nDiscovered {len(alive_nodes)} active node(s):")
    for i, node in enumerate(alive_nodes):
        role_str = ""
        if distributed_mode:
            role_str = f" [Rank {i}]"
            if head_ip and node.get('NodeManagerAddress') == head_ip:
                role_str += " (HEAD)"
        print(
            f"  Node {i+1}{role_str}: {node.get('NodeManagerAddress', 'N/A')} "
            f"(CPU: {node['Resources'].get('CPU', 0)}, "
            f"GPU: {node['Resources'].get('GPU', 0)})"
        )

    print(f"\nExecuting command on all nodes: {command}")
    print("=" * 80)

    def _build_command(global_idx: int) -> tuple:
        """Return (final_command, stream_output) for a given rank index."""
        if not distributed_mode:
            return command, False
        master_addr = alive_nodes[0].get('NodeManagerAddress', '127.0.0.1')
        env_vars = (
            f"export EXP_ID={exp_id}; "
            f"export RLAUNCH_REPLICA={global_idx}; "
            f"export RLAUNCH_REPLICA_TOTAL={len(alive_nodes)}; "
            f"export MASTER_ADDR={master_addr}; "
            f"export MASTER_PORT=29500; "
        )
        # Stream output only for Rank 0 (head node).
        return env_vars + command, global_idx == 0

    if batch_size is None or batch_size >= len(alive_nodes):
        print(f"Executing on all {len(alive_nodes)} node(s)...")
        futures = []
        for i, node in enumerate(alive_nodes):
            final_command, stream = _build_command(i)
            if stream:
                print(f"  -> Rank 0 (Head) will enable real-time log streaming")
            future = run_command_on_node.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node['NodeID'],
                    soft=False,
                )
            ).remote(final_command, stream_output=stream)
            futures.append(future)
        results = ray.get(futures)
    else:
        print(
            f"Launch in batches: per batch {batch_size} node(s), "
            f"delay between batches {batch_delay} seconds"
        )
        results = []
        # Batched launch in distributed mode assumes the head node lands in the first
        # batch (IP sort guarantees this when --address is set).
        for batch_idx in range(0, len(alive_nodes), batch_size):
            batch_nodes = alive_nodes[batch_idx:batch_idx + batch_size]
            batch_num = batch_idx // batch_size + 1
            total_batches = (len(alive_nodes) + batch_size - 1) // batch_size

            print(f"\n--- Batch {batch_num}/{total_batches}: starting {len(batch_nodes)} node(s) ---")

            batch_futures = []
            for j, node in enumerate(batch_nodes):
                global_idx = batch_idx + j
                print(f"  Queuing node: {node.get('NodeManagerAddress', 'N/A')}")
                final_command, _ = _build_command(global_idx)
                future = run_command_on_node.options(
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node['NodeID'],
                        soft=False,
                    )
                ).remote(final_command)
                batch_futures.append(future)

            batch_results = ray.get(batch_futures)
            results.extend(batch_results)
            success_in_batch = sum(1 for r in batch_results if r['success'])
            print(f"Batch {batch_num} complete: {success_in_batch}/{len(batch_results)} succeeded")

            if batch_idx + batch_size < len(alive_nodes):
                print(f"  Waiting {batch_delay} seconds before next batch...")
                time.sleep(batch_delay)

    for i, result in enumerate(results):
        print(f"\nNode {i+1} - {result['hostname']} ({result['node_ip']}):")
        print("-" * 80)
        if result['success']:
            print(f"OK (returncode: {result['returncode']})")
            if result['stdout']:
                print(f"\nstdout:\n{result['stdout']}")
        else:
            print(f"FAIL (returncode: {result['returncode']})")
            if result['stderr']:
                print(f"\nstderr:\n{result['stderr']}")

    return results


def run_python_function_on_all_nodes(func, *args, **kwargs) -> List[Any]:
    """Run a Ray-decorated Python function on every node of the cluster."""
    if not ray.is_initialized():
        ray.init(address="auto", ignore_reinit_error=True)

    nodes = ray.nodes()
    alive_nodes = [node for node in nodes if node['Alive']]

    futures = []
    for node in alive_nodes:
        future = func.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node['NodeID'],
                soft=False,
            )
        ).remote(*args, **kwargs)
        futures.append(future)

    return ray.get(futures)


def main():
    parser = argparse.ArgumentParser(
        description="Run a command on all nodes of a Ray cluster (must run on the head node).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "nvidia-smi"
  %(prog)s "pkill -f llamafactory"
  %(prog)s "hostname" --address "<head-ip>:6379"
  %(prog)s "bash start_server.sh" --batch-size 3 --batch-delay 20
        """,
    )
    parser.add_argument("command", type=str, help="shell command to execute on all nodes")
    parser.add_argument(
        "--address",
        type=str,
        default=None,
        help="Ray cluster address (default: auto-detected from default route; must be run on the head node)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="number of nodes per batch (default: None, all nodes start at once)",
    )
    parser.add_argument(
        "--batch-delay",
        type=int,
        default=15,
        help="wait time between batches in seconds (default: 15)",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="enable distributed training mode (auto-inject EXP_ID, RLAUNCH_REPLICA, RLAUNCH_REPLICA_TOTAL, etc.)",
    )

    args = parser.parse_args()

    try:
        results = run_command_on_all_nodes(
            args.command,
            args.address,
            batch_size=args.batch_size,
            batch_delay=args.batch_delay,
            distributed_mode=args.distributed,
        )

        success_count = sum(1 for r in results if r['success'])
        total_count = len(results)

        print("\n" + "=" * 80)
        print(f"Execution complete: {success_count}/{total_count} node(s) succeeded")
        print("=" * 80)

        if success_count < total_count:
            exit(1)

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()
