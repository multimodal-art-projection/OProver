#!/usr/bin/env python3
"""
Resource Configuration for Multi-Node Training

Mirrors steptron.exp.base_exp.ResourceConfig
"""

from typing import Dict, List, Optional


class ResourceConfig:
    """
    
    """
    
    def __init__(self):
        self.replica = 1
        """Number of machines (nnodes)."""
        
        self.gpu = 8
        """GPUs per machine (nproc_per_node)."""
        
        self.master_addr = "localhost"
        """Master node address."""
        
        self.master_port = 29500
        """Master node port."""
        
        self.node_rank = 0
        """Current node rank (0 = master)."""
        
        self.envs = {
            "DISTRIBUTED_JOB": "true",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "TOKENIZERS_PARALLELISM": "true",
        }
        
        self.nodes = []
        """List of nodes, e.g. ['192.168.1.10', '192.168.1.11']."""
        
        self.ssh_user = None
        """SSH username."""
        
        self.ssh_key = None
        """SSH key path."""
        
        self.command = "{TORCHRUN} {COMMAND}"
        """
        - TORCHRUN: 'torchrun --nproc-per-node ... --nnodes ... --node-rank ...'
        """
    
    def sanity_check(self):
        """Validate the configuration."""
        if self.replica > 1:
            if self.master_addr == "localhost":
                raise ValueError("master_addr cannot be localhost for multi-node training")
            
            if len(self.nodes) > 0 and len(self.nodes) != self.replica:
                raise ValueError(
                    f"nodes length ({len(self.nodes)}) must equal replica ({self.replica})"
                )
        
        if self.gpu <= 0:
            raise ValueError(f"gpu must be > 0, got: {self.gpu}")
        
        if self.master_port <= 0 or self.master_port > 65535:
            raise ValueError(f"master_port must be in 1-65535, got: {self.master_port}")
    
    def get_world_size(self):
        """Total world size."""
        return self.replica * self.gpu
    
    def is_multi_node(self):
        """Whether this is a multi-node setup."""
        return self.replica > 1
    
    def build_torchrun_args(self, node_rank: Optional[int] = None):
        """
        
        Args:
            node_rank: Node rank; defaults to self.node_rank when None.
        
        Returns:
        """
        if node_rank is None:
            node_rank = self.node_rank
        
        args = [
            "torchrun",
            f"--nproc_per_node={self.gpu}",
            f"--nnodes={self.replica}",
            f"--node_rank={node_rank}",
            f"--master_addr={self.master_addr}",
            f"--master_port={self.master_port}",
        ]
        
        return args
    
    def print_summary(self):
        """Print a resource summary."""
        print("\n" + "=" * 80)
        print("🖥️  Resource Configuration")
        print("=" * 80)
        
        print(f"Machines: {self.replica}")
        print(f"GPUs per machine: {self.gpu}")
        print(f"Total GPUs: {self.get_world_size()}")
        
        if self.is_multi_node():
            print(f"\nMulti-node config:")
            print(f"  Master address: {self.master_addr}")
            print(f"  Master port: {self.master_port}")
            print(f"  Node rank: {self.node_rank}")
            
            if self.nodes:
                print(f"  Nodes:")
                for i, node in enumerate(self.nodes):
                    marker = "✓ Master" if i == 0 else "  Worker"
                    print(f"    [{i}] {node} {marker}")
        else:
            print(f"Mode: single-node multi-GPU")
        
        print("=" * 80)


class LocalResourceConfig(ResourceConfig):
    """Convenience class for local single-node config."""
    
    def __init__(self, gpu=8):
        super().__init__()
        self.replica = 1
        self.gpu = gpu
        self.master_addr = "localhost"


class MultiNodeResourceConfig(ResourceConfig):
    """Convenience class for multi-node config."""
    
    def __init__(self, nodes: List[str], gpu_per_node=8, master_port=29500):
        super().__init__()
        self.replica = len(nodes)
        self.gpu = gpu_per_node
        self.nodes = nodes
        self.master_addr = nodes[0]
        self.master_port = master_port
        self.node_rank = 0

