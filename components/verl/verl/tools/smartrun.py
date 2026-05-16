#!/usr/bin/env python3
"""
Smart torchrun wrapper for distributed training

Fully mirrors steptron/tools/smartrun logic:：
- - Read environment variables for node info
- - Coordinate multi-node (using file-shared master IP) master IP）
- - Build and execute torchrun command

Correspondence：
- steptron: rlaunch Correspondence: torchrun
- verl:     - steptron: rlaunch sets env vars → smartrun reads and launches torchrun torchrun

Usage：
  # Usage:
  python verl/tools/smartrun.py examples/sft/gsm8k/oprover_sft_config.py
  
  # multi-node (requires env vars)）
  # node 0:
  EXP_ID=test_123 RLAUNCH_REPLICA=0 RLAUNCH_REPLICA_TOTAL=2 python verl/tools/smartrun.py config.py
  # node 1:
  EXP_ID=test_123 RLAUNCH_REPLICA=1 RLAUNCH_REPLICA_TOTAL=2 python verl/tools/smartrun.py config.py
"""

import atexit
import os
import socket
import sys
import time
import uuid
from pathlib import Path

import torch

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))


class DistributeManager:
    """
    Distributed training manager
    
    Fully mirrors steptron RlaunchDistributeManager RlaunchDistibuteManager
    """
    
    # Sync file base dir (shared for multi-node; readable+writable by all nodes)）
    SYNC_BASE_DIR = os.environ.get("OPROVER_SYNC_DIR", os.path.expanduser("~/.oprover/sync"))
    
    def __init__(self):
        # Get GPU count
        self.nr_gpus = torch.cuda.device_count()
        self.proc_per_node = max(self.nr_gpus, 1)
        self.num_nodes = None
        self.offset = 0
        
        # Read env vars (mirrors steptron EXP_ID / RLAUNCH_ID logic)）
        if "EXP_ID" in os.environ:
            # Use EXP_ID first (mirrors steptron logic)）
            self.exp_id = str(os.environ["EXP_ID"])
            offset = os.getenv("OFFSET", "0/0").split("/")
            self.offset = int(offset[0])
            self.num_nodes = int(offset[1])
        elif "RLAUNCH_ID" not in os.environ:
            # No RLAUNCH_ID, check if single node
            if int(os.environ.get("RLAUNCH_REPLICA_TOTAL", 1)) == 1:
                self.exp_id = str(uuid.uuid4())
            else:
                # Multi-node but no RLAUNCH_ID, prompt user to set
                msg = """
                Multi-node training requires env vars!
                
                Set the following:：
                  EXP_ID=<unique id>  or  RLAUNCH_ID=<unique id>>
                  RLAUNCH_REPLICA=<current node rank, 0-based, 0-based>
                  RLAUNCH_REPLICA_TOTAL=<total number of nodes>
                
                Example：
                  # node 0:
                  EXP_ID=test_123 RLAUNCH_REPLICA=0 RLAUNCH_REPLICA_TOTAL=2 python verl/tools/smartrun.py config.py
                  # node 1:
                  EXP_ID=test_123 RLAUNCH_REPLICA=1 RLAUNCH_REPLICA_TOTAL=2 python verl/tools/smartrun.py config.py
                """
                print(msg)
                raise RuntimeError("Missing environment variables for multi-node training")
        else:
            #  Have RLAUNCH_ID (mirrors steptron rlaunch env)）
            self.exp_id = str(os.environ["RLAUNCH_ID"])
        
        self.exp_id = self.exp_id.replace("/", "_")
        
        # Get node count (mirrors steptron logic)）
        if not self.num_nodes:
            self.num_nodes = int(os.environ.get("RLAUNCH_REPLICA_TOTAL", 1))
        
        if self.num_nodes > 32:
            print("\033[31;5mWARN: node count > 32, watch stability for large-scale training!\033[0m")
            time.sleep(5)
        
        # Compute world size and ranks
        self.world_size = self.num_nodes * self.proc_per_node
        self.node_rank = int(os.environ.get("RLAUNCH_REPLICA", 0)) + self.offset
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.global_rank = self.proc_per_node * self.node_rank + self.local_rank
        self.is_master = self.global_rank == 0
        
        # Master IP filepath (for multi-node sync, stored in SYNC_BASE_DIR)）
        os.makedirs(self.SYNC_BASE_DIR, exist_ok=True)
        self.filepath = os.path.join(self.SYNC_BASE_DIR, f"master_ip_{self.exp_id}.txt")
        
        # Coordinate master node (mirrors steptron logic)）
        if self.is_master:
            # Master node: get and write IP
            self.master_addr = socket.gethostbyname(
                socket.getfqdn(socket.gethostname())
            )
            self.set_master(self.filepath, self.master_addr)
            print(f"\033[32m[Master] node info:\033[0m")
            print(f"  Master IP: {self.master_addr}")
            print(f"  num nodes: {self.num_nodes}")
            print(f"  per node GPU: {self.proc_per_node}")
            print(f"  Will make call in the master section now GPU: {self.world_size}")
        else:
            # Worker node: wait and read master IP
            print(f"\033[33m[Worker {self.node_rank}] waiting for Master node...\033[0m")
            self.master_addr = self.get_master()
            print(f"\033[32m[Worker {self.node_rank}] connected to Master: {self.master_addr}\033[0m")
        
        # Master port（Mirrors steptron logic）
        self.master_port = os.environ.get("MASTER_PORT", "29500")
        self.master_uri = f"tcp://{self.master_addr}:{self.master_port}"
        
        # Simple sync mechanism (wait for all nodes ready)
        # Note: steptron uses Redis, simplified to file sync here
        if self.num_nodes > 1:
            self.synchronize_nodes()
    
    def set_master(self, filepath, hostname):
        """Master Master IP file already exists"""
        assert not os.path.exists(filepath), f"Master IP Master IP file already exists: {filepath}"
        with open(filepath, "w") as f:
            f.write(hostname)
        print(f"  Master IP written: {filepath}")
    
    def get_master(self):
        """Worker node reads Master IP"""
        while True:
            if os.path.exists(self.filepath):
                with open(self.filepath, "r") as f:
                    return f.read().strip()
            else:
                time.sleep(2)
    
    def synchronize_nodes(self):
        """Node sync (enhanced, explicitly check files to refresh cache）"""
        # Sync dir stored in SYNC_BASE_DIR, shared by all nodes, avoids workdir dependency
        os.makedirs(self.SYNC_BASE_DIR, exist_ok=True)
        ready_dir = os.path.join(self.SYNC_BASE_DIR, f".sync_{self.exp_id}")
        os.makedirs(ready_dir, exist_ok=True)
        
        # Each node creates a file to signal readiness
        ready_file = os.path.join(ready_dir, f"node_{self.node_rank}.ready")
        with open(ready_file, "w") as f:
            f.write(str(self.node_rank))
        
        # Force fsync caches if possible）
        try:
            os.sync()
        except:
            pass
        
        # Wait for all nodes to be ready
        print(f"\n[Node {self.node_rank}] waiting for nodes to be ready......")
        
        start_time = time.time()
        while True:
            # Explicitly check for all expected ready files
            # More reliable than listdir since it forces fs to check specific paths
            ready_count = 0
            missing_nodes = []
            
            for i in range(self.num_nodes):
                expected_file = os.path.join(ready_dir, f"node_{i}.ready")
                if os.path.exists(expected_file):
                    ready_count += 1
                else:
                    missing_nodes.append(i)
            
            if ready_count >= self.num_nodes:
                if self.is_master:
                    print(f"\033[32mAll {self.num_nodes} nodes are ready!\033[0m")
                    # Clean up master IP file
                    if os.path.exists(self.filepath):
                        os.remove(self.filepath)
                break
                
            # Master Node prints detailed status
            if self.is_master:
                elapsed = int(time.time() - start_time)
                if elapsed % 5 == 0:  # Print every 5 seconds
                    missing_str = ",".join(map(str, missing_nodes))
                    print(f"\033[33m[{elapsed}s] {ready_count}/{self.num_nodes} ready. Waiting: [{missing_str}]...\033[0m", flush=True)
            
            time.sleep(2)


def dispatch_torchrun():
    """
    Build and execute torchrun command
    
    Fully mirrors steptron DISPATCH_TORCHRUN() DISPATCH_TORCHRUN()
    """
    # Get CLI args (excluding smartrun.py itself)）
    self_filename = os.path.basename(__file__)
    args = sys.argv[1:]  # Strip script name
    
    # Create distribution manager
    m = DistributeManager()
    
    # Build torchrun command (mirrors steptron logic)）
    cmd = ["torchrun"]
    
    # Add distributed params
    dist_args = [
        f"--nnodes={m.num_nodes}",
        f"--nproc_per_node={m.proc_per_node}",
        f"--node_rank={m.node_rank}",
        f"--master_addr={m.master_addr}",
        f"--master_port={m.master_port}",
    ]
    cmd.extend(dist_args)
    
    # Add training script (using verl.trainer.fsdp_sft_trainer）
    if args and not args[0].startswith("-"):
        # First arg is config file, convert to trainer call
        # Mirror steptron: tools/smartrun exp.py → torchrun exp.py
        # verl: tools/smartrun config.py → torchrun -m verl.trainer.fsdp_sft_trainer config_args
        
        # Load config and convert to Hydra overrides
        # Use dynamic import to avoid importing full verl package
        import importlib.util
        
        spec = importlib.util.spec_from_file_location(
            "general", project_root / "verl" / "utils" / "general.py"
        )
        general_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(general_module)
        get_object_from_file = general_module.get_object_from_file
        
        spec2 = importlib.util.spec_from_file_location(
            "base_exp", project_root / "verl" / "exp" / "base_exp.py"
        )
        base_exp_module = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(base_exp_module)
        BaseExp = base_exp_module.BaseExp
        
        config_file = args[0]
        extra_args = args[1:]
        
        exp: BaseExp = get_object_from_file(config_file, "Exp")()
        exp.update_from_args(extra_args)
        
        # Add trainer module (override in config file)）
        # Default: fsdp_sft_trainer, override via trainer_module in config
        trainer_module = getattr(exp, 'trainer_module', 'verl.trainer.fsdp_sft_trainer')
        cmd.extend(["-m", trainer_module])
        
        # If using engine-based trainer (sft_trainer), add Hydra config params
        if 'sft_trainer' in trainer_module and 'fsdp' not in trainer_module:
            # This is engine-based trainer (verl.trainer.sft_trainer)
            config_name = getattr(exp, 'config_name', 'sft_trainer_engine')
            config_path = f"{project_root}/verl/trainer/config"
            cmd.extend([
                f"--config-path={config_path}",
                f"--config-name={config_name}"
            ])
        
        # Add config params
        config_dict = exp.to_hydra_overrides()
        for key, value in config_dict.items():
            cmd.append(f"{key}={value}")
    else:
        # Pass all args directly
        cmd.extend(args)
    
    # Print and execute command (mirrors steptron logic)）
    cmd_str = " \\\n  ".join(cmd)
    print(f"\n{'='*80}")
    print(f"Executing Torchrun command::")
    print(f"\033[32m{cmd_str}\033[0m")
    print(f"{'='*80}\n", flush=True)
    
    # Execute command
    import subprocess
    result = subprocess.run(cmd, cwd=project_root)
    
    sys.exit(result.returncode)


if __name__ == "__main__":
    dispatch_torchrun()
