#!/usr/bin/env python3
"""
OProver Qwen3-8B SFT Training Configuration

Corresponds to steptron/playground/pretrain/qwen3_base_1127_32k.py.

Mapping:
- steptron: qwen3_base_1127_32k.py → rlaunch_run.py → spawn_tasks() → rlaunch → smartrun
- verl:     oprover_sft_config.py → torchrun_launcher.py → prints launch command → smartrun.py

Usage (mirrors steptron):
    bash examples/sft/oprover/run_sft.sh
    # or directly:
    python verl/tools/torchrun_launcher.py examples/sft/oprover/qwen3_chat_1205.py
"""

import sys
import os
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))

# Import BaseExp and ResourceConfig
import importlib.util

spec = importlib.util.spec_from_file_location(
    "base_exp",
    project_root / "verl" / "exp" / "base_exp.py"
)
base_exp_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base_exp_module)
BaseExp = base_exp_module.BaseExp

spec_resource = importlib.util.spec_from_file_location(
    "resource_config",
    project_root / "verl" / "exp" / "resource_config.py"
)
resource_module = importlib.util.module_from_spec(spec_resource)
spec_resource.loader.exec_module(resource_module)
ResourceConfig = resource_module.ResourceConfig


oprover_root = Path(os.environ.get("OPROVER_ROOT", project_root.parent.parent)).resolve()
oprover_data_root = Path(os.environ.get("OPROVER_DATA_ROOT", oprover_root / "data")).resolve()
oprover_model_root = Path(os.environ.get("OPROVER_MODEL_ROOT", oprover_root / "models")).resolve()
oprover_output_root = Path(os.environ.get("OPROVER_OUTPUT_ROOT", oprover_root / "outputs")).resolve()


def _env_path(env_name: str, default: Path) -> str:
    return os.path.expanduser(os.path.expandvars(os.environ.get(env_name, str(default))))


def _default_sft_data() -> Path:
    return oprover_data_root / "oprover" / "verl_sft_data_1209_raw" / "train.parquet"


def _default_base_model() -> Path:
    return oprover_model_root / "oprover-cpt" / "qwen3-base-cpt" / "checkpoint"


def _default_tokenizer() -> Path:
    return oprover_model_root / "Qwen3-8B-Base"


# ============================================================================
# Data Config
# ============================================================================

class DataConfig:
    """Data configuration."""
    def __init__(self):
        self.train_files = _env_path("OPROVER_SFT_TRAIN_DATA", _default_sft_data())
        self.val_files = _env_path("OPROVER_SFT_VAL_DATA", Path(self.train_files))
        self.prompt_key = 'extra_info'
        self.response_key = 'extra_info'
        self.prompt_dict_keys = "['question']"
        self.micro_batch_size_per_gpu = 1
        self.train_batch_size = None  # auto-set from replica in Exp.__init__
        self.max_length = 32768
        self.truncation = 'right'  # 'error' / 'left' / 'right'


class ModelConfig:
    """Model configuration."""
    def __init__(self):
        self.partial_pretrain = _env_path("OPROVER_SFT_BASE_MODEL", _default_base_model())
        setattr(self, '+tokenizer_path', _env_path("OPROVER_TOKENIZER_PATH", _default_tokenizer()))

        self.fsdp_config = {
            'model_dtype': 'bf16',  # bfloat16 (supports Flash Attention)
            'wrap_policy': {
                'min_num_params': 0
            },
            'cpu_offload': False,
            'offload_params': False
        }


class OptimConfig:
    """Optimizer configuration."""
    def __init__(self):
        self.lr = '5e-5'
        self.weight_decay = '1e-2'
        self.betas = '[0.9,0.95]'
        self.clip_grad = '1.0'


class TrainerConfig:
    """Trainer configuration.

    total_epochs and total_training_steps are mutually exclusive controls:
      - Set total_epochs only: training runs that many full epochs.
      - Set total_training_steps only: training stops early at that step count (uses default total_epochs=4).
      - Set both: total_training_steps takes precedence; ensure it is >= total_epochs * steps_per_epoch.
    """
    def __init__(self):
        self.default_local_dir = _env_path(
            "OPROVER_SFT_OUTPUT_DIR",
            oprover_output_root / "sft" / "checkpoints" / "oprover-sft",
        )
        self.project_name = 'oprover-sft'
        self.experiment_name = 'oprover-qwen3-8b-sft-1209-raw'
        self.logger = ['console', 'wandb']
        self.total_epochs = 3
        self.total_training_steps = None  # auto-computed from total_epochs
        self.save_freq = 200
        self.test_freq = 1000000
        self.log_freq = 10  # log every 10 steps


# ============================================================================
# ResourceConfig (mirrors steptron's ResourceConfig)
# ============================================================================

class OProverResourceConfig(ResourceConfig):
    """OProver resource configuration.

    Mirrors steptron's Qwen3_8BExampleResourceConfig.
    Only replica (machine count) is configured here -- IPs are allocated
    automatically by the cluster scheduler (rlaunch or equivalent).
    """

    def __init__(self):
        super().__init__()

        self.replica = 8  # 1=single node, 2+=multi-node
        self.gpu = 8       # GPUs per node
        self.cpu = 64
        self.mem_gb = 500
        self.master_port = 29500
        self.private_machine = "project"
        self.preemptible = True
        self.charged_group = "buffer"  # "buffer" (testing) or "project" (production)
        self.positive_tags = ["H800", "H100"]
        self.negative_tags = []
        self.host_network = True
        self.custom_resources = ["mellanox.com/mlnx_rdma:1", "rdma/mlnx_shared:8"]

        self.mounts = [
            os.environ.get("OPROVER_REMOTE_MOUNT", ""),
        ]

        self.envs = {
            "WANDB_MODE": "offline",
            "WANDB_BASE_URL": os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai"),
            "WANDB_ENTITY": os.environ.get("WANDB_ENTITY", ""),
            "WANDB_API_KEY": os.environ.get("WANDB_API_KEY", ""),
            "WANDB_DISABLE_CODE": "true",
            "WANDB_DISABLE_GIT": "true",
            "WANDB_SILENT": "true",
            "WANDB__DISABLE_STATS": "true",
            "WANDB__DISABLE_META": "true",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "DISTRIBUTED_JOB": "true",
            "TOKENIZERS_PARALLELISM": "true",
            "MEGATRON_STEPCCL_BUFSIZE_MB": "2048",
        }

        if self.replica > 1:
            self.envs.update({
                "NCCL_DEBUG": "WARN",
                "NCCL_DEBUG_SUBSYS": "INIT,NET",
            })

        self.command = f"/bin/bash {project_root}/verl/tools/run_wrapper.sh {{COMMAND}}"


# ============================================================================
# Exp class
# ============================================================================

class Exp(BaseExp):
    """
    OProver SFT training configuration, mirroring steptron's Exp structure.
    
    steptron/playground/pretrain/qwen3_base_1127_32k.py:
        class Exp(PretrainExp):
            resource_cfg = Qwen3_8BExampleResourceConfig
            model_cfg = Qwen3ModelConfig_8B_CP1
            data_cfg = ExampleDataConfig
            ...
            
            def __init__(self):
                super().__init__()
                self.trainer_cfg.train_iters = 20000
                self.trainer_cfg.global_batch_size = 8 * self.resource_cfg.replica  # key!
                ...
    """
    
    # Config name/description
    name = "OProver Qwen3-8B SFT"
    version = "1.0"
    description = "OProver SFT training on Qwen3-8B"
    
    def __init__(self, **kwargs):
        """Initialize configuration."""
        super().__init__(**kwargs)
        
        # ========================================================
        # Config objects (mirrors steptron's model_cfg, data_cfg, etc.)
        # ========================================================
        self.data = DataConfig()
        self.model = ModelConfig()
        self.optim = OptimConfig()
        self.trainer = TrainerConfig()
        
        # ========================================================
        # Resource config (mirrors steptron's resource_cfg = Qwen3_8BExampleResourceConfig)
        # ========================================================
        self.resource_cfg = OProverResourceConfig()
        
        # Other config
        # Ulysses sequence parallel requires remove_padding=True, but it causes segfault on long sequences (32768).
        # Disable Ulysses sequence parallel.
        self.ulysses_sequence_parallel_size = 2  # disabled
        self.use_remove_padding = True  # disabled (avoids segfault)
        
        # Backward-compatible alias
        self.nproc_per_node = self.resource_cfg.gpu
        
        # ========================================================
        # Auto-adjust batch size from replica
        # Corresponding steptron logic:
        #   self.trainer_cfg.global_batch_size = 8 * self.resource_cfg.replica
        #
        # Formula:
        #   train_batch_size = micro_batch_size_per_gpu * gradient_accumulation * total_gpus
        #   gradient_accumulation set here (not accumulated)
        # 
        # Must be last: update_from_args may change replica
        # ========================================================
        self._update_batch_size()
    
    def _update_batch_size(self):
        """Update batch size based on replica."""
        if self.data.train_batch_size is None or True:  # always recompute
            total_gpus = self.resource_cfg.replica * self.resource_cfg.gpu
            gradient_accumulation = 4  # adjust as needed
            self.data.train_batch_size = self.data.micro_batch_size_per_gpu * gradient_accumulation * total_gpus
    
    def _post_update(self):
        """Callback after update_from_args."""
        # Recompute batch size (replica may have been changed)
        self._update_batch_size()
    
    def _check_config(self):
        """Validate configuration."""
        # Check batch size config
        total_gpus = self.resource_cfg.get_world_size()
        batch_per_gpu = self.data.train_batch_size // total_gpus
        
        if self.data.train_batch_size % total_gpus != 0:
            raise ValueError(
                f"train_batch_size ({self.data.train_batch_size}) must be divisible by total GPU count ({total_gpus})"
            )
        
        if batch_per_gpu % self.data.micro_batch_size_per_gpu != 0:
            raise ValueError(
                f"Per-GPU batch size ({batch_per_gpu}) must be divisible by micro_batch_size ({self.data.micro_batch_size_per_gpu})\n"
                f"Suggestion: train_batch_size = {self.data.micro_batch_size_per_gpu * total_gpus}"
            )
        
        # Check paths
        for attr_name in ['train_files', 'val_files']:
            path = getattr(self.data, attr_name)
            if not os.path.exists(path):
                print(f"Warning: {attr_name} path does not exist: {path}")
    
    def to_hydra_overrides(self):
        """Convert config to Hydra overrides."""
        overrides = {}
        
        # Data
        overrides['data.train_files'] = self.data.train_files
        overrides['data.val_files'] = self.data.val_files
        overrides['data.prompt_key'] = self.data.prompt_key
        overrides['data.response_key'] = self.data.response_key
        overrides['data.prompt_dict_keys'] = self.data.prompt_dict_keys
        overrides['+data.response_dict_keys'] = "['answer']"
        overrides['data.micro_batch_size_per_gpu'] = str(self.data.micro_batch_size_per_gpu)
        overrides['data.train_batch_size'] = str(self.data.train_batch_size)
        overrides['data.max_length'] = str(self.data.max_length)
        overrides['data.truncation'] = self.data.truncation
        
        # Model
        overrides['model.partial_pretrain'] = self.model.partial_pretrain
        overrides['+model.tokenizer_path'] = getattr(self.model, '+tokenizer_path')
        overrides['model.fsdp_config.model_dtype'] = self.model.fsdp_config['model_dtype']
        
        # Optimizer
        overrides['optim.lr'] = self.optim.lr
        overrides['optim.weight_decay'] = self.optim.weight_decay
        overrides['optim.betas'] = self.optim.betas
        overrides['optim.clip_grad'] = self.optim.clip_grad
        
        # Trainer
        overrides['trainer.default_local_dir'] = self.trainer.default_local_dir
        overrides['trainer.project_name'] = self.trainer.project_name
        overrides['trainer.experiment_name'] = self.trainer.experiment_name
        # Logger config - supports list format
        if isinstance(self.trainer.logger, list):
            overrides['trainer.logger'] = str(self.trainer.logger)
        else:
            overrides['trainer.logger'] = self.trainer.logger
        # total_training_steps: if None, use default (auto-compute from total_epochs)
        if self.trainer.total_training_steps is not None:
            overrides['trainer.total_training_steps'] = str(self.trainer.total_training_steps)
        # total_epochs: if set, overrides default
        if self.trainer.total_epochs is not None:
            overrides['trainer.total_epochs'] = str(self.trainer.total_epochs)
        overrides['trainer.save_freq'] = str(self.trainer.save_freq)
        overrides['trainer.test_freq'] = str(self.trainer.test_freq)
        overrides['+trainer.log_freq'] = str(self.trainer.log_freq)  # '+' adds a new field
        
        # Other config
        overrides['ulysses_sequence_parallel_size'] = str(self.ulysses_sequence_parallel_size)
        overrides['use_remove_padding'] = str(self.use_remove_padding).lower()
        
        return overrides
    
    def print_summary(self):
        """Print configuration summary."""
        print("\n" + "=" * 80)
        print(f"{self.name} - Configuration Summary")
        print("=" * 80)

        print(f"\nBasic Info:")
        print(f"  Name: {self.name}")
        print(f"  Version: {self.version}")

        if hasattr(self, 'resource_cfg'):
            print(f"\nResource Config:")
            print(f"  Replica: {self.resource_cfg.replica}")
            print(f"  GPU/node: {self.resource_cfg.gpu}")
            print(f"  CPU/node: {self.resource_cfg.cpu}")
            print(f"  Memory/node: {self.resource_cfg.mem_gb} GB")
            print(f"  Total GPUs: {self.resource_cfg.get_world_size()}")

            if self.resource_cfg.is_multi_node():
                print(f"\nMulti-Node Mode:")
                print(f"  Master Port: {self.resource_cfg.master_port}")
                print(f"  Note: Master IP assigned by cluster scheduler")
            else:
                print(f"\nSingle-Node Mode")

        print(f"\nData Config:")
        print(f"  Train: {self.data.train_files}")
        print(f"  Val: {self.data.val_files}")
        print(f"  Micro batch/GPU: {self.data.micro_batch_size_per_gpu}")
        print(f"  Train batch size: {self.data.train_batch_size}")
        print(f"  Max length: {self.data.max_length}")
        print(f"  Truncation: {self.data.truncation}")

        # Compute per-GPU batch allocation
        total_gpus = self.resource_cfg.get_world_size() if hasattr(self, 'resource_cfg') else self.nproc_per_node
        batch_per_gpu = self.data.train_batch_size // total_gpus
        grad_accum = batch_per_gpu // self.data.micro_batch_size_per_gpu

        print(f"  Per-GPU batch: {batch_per_gpu}")
        if grad_accum > 1:
            print(f"  Gradient accumulation: {grad_accum} steps")
        else:
            print(f"  Gradient accumulation: off")

        print(f"\nModel Config:")
        print(f"  Model: {self.model.partial_pretrain}")
        print(f"  Tokenizer: {getattr(self.model, '+tokenizer_path')}")
        print(f"  Dtype: {self.model.fsdp_config['model_dtype']} (Flash Attention)")

        print(f"\nTraining Config:")
        print(f"  LR: {self.optim.lr}")
        print(f"  Training steps: {self.trainer.total_training_steps}")
        print(f"  Save freq: {self.trainer.save_freq}")
        print(f"  Test freq: {self.trainer.test_freq}")
        print(f"  Log freq: {self.trainer.log_freq}")
        print(f"  Output: {self.trainer.default_local_dir}")

        print(f"\nEnvironment:")
        print(f"  Logger: {', '.join(self.trainer.logger) if isinstance(self.trainer.logger, list) else self.trainer.logger}")
        print(f"  WandB mode: {self.resource_cfg.envs.get('WANDB_MODE', 'online')}")

        print(f"\nLaunch Mapping (steptron):")
        print(f"  steptron: bash run_qwen3_1127_32k.sh")
        print(f"            python tools/rlaunch_run.py qwen3_base_1127_32k.py buffer")
        print(f"            rlaunch -P {self.resource_cfg.replica} --gpu {self.resource_cfg.gpu} -- tools/smartrun ...")
        print(f"  verl:     bash run_sft.sh")
        print(f"            python verl/tools/torchrun_launcher.py oprover_sft_config.py")
        print(f"            prints multi-node launch command (requires cluster scheduler)")

        print("=" * 80)


if __name__ == "__main__":
    exp = Exp()
    exp.update_from_args()

    if hasattr(exp, 'resource_cfg'):
        exp.resource_cfg.print_summary()

    exp.print_summary()

    err = exp.sanity_check()
    if err:
        print(f"\nSanity Check failed:")
        print(err)
    else:
        print(f"\nSanity Check passed")

        if hasattr(exp, 'resource_cfg') and exp.resource_cfg.is_multi_node():
            print(f"\n" + "=" * 80)
            print(f"Multi-Node Training Launch Instructions")
            print(f"=" * 80)
            print(f"\nSteptron uses rlaunch for auto-allocation:")
            print(f"  rlaunch -P {exp.resource_cfg.replica} --gpu {exp.resource_cfg.gpu} \\")
            print(f"    --cpu {exp.resource_cfg.cpu} --memory {exp.resource_cfg.mem_gb * 1000} \\")
            print(f"    --charged-group buffer \\")
            print(f"    -- tools/smartrun qwen3_base_1127_32k.py")
            print(f"\nVerl requires a cluster scheduler (e.g. Slurm):")
            print(f"  sbatch examples/sft/oprover/run_sft_slurm.sh")
            print(f"\nOr manually on each node:")
            print(f"  export EXP_ID=$(uuidgen | cut -c1-8)")
            print(f"  EXP_ID=$EXP_ID RLAUNCH_REPLICA=0 RLAUNCH_REPLICA_TOTAL={exp.resource_cfg.replica} \\")
            print(f"    python verl/tools/smartrun.py examples/sft/oprover/qwen3_chat_1205.py")
            print("=" * 80)
