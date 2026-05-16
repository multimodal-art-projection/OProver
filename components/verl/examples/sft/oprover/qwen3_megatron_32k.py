#!/usr/bin/env python3
"""
OProver Qwen3-8B SFT Training - Megatron Backend (backing 32K sequences)

Uses Context Parallel (similar to Ulysses), more optimized communication
"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))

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


class DataConfig:
    """Data configuration"""
    def __init__(self):
        self.train_files = _env_path("OPROVER_SFT_TRAIN_DATA", _default_sft_data())
        self.val_files = _env_path("OPROVER_SFT_VAL_DATA", Path(self.train_files))
        self.prompt_key = 'extra_info'
        self.response_key = 'extra_info'
        self.prompt_dict_keys = "['question']"
        self.response_dict_keys = "['answer']"
        self.micro_batch_size_per_gpu = 2  # Megatron under Megatron (lowered)
        self.train_batch_size = None
        self.max_length = 32768  # full 32K！
        self.truncation = 'right'
        self.max_token_len_per_gpu = 40000  # Megatron dynamic batching
        self.use_dynamic_bsz = False  # for stability


class EngineConfig:
    """Megatron Engine configuration"""
    def __init__(self):
        # Context Parallel（similar to Ulysses, but more optimized communication）
        self.context_parallel_size = 4  # 4-way CP
        
        # Tensor Parallel（optional, to reduce model memory）
        self.tensor_model_parallel_size = 1  # 8B model does not need TP
        
        # sequence parallel (used with CP)）
        self.sequence_parallel = True
        
        # Other Megatron configs
        self.use_fp16 = False  # using BF16
        self.param_offload = False
        self.grad_offload = False
        self.optimizer_offload = True  # optional, saves memory
        
        # Pipeline parallel (not needed for 8B model)）
        self.pipeline_model_parallel_size = 1
        
        # Transformer optimization
        self.override_transformer_config = {
            'recompute_granularity': 'full',
            'recompute_method': 'uniform',
            'recompute_num_layers': 36,  # Qwen3-8B has 36 layers
            'attention_backend': 'flash',
        }


class OptimConfig:
    """Optimizer configuration"""
    def __init__(self):
        self.lr = '5e-5'
        self.weight_decay = '1e-2'
        self.betas = '[0.9,0.95]'
        self.clip_grad = '1.0'


class TrainerConfig:
    """Trainer configuration"""
    def __init__(self):
        self.default_local_dir = _env_path(
            "OPROVER_SFT_OUTPUT_DIR",
            oprover_output_root / "sft" / "checkpoints" / "oprover-sft-megatron",
        )
        self.project_name = 'oprover-sft'
        self.experiment_name = 'oprover-qwen3-8b-sft-1209-raw-megatron-32k'
        self.logger = ['console', 'wandb']
        self.total_epochs = 3
        self.save_freq = 200
        self.test_freq = 1000000
        self.log_freq = 10


class OProverResourceConfig(ResourceConfig):
    """Resource configuration"""
    def __init__(self):
        super().__init__()
        self.replica = 8
        self.gpu = 8
        self.cpu = 64
        self.mem_gb = 500
        self.master_port = 29500
        self.private_machine = "project"
        self.preemptible = True
        self.charged_group = "buffer"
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
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "TOKENIZERS_PARALLELISM": "true",
            "MEGATRON_STEPCCL_BUFSIZE_MB": "2048",
        }
        if self.replica > 1:
            self.envs.update({
                "NCCL_DEBUG": "WARN",
                "NCCL_DEBUG_SUBSYS": "INIT,NET",
            })
        self.command = f"/bin/bash {project_root}/verl/tools/run_wrapper.sh {{COMMAND}}"


class Exp(BaseExp):
    """Megatron-based SFT config"""
    
    name = "OProver Qwen3-8B SFT (Megatron 32K)"
    version = "1.0-megatron"
    description = "Megatron backend with Context Parallel for 32K sequences"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        self.data = DataConfig()
        self.engine = EngineConfig()
        self.optim = OptimConfig()
        self.trainer = TrainerConfig()
        self.resource_cfg = OProverResourceConfig()
        
        # model configuration
        self.model_path = _env_path("OPROVER_SFT_BASE_MODEL", _default_base_model())
        self.tokenizer_path = _env_path("OPROVER_TOKENIZER_PATH", _default_tokenizer())
        
        # Compute batch size
        self._update_batch_size()
    
    def _update_batch_size(self):
        if self.data.train_batch_size is None or True:
            # Megatron calculation under Megatron
            # DP size = world_size / (TP × CP × PP)
            total_gpus = self.resource_cfg.replica * self.resource_cfg.gpu
            tp_size = getattr(self.engine, 'tensor_model_parallel_size', 1)
            cp_size = getattr(self.engine, 'context_parallel_size', 1)
            pp_size = getattr(self.engine, 'pipeline_model_parallel_size', 1)
            
            dp_size = total_gpus // (tp_size * cp_size * pp_size)
            gradient_accumulation = 2
            
            self.data.train_batch_size = self.data.micro_batch_size_per_gpu * gradient_accumulation * dp_size
    
    def to_hydra_overrides(self):
        """Convert to Hydra overrides (for  engine-based SFT trainer）"""
        overrides = {}
        
        # Engine: Use Megatron
        overrides['engine'] = 'megatron'
        
        # Data
        overrides['data.train_files'] = self.data.train_files
        overrides['data.val_files'] = self.data.val_files
        overrides['data.prompt_key'] = self.data.prompt_key
        overrides['data.response_key'] = self.data.response_key
        overrides['data.prompt_dict_keys'] = self.data.prompt_dict_keys
        overrides['+data.response_dict_keys'] = self.data.response_dict_keys
        overrides['data.micro_batch_size_per_gpu'] = str(self.data.micro_batch_size_per_gpu)
        overrides['data.train_batch_size'] = str(self.data.train_batch_size)
        overrides['data.max_length'] = str(self.data.max_length)
        overrides['data.truncation'] = self.data.truncation
        overrides['data.max_token_len_per_gpu'] = str(self.data.max_token_len_per_gpu)
        overrides['data.use_dynamic_bsz'] = str(self.data.use_dynamic_bsz).lower()
        
        # Engine (Megatron)
        overrides['engine.context_parallel_size'] = str(self.engine.context_parallel_size)
        overrides['engine.tensor_model_parallel_size'] = str(self.engine.tensor_model_parallel_size)
        overrides['engine.sequence_parallel'] = str(self.engine.sequence_parallel).lower()
        overrides['engine.use_fp16'] = str(self.engine.use_fp16).lower()
        overrides['engine.optimizer_offload'] = str(self.engine.optimizer_offload).lower()
        overrides['++engine.override_transformer_config.recompute_granularity'] = self.engine.override_transformer_config['recompute_granularity']
        overrides['++engine.override_transformer_config.recompute_method'] = self.engine.override_transformer_config['recompute_method']
        overrides['++engine.override_transformer_config.recompute_num_layers'] = str(self.engine.override_transformer_config['recompute_num_layers'])
        overrides['++engine.override_transformer_config.attention_backend'] = self.engine.override_transformer_config['attention_backend']
        
        # Model
        overrides['model.path'] = self.model_path
        overrides['+model.tokenizer_path'] = self.tokenizer_path
        
        # Optim
        overrides['optim.lr'] = self.optim.lr
        overrides['optim.weight_decay'] = self.optim.weight_decay
        overrides['optim.betas'] = self.optim.betas
        overrides['optim.clip_grad'] = self.optim.clip_grad
        
        # Trainer
        overrides['trainer.default_local_dir'] = self.trainer.default_local_dir
        overrides['trainer.project_name'] = self.trainer.project_name
        overrides['trainer.experiment_name'] = self.trainer.experiment_name
        overrides['trainer.logger'] = str(self.trainer.logger)
        overrides['trainer.total_epochs'] = str(self.trainer.total_epochs)
        overrides['trainer.save_freq'] = str(self.trainer.save_freq)
        overrides['trainer.test_freq'] = str(self.trainer.test_freq)
        overrides['+trainer.log_freq'] = str(self.trainer.log_freq)
        
        return overrides


if __name__ == "__main__":
    exp = Exp()
    exp.update_from_args()
    
    if hasattr(exp, 'resource_cfg'):
        exp.resource_cfg.print_summary()
    
    print(f"\n✅ Megatron SFT config")
    print(f"  seq length: {exp.data.max_length}")
    print(f"  Context Parallel: {exp.engine.context_parallel_size}")
    print(f"  Tensor Parallel: {exp.engine.tensor_model_parallel_size}")
    print(f"  Batch Size: {exp.data.train_batch_size}")
