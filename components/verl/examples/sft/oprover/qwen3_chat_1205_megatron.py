#!/usr/bin/env python3
"""
OProver Qwen3-8B SFT Training Configuration - Megatron Backend

Same format as qwen3_chat_1205.py, but using the Megatron engine.
Launch is identical: bash run_sft_local.sh (set TRAIN_SCRIPT accordingly).
"""

import sys
import os
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent.parent.absolute()
sys.path.insert(0, str(project_root))

# Import base modules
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
    """Data configuration."""
    def __init__(self):
        self.train_files = _env_path("OPROVER_SFT_TRAIN_DATA", _default_sft_data())
        self.val_files = _env_path("OPROVER_SFT_VAL_DATA", Path(self.train_files))
        self.prompt_key = 'extra_info'
        self.response_key = 'extra_info'
        self.prompt_dict_keys = "['question']"
        self.micro_batch_size_per_gpu = 2
        self.train_batch_size = None  # auto-computed
        self.max_length = 32768  # full 32K sequences
        
        # Truncation: 'right' (keep first max_length tokens)
        # Note: modified verl/utils/dataset/sft_dataset.py to truncate the concatenated sequence
        # instead of prompt/response separately, which matches "Global Truncation" semantics.
        self.truncation = 'right'
        
        self.max_token_len_per_gpu = 40000  # Megatron dynamic batching
        self.use_dynamic_bsz = False


class ModelConfig:
    """Model configuration."""
    def __init__(self):
        self.path = _env_path("OPROVER_SFT_BASE_MODEL", _default_base_model())
        setattr(self, '+tokenizer_path', _env_path("OPROVER_TOKENIZER_PATH", _default_tokenizer()))


class EngineConfig:
    """Megatron Engine configuration (key!)."""
    def __init__(self):
        # Context Parallel (Ring-based, similar to Ulysses SP)
        self.context_parallel_size = 2  # 4-way CP
        
        # Tensor Parallel (not needed for 8B)
        self.tensor_model_parallel_size = 4
        
        # Pipeline Parallel (not needed for 8B)
        self.pipeline_model_parallel_size = 1
        
        # Sequence parallel (used with CP)
        self.sequence_parallel = True
        
        # Precision
        self.use_fp16 = False  # use BF16
        
        # Offload config (not needed for 8B)
        self.param_offload = False
        self.grad_offload = False
        self.optimizer_offload = False
        
        # Transformer optimization config
        self.override_transformer_config = {
            'recompute_granularity': 'full',
            'recompute_method': 'uniform',
            'recompute_num_layers': 36,
            'attention_backend': 'flash',
        }


class OptimConfig:
    """Optimizer configuration (reference: qwen3_base_sft.py)."""
    def __init__(self):
        # LR config
        self.lr = '5e-5'  # restored to 5e-5 to match prior 4.5w-sample experiments
        self.weight_decay = '1e-2'
        self.betas = '[0.9,0.95]'
        self.clip_grad = '1.0'
        
        # Warmup (qwen3_base_sft.py: min(100, 10%) of train_iters)
        self.lr_warmup_steps_ratio = '0.1'  # 10% of total steps as warmup
        self.lr_warmup_init = '0.0'  # warmup initial LR (starts from 0)
        
        # LR decay (linear, matching qwen3_base_sft.py LinearSchedulerConfig)
        self.lr_decay_style = 'linear'  # linear decay (recommended for SFT)
        # options: constant, linear, cosine, inverse_square_root
        self.min_lr = '0'  # min LR = 0 (fully decayed)


class TrainerConfig:
    """Trainer configuration."""
    def __init__(self):
        self.default_local_dir = _env_path(
            "OPROVER_SFT_OUTPUT_DIR",
            oprover_output_root / "sft" / "checkpoints" / "oprover-sft-megatron",
        )
        self.project_name = 'oprover-sft'
        self.experiment_name = 'oprover-qwen3-8b-sft-1209-reduce-length-megatron-32k-lr5e-5'
        self.logger = ['console', 'wandb']
        self.total_epochs = 3
        self.save_freq = 500
        self.test_freq = 1000000
        self.log_freq = 10
        
        # Resume config (LR restores from checkpoint)
        self.resume_mode = 'auto'  # 'auto', 'disable', 'resume_path'
        self.resume_from_path = None  # e.g. '/path/to/checkpoint/global_step_1000'
        
        # Resume:
        # - 'auto': find latest checkpoint from default_local_dir
        # - 'resume_path': resume from the path in resume_from_path
        # - 'disable': do not resume, train from scratch
        # - LR scheduler state restores with optimizer, no extra config needed
        
        # Warmup steps:
        # - using lr_warmup_steps_ratio = 0.1 (10% of total steps)
        # - if total steps < 1000, set lr_warmup_steps = 100 manually
        # - reference qwen3_base_sft.py: warmup = min(100, 0.1 * train_iters)


class OProverResourceConfig(ResourceConfig):
    """Resource configuration."""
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
    """Megatron-based SFT config. Launch format identical to the FSDP version."""
    
    name = "OProver Qwen3-8B SFT (Megatron)"
    version = "1.0-megatron"
    description = "Megatron backend with Context Parallel for 32K sequences"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Use Megatron-based SFT trainer

        self.trainer_module = 'verl.trainer.sft_trainer'  # engine-based trainer
        self.config_name = 'sft_trainer_engine'  # Hydra config name
        
        # Config objects (matching FSDP version)

        self.data = DataConfig()
        self.model = ModelConfig()
        self.engine = EngineConfig()  # new: Engine config
        self.optim = OptimConfig()
        self.trainer = TrainerConfig()
        self.resource_cfg = OProverResourceConfig()
        
        # Backward-compatible alias
        self.nproc_per_node = self.resource_cfg.gpu
        
        # Compute batch size
        self._update_batch_size()
    
    def _update_batch_size(self):
        """Compute batch size from Megatron parallel config"""
        if self.data.train_batch_size is None or True:
            total_gpus = self.resource_cfg.replica * self.resource_cfg.gpu
            
            # Megatron parallel config
            tp_size = self.engine.tensor_model_parallel_size
            cp_size = self.engine.context_parallel_size
            pp_size = self.engine.pipeline_model_parallel_size
            
            # DP size = total_gpus / (TP × CP × PP)
            dp_size = total_gpus // (tp_size * cp_size * pp_size)
            
            # Batch size calculation
            gradient_accumulation = 4
            self.data.train_batch_size = self.data.micro_batch_size_per_gpu * gradient_accumulation * dp_size
    
    def calculate_training_steps(self, num_samples=None):
        """
        Compute training steps from the current Megatron config.
        
        Args:
            num_samples: total training samples (returns None if not provided)
        
        Returns:
            dict: contains various training parameters
        """
        total_gpus = self.resource_cfg.replica * self.resource_cfg.gpu
        tp_size = self.engine.tensor_model_parallel_size
        cp_size = self.engine.context_parallel_size
        pp_size = self.engine.pipeline_model_parallel_size
        dp_size = total_gpus // (tp_size * cp_size * pp_size)
        
        gradient_accumulation = 4
        train_batch_size = self.data.micro_batch_size_per_gpu * gradient_accumulation * dp_size
        
        result = {
            'total_gpus': total_gpus,
            'dp_size': dp_size,
            'tp_size': tp_size,
            'cp_size': cp_size,
            'pp_size': pp_size,
            'micro_batch_size_per_gpu': self.data.micro_batch_size_per_gpu,
            'gradient_accumulation_steps': gradient_accumulation,
            'train_batch_size': train_batch_size,
            'total_epochs': self.trainer.total_epochs,
        }
        
        # If sample count is provided, compute steps
        if num_samples is not None:
            steps_per_epoch = num_samples // train_batch_size
            total_steps = steps_per_epoch * self.trainer.total_epochs
            
            # Compute warmup steps
            warmup_ratio = float(self.optim.lr_warmup_steps_ratio)
            warmup_steps = int(total_steps * warmup_ratio)
            
            result.update({
                'num_samples': num_samples,
                'steps_per_epoch': steps_per_epoch,
                'total_steps': total_steps,
                'warmup_steps': warmup_steps,
                'warmup_ratio': warmup_ratio,
                'lr_peak': float(self.optim.lr),
                'lr_min': float(self.optim.min_lr),
                'lr_decay_style': self.optim.lr_decay_style,
            })
        
        return result
    
    def _post_update(self):
        """Callback after update_from_args."""
        self._update_batch_size()
    
    def to_hydra_overrides(self):
        """Convert to Hydra overrides."""
        overrides = {}
        
        # Use Megatron for engine and optimizer

        overrides['engine'] = 'megatron'
        overrides['optim'] = 'megatron'
        
        # Adjust parallel strategy to avoid OOM (32K sequences)
        # Scheme: TP=4 (enable SP) + CP=2 => total parallelism 8
        overrides['engine.tensor_model_parallel_size'] = str(self.engine.tensor_model_parallel_size)
        overrides['engine.context_parallel_size'] = str(self.engine.context_parallel_size)
        overrides['engine.pipeline_model_parallel_size'] = str(self.engine.pipeline_model_parallel_size)
        overrides['engine.sequence_parallel'] = 'true'
        overrides['engine.use_fp16'] = str(self.engine.use_fp16).lower()
        overrides['engine.param_offload'] = str(self.engine.param_offload).lower()
        overrides['engine.grad_offload'] = str(self.engine.grad_offload).lower()
        overrides['engine.optimizer_offload'] = str(self.engine.optimizer_offload).lower()
        
        # Transformer optimization
        for key, value in self.engine.override_transformer_config.items():
            overrides[f'++engine.override_transformer_config.{key}'] = str(value)
        
        # Disable variable_seq_lengths (NestedTensor incompatible with micro-batch splits)
        overrides['++engine.override_transformer_config.variable_seq_lengths'] = 'false'
        
        # Data config (Megatron configs lack prompt_key etc.; use '+' prefix to add)

        overrides['data.train_files'] = self.data.train_files
        overrides['data.val_files'] = self.data.val_files
        overrides['+data.prompt_key'] = self.data.prompt_key
        overrides['+data.response_key'] = self.data.response_key
        overrides['+data.prompt_dict_keys'] = self.data.prompt_dict_keys
        overrides['+data.response_dict_keys'] = "['answer']"
        overrides['data.micro_batch_size_per_gpu'] = str(self.data.micro_batch_size_per_gpu)
        overrides['data.train_batch_size'] = str(self.data.train_batch_size)
        overrides['data.max_length'] = str(self.data.max_length)
        overrides['data.truncation'] = self.data.truncation
        overrides['data.max_token_len_per_gpu'] = str(self.data.max_token_len_per_gpu)
        # Megatron requires dynamic_bsz + no_padding (NestedTensor handled via rearrange_micro_batches)
        overrides['data.use_dynamic_bsz'] = 'true'
        overrides['data.pad_mode'] = 'no_padding'
        
        # ========================================================
        # Model Config
        # ========================================================
        overrides['model.path'] = self.model.path
        overrides['+model.tokenizer_path'] = getattr(self.model, '+tokenizer_path')
        
        # Optimizer config
        overrides['optim.lr'] = self.optim.lr
        overrides['optim.weight_decay'] = self.optim.weight_decay
        overrides['optim.betas'] = self.optim.betas
        overrides['optim.clip_grad'] = self.optim.clip_grad
        
        # LR scheduler config
        overrides['optim.lr_warmup_steps_ratio'] = self.optim.lr_warmup_steps_ratio
        overrides['optim.lr_warmup_init'] = self.optim.lr_warmup_init
        overrides['optim.lr_decay_style'] = self.optim.lr_decay_style
        overrides['optim.min_lr'] = self.optim.min_lr
        
        # Trainer config
        overrides['trainer.default_local_dir'] = self.trainer.default_local_dir
        overrides['trainer.project_name'] = self.trainer.project_name
        overrides['trainer.experiment_name'] = self.trainer.experiment_name
        overrides['trainer.logger'] = str(self.trainer.logger)
        overrides['trainer.total_epochs'] = str(self.trainer.total_epochs)
        overrides['trainer.save_freq'] = str(self.trainer.save_freq)
        overrides['trainer.test_freq'] = str(self.trainer.test_freq)
        overrides['+trainer.log_freq'] = str(self.trainer.log_freq)
        
        # Resume config
        overrides['++trainer.resume_mode'] = self.trainer.resume_mode
        if self.trainer.resume_from_path is not None:
            overrides['++trainer.resume_from_path'] = self.trainer.resume_from_path
        
        return overrides
    
    def print_summary(self, num_samples=None):
        """Print configuration summary.

        Args:
            num_samples: total samples (for computing actual training steps)
        """
        print("\n" + "=" * 80)
        print(f" {self.name} - Megatron Backend")
        print("=" * 80)
        
        # Resource Config
        if hasattr(self, 'resource_cfg'):
            print(f"\nResource Config:")
            print(f"  Replica: {self.resource_cfg.replica}")
            print(f"  GPU/node: {self.resource_cfg.gpu}")
            print(f"  Total GPUs: {self.resource_cfg.get_world_size()}")
        
        # Megatron Parallel Config
        print(f"\nMegatron Parallel Config:")
        print(f"  Context Parallel (CP): {self.engine.context_parallel_size}")
        print(f"  Tensor Parallel (TP): {self.engine.tensor_model_parallel_size}")
        print(f"  Pipeline Parallel (PP): {self.engine.pipeline_model_parallel_size}")
        
        # Compute detailed training parameters
        training_params = self.calculate_training_steps(num_samples)
        print(f"  Data Parallel (DP): {training_params['dp_size']} (auto)")
        
        # Data Config
        print(f"\nData Config:")
        print(f"  Seq length: {self.data.max_length}")
        print(f"  Micro batch/GPU: {training_params['micro_batch_size_per_gpu']}")
        print(f"  Gradient accumulation: {training_params['gradient_accumulation_steps']}")
        print(f"  Train batch size: {training_params['train_batch_size']}")
        print(f"    = {training_params['micro_batch_size_per_gpu']} (micro) × "
              f"{training_params['gradient_accumulation_steps']} (accum) × "
              f"{training_params['dp_size']} (DP)")
        
        # Training Steps Calculation
        if num_samples is not None:
            print(f"\nTraining Steps (based on data):")
            print(f"  Samples: {training_params['num_samples']:,}")
            print(f"  Steps/epoch: {training_params['steps_per_epoch']:,}")
            print(f"    = {training_params['num_samples']:,} (samples) ÷ "
                  f"{training_params['train_batch_size']} (batch_size)")
            print(f"  Total steps: {training_params['total_steps']:,}")
            print(f"    = {training_params['steps_per_epoch']:,} (steps/epoch) × "
                  f"{training_params['total_epochs']} (epochs)")
            print(f"  Warmup steps: {training_params['warmup_steps']:,}")
            print(f"    = {training_params['total_steps']:,} (total) × "
                  f"{training_params['warmup_ratio']:.1%}")
        else:
            print(f"\nTraining Steps:")
            print(f"  Sample count not provided; cannot compute actual steps")
            print(f"  Hint: call exp.print_summary(num_samples=YOUR_SAMPLE_COUNT)")
        
        # Training Config
        print(f"\nLR Config:")
        print(f"  Peak LR: {self.optim.lr}")
        print(f"  Min LR: {self.optim.min_lr}")
        print(f"  Decay style: {self.optim.lr_decay_style}")
        print(f"  Warmup ratio: {self.optim.lr_warmup_steps_ratio} ({float(self.optim.lr_warmup_steps_ratio)*100:.0f}%)")
        if num_samples is not None:
            print(f"  LR schedule: 0 -> {self.optim.lr} (first {training_params['warmup_steps']} steps) "
                  f"-> {self.optim.min_lr} (last {training_params['total_steps'] - training_params['warmup_steps']} steps)")
        
        print(f"\n Checkpoint Config:")
        print(f"  Save dir: {self.trainer.default_local_dir}")
        print(f"  Save freq: every {self.trainer.save_freq}")
        print(f"  Resume mode: {self.trainer.resume_mode}")
        if self.trainer.resume_from_path:
            print(f"  Resume path: {self.trainer.resume_from_path}")
        print(f"  LR scheduler state restores from checkpoint on resume")
        
        print(f"\nOther Config:")
        print(f"  Total Epochs: {self.trainer.total_epochs}")
        print(f"  Log freq: every {self.trainer.log_freq} steps")
        
        print(f"\n Communication Opt:")
        print(f"  Context Parallel (Ring-based)")
        print(f"  More efficient than Ulysses SP (All-to-all)")
        
        print("=" * 80)


if __name__ == "__main__":
    exp = Exp()
    exp.update_from_args()
    
    if hasattr(exp, 'resource_cfg'):
        exp.resource_cfg.print_summary()
    
    # Try reading data file for accurate sample count
    num_samples = None
    try:
        import pandas as pd
        if os.path.exists(exp.data.train_files):
            df = pd.read_parquet(exp.data.train_files)
            num_samples = len(df)
            print(f"\nSamples loaded from data file: {num_samples:,}")
    except Exception as e:
        print(f"\nCannot read data file to compute sample count: {e}")
        print(f"   Hint: call exp.print_summary(num_samples=YOUR_COUNT)")
    
    exp.print_summary(num_samples=num_samples)
    
    err = exp.sanity_check()
    if err:
        print(f"\nSanity Check failed:")
        print(err)
    else:
        print(f"\nSanity Check passed")
        print(f"\nLaunch Command:")
        print(f"   bash examples/sft/oprover/run_sft_local.sh")
        print(f"   (set TRAIN_SCRIPT='examples/sft/oprover/qwen3_chat_1205_megatron.py')")
        print(f"\nResume Training:")
        print(f"   set in config: self.trainer.resume_mode = 'resume_path'")
        print(f"   set path: self.trainer.resume_from_path = '/path/to/checkpoint/global_step_XXX'")
        print(f"   or use auto mode to find latest checkpoint")
