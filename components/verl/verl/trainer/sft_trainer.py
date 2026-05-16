# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
from functools import partial

os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

import logging

import hydra
import torch
import torch.distributed
from codetiming import Timer
from omegaconf import OmegaConf
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint import CheckpointHandler
from verl.utils.dataset.dataset_utils import SFTTensorCollator
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
from verl.utils.dataset.sft_dataset import SFTDataset
from verl.utils.device import get_device_name, is_cuda_available, is_npu_available
from verl.utils.distributed import destroy_global_process_group
from verl.utils.flops_counter import FlopsCounter
from verl.utils.logger import log_with_rank
from verl.utils.tracking import Tracking

if is_cuda_available:
    pass
elif is_npu_available:
    pass

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_SFT_LOGGING_LEVEL", "WARN"))


class SFTTrainer:
    def __init__(
        self,
        config,
    ):
        self.config = config

        self.rank = torch.distributed.get_rank()

        self._build_config()
        self._build_dataset()

        self._build_engine()

        self._build_dataloader()

        # Initialize resume-related variables
        self.resume_global_step = 0

        self._init_engine()

        self._build_ckpt_handler()

        self.resume_global_step = self.ckpt_handler.load_checkpoint()

        self.device_name = self.config.trainer.device

        from verl.workers.roles.utils.losses import sft_loss

        self.loss_fn = partial(sft_loss, config=None)

        self.flops_counter = FlopsCounter(self.model_config.hf_config)

        if self.rank == 0:
            print(self.config)

    def _build_ckpt_handler(self):
        resume_mode = getattr(self.config.trainer, "resume_mode", "auto")
        resume_from_path = getattr(self.config.trainer, "resume_from_path", None)
        max_ckpt_to_keep = getattr(self.config.trainer, "max_ckpt_to_keep", None)
        default_hdfs_dir = getattr(self.config.trainer, "default_hdfs_dir", None)

        self.ckpt_handler = CheckpointHandler(
            engine=self.engine,
            train_dataloader=self.train_dataloader,
            default_local_dir=self.config.trainer.default_local_dir,
            max_ckpt_to_keep=max_ckpt_to_keep,
            default_hdfs_dir=default_hdfs_dir,
            resume_mode=resume_mode,
            resume_from_path=resume_from_path,
        )

    def _build_config(self):
        from verl.utils.config import omega_conf_to_dataclass

        self.model_config = omega_conf_to_dataclass(self.config.model)
        self.engine_config = omega_conf_to_dataclass(self.config.engine)
        self.optimizer_config = omega_conf_to_dataclass(self.config.optim)
        self.checkpoint_config = omega_conf_to_dataclass(self.config.checkpoint)

    def _build_engine(self):
        from verl.workers.engine import BaseEngine, EngineRegistry

        self.engine: BaseEngine = EngineRegistry.new(
            model_type="language_model",
            backend=self.engine_config.strategy,
            model_config=self.model_config,
            engine_config=self.engine_config,
            optimizer_config=self.optimizer_config,
            checkpoint_config=self.checkpoint_config,
        )

    def _init_engine(self):
        # patch optimizer config
        if self.config.trainer.total_training_steps is not None:
            self.total_training_steps = self.config.trainer.total_training_steps
        else:
            self.total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        self.optimizer_config.total_training_steps = self.total_training_steps

        self.steps_per_epoch = len(self.train_dataloader)

        # manage save and test frequency
        self.save_freq = self.config.trainer.save_freq
        if self.save_freq == "after_each_epoch":
            self.save_freq = self.steps_per_epoch

        self.test_freq = self.config.trainer.test_freq
        if self.test_freq == "after_each_epoch":
            self.test_freq = self.steps_per_epoch

        self.engine.initialize()

    def _build_dataset(self):
        config = self.config
        tokenizer = self.model_config.tokenizer
        train_dataset = create_sft_dataset(config.data.train_files, config.data, tokenizer)
        if config.data.val_files:
            val_dataset = create_sft_dataset(config.data.val_files, config.data, tokenizer)
        else:
            val_dataset = None

        self.train_dataset, self.val_dataset = train_dataset, val_dataset

    def _build_dataloader(self):
        # build dataset
        config = self.config
        # build dataloader
        # Use data parallel rank and size instead of global rank and world size

        # Set pin_memory_device when pin_memory is enabled.
        device_name = get_device_name()

        dp_rank = self.engine.get_data_parallel_rank()
        dp_size = self.engine.get_data_parallel_size()

        self.train_sampler = DistributedSampler(
            self.train_dataset, shuffle=True, num_replicas=dp_size, rank=dp_rank, drop_last=True
        )

        self.global_batch_size = config.data.train_batch_size
        self.train_batch_size_per_dp = self.global_batch_size // dp_size
        self.collate_fn = SFTTensorCollator(config.data.pad_mode)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.train_batch_size_per_dp,
            sampler=self.train_sampler,
            collate_fn=self.collate_fn,
            num_workers=8,
            pin_memory=True,
            drop_last=True,
            pin_memory_device=device_name,
        )

        if self.val_dataset:
            self.val_sampler = DistributedSampler(
                self.val_dataset, shuffle=False, num_replicas=dp_size, rank=dp_rank, drop_last=True
            )
            self.val_dataloader = StatefulDataLoader(
                dataset=self.val_dataset,
                batch_size=self.train_batch_size_per_dp,
                sampler=self.val_sampler,
                collate_fn=self.collate_fn,
                num_workers=8,
                pin_memory=True,
                drop_last=True,
                pin_memory_device=device_name,
            )
        else:
            self.val_dataloader = None

    def fit(self):
        is_logging = self.engine.is_mp_src_rank_with_outputs() and self.engine.get_data_parallel_rank() == 0

        # TODO: add a unified tracking
        if is_logging:
            tracking = Tracking(
                project_name=self.config.trainer.project_name,
                experiment_name=self.config.trainer.experiment_name,
                default_backend=self.config.trainer.logger,
                config=OmegaConf.to_container(self.config, resolve=True),
            )

        global_step = self.resume_global_step  # Start from resumed step
        last_valid_metric = None

        log_with_rank(
            f"Total training steps: {self.total_training_steps},",
            logger=logger,
            rank=0,
            log_only_rank_0=True,
        )

        # With StatefulDataLoader, we don't need to manually calculate epochs and steps
        # The dataloader will automatically resume from where it left off
        if global_step > 0:
            log_with_rank(
                f"StatefulDataLoader will automatically resume from global step: {global_step}",
                logger=logger,
                rank=0,
                log_only_rank_0=True,
            )

        # Calculate which epoch we're starting from for sampler.set_epoch()
        start_epoch = global_step // self.steps_per_epoch

        meta_info = {
            "use_remove_padding": self.config.model.use_remove_padding,
            "use_dynamic_bsz": self.config.data.use_dynamic_bsz,
            "max_token_len_per_gpu": self.config.data.max_token_len_per_gpu,
            "micro_batch_size_per_gpu": self.config.data.micro_batch_size_per_gpu,
            "temperature": 1.0,
            "global_batch_size": self.global_batch_size,
            "pad_mode": self.config.data.pad_mode,
            "pad_token_id": self.model_config.tokenizer.pad_token_id,
        }

        train_time = 0
        total_tokens = 0
        for epoch in range(start_epoch, self.config.trainer.total_epochs):
            self.train_sampler.set_epoch(epoch=epoch)

            for step_in_epoch, data in enumerate(
                tqdm(
                    self.train_dataloader,
                    initial=global_step % self.steps_per_epoch if epoch == start_epoch else 0,
                    total=self.steps_per_epoch,
                    desc=f"Epoch {epoch + 1}/{self.config.trainer.total_epochs}",
                    disable=not is_logging,
                )
            ):
                global_step += 1

                # construct tensordict
                data = tu.get_tensordict(tensor_dict=data, non_tensor_dict=meta_info)

                with self.engine.train_mode():
                    with Timer(name="update_policy", logger=None) as timer:
                        output = self.engine.train_batch(data=data, loss_function=self.loss_fn)
                lr = self.engine.lr_scheduler_step()

                if self.engine.is_mp_src_rank_with_outputs():
                    metrics = output["metrics"]

                    loss = torch.mean(torch.tensor(metrics["loss"], device=self.device_name))

                    # mean over dp group
                    is_nested = data["input_ids"].is_nested
                    if is_nested:
                        batch_seqlens: torch.Tensor = data["input_ids"].offsets().diff()
                    else:
                        batch_seqlens: torch.Tensor = data["attention_mask"].sum(dim=-1)
                    batch_seqlens = batch_seqlens.to(self.device_name)  # (global_bsz // dp)

                    output_tensor = torch.randint(
                        0,
                        100,
                        (batch_seqlens.shape[0] * self.engine.get_data_parallel_size(),),
                        device=self.device_name,
                    )  # (global_bsz,)

                    torch.distributed.all_gather_into_tensor(
                        output_tensor=output_tensor,
                        input_tensor=batch_seqlens,
                        group=self.engine.get_data_parallel_group(),
                    )
                    torch.distributed.all_reduce(
                        loss, op=torch.distributed.ReduceOp.AVG, group=self.engine.get_data_parallel_group()
                    )

                    batch_seqlens = output_tensor.tolist()
                    loss = loss.item()

                    # TODO: we can actual accumulate metrics for N steps and perform aggregate metrics
                    metrics["loss"] = loss
                    metrics["train/loss"] = metrics.pop("loss")
                    metrics["train/grad_norm"] = metrics.pop("grad_norm")
                    metrics["train/lr"] = lr
                    metrics["train/global_tokens"] = output_tensor.sum().item()
                    total_tokens += metrics["train/global_tokens"]
                    metrics["train/total_tokens(B)"] = total_tokens / 1e9
                    # mfu
                    delta_time = timer.last
                    estimated_flops, promised_flops = self.flops_counter.estimate_flops(batch_seqlens, delta_time)
                    metrics["train/mfu"] = estimated_flops / promised_flops / torch.distributed.get_world_size()

                    if self.engine.get_data_parallel_rank() == 0:
                        tracking.log(data=metrics, step=global_step)

                is_last_step = global_step >= self.total_training_steps
                is_valid_step = global_step % self.test_freq == 0
                is_save_step = global_step % self.save_freq == 0

                # Skip validation at the last step to avoid hanging
                # Only do validation at regular intervals during training
                if (not is_last_step and self.test_freq > 0 and is_valid_step and self.val_dataloader is not None):
                    # Perform validation
                    val_losses = []
                    for val_data in self.val_dataloader:
                        with self.engine.eval_mode():
                            # construct tensordict
                            val_data = tu.get_tensordict(tensor_dict=val_data, non_tensor_dict=meta_info)
                            output = self.engine.infer_batch(data=val_data, loss_function=self.loss_fn)
                            if self.engine.is_mp_src_rank_with_outputs():
                                val_losses.extend(output["metrics"]["loss"])

                    if self.engine.is_mp_src_rank_with_outputs():
                        val_loss = torch.mean(torch.tensor(val_losses, device=self.device_name))
                        # average over data parallel group
                        torch.distributed.all_reduce(
                            val_loss, op=torch.distributed.ReduceOp.AVG, group=self.engine.get_data_parallel_group()
                        )

                    if is_logging:
                        metric = {"val/loss": val_loss.detach().item()}
                        tracking.log(data=metric, step=global_step)
                        last_valid_metric = metric
                    torch.distributed.barrier()

                if is_last_step or (self.save_freq > 0 and is_save_step):
                    self.ckpt_handler.save_checkpoint(step=global_step)

                if is_last_step:
                    if is_logging:
                        print(f"Total time for train steps: {train_time:.2f}s")
                        print(f"Final validation metrics: {last_valid_metric}")
                    return


def run_sft(config):
    from verl.utils.distributed import initialize_global_process_group

    initialize_global_process_group()
    trainer = SFTTrainer(config=config)
    trainer.fit()
    destroy_global_process_group()


def _detect_gpu_type():
    """Detect the GPU model of the current node, returning e.g. 'H200', 'H800', 'H100', 'A100'"""
    import subprocess as _sp
    try:
        proc = _sp.run(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5
        )
        if proc.returncode == 0 and proc.stdout.strip():
            name = proc.stdout.strip().split('\n')[0].strip()
            for model in ['H200', 'H800', 'H100', 'A800', 'A100']:
                if model in name.upper():
                    return model
            return name
    except Exception:
        pass
    return None


def _detect_node_ip():
    """
    Auto-detect the outbound IP address of the current node (no hardcoded IP prefix needed).
    Uses a UDP socket trick to get the local IP for the default route, without sending real data.
    """
    import socket as _socket
    for target in ['10.255.255.255', '192.168.255.255', '8.8.8.8']:
        try:
            s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
            s.settimeout(0)
            s.connect((target, 1))
            ip = s.getsockname()[0]
            s.close()
            if ip and ip != '127.0.0.1':
                return ip
        except Exception:
            pass
    try:
        ip = _socket.gethostbyname(_socket.gethostname())
        if ip and ip != '127.0.0.1':
            return ip
    except Exception:
        pass
    return None


def auto_configure_nccl_env(target_ip_prefix=None):
    """
    Auto-configure NCCL environment (IPv4/RoCE enhanced)

    Features:
    1. Look up physical NIC name by target_ip_prefix to achieve "specified IP" behavior.
    2. Auto-detect Active IB devices and GID Index.
    3. Inject H100/RoCE compatible environment variables to fix errno 22 and remote GID :: errors.
    """
    import os
    import socket
    import subprocess
    import logging
    import shutil
    import glob
    import sys

    # Configure logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        stream=sys.stdout
    )
    logger = logging.getLogger("NCCL_AUTO_CONFIG")
    hostname = socket.gethostname()
    
    # Force flush stdout to ensure logs appear in real time
    print(f"[NCCL_AUTO_CONFIG] Starting on {hostname}...", flush=True)
    logger.info(f"[{hostname}] Starting NCCL auto-configuration...")

    # -------------------------------------------------------------------------
    # 0. Auto-detect IP prefix (if not specified)
    # -------------------------------------------------------------------------
    if target_ip_prefix is None:
        detected_ip = _detect_node_ip()
        if detected_ip:
            parts = detected_ip.split('.')
            target_ip_prefix = '.'.join(parts[:2])
            logger.info(f"[{hostname}] 🔍 Auto-detected node IP: {detected_ip}, using prefix: {target_ip_prefix}")
        else:
            target_ip_prefix = "10"
            logger.warning(f"[{hostname}] ⚠️ Could not auto-detect node IP, using broad prefix: {target_ip_prefix}")

    # -------------------------------------------------------------------------
    # 1. Network protocol stack (fixes Remote GID ::)
    # -------------------------------------------------------------------------
    os.environ["NCCL_SOCKET_FAMILY"] = "AF_INET"
    os.environ["NCCL_COMM_ID_IPv6_DISABLE"] = "1"
    
    print(f"[NCCL_AUTO_CONFIG][{hostname}] Protocol locked to IPv4 (AF_INET)", flush=True)

    # -------------------------------------------------------------------------
    # 2. Socket NICs: use exclusion-based selection (don't lock to a specific interface, let NCCL choose)
    # -------------------------------------------------------------------------
    # NOTE: NCCL supports ^ exclusion syntax, but Gloo does not! Gloo needs an explicit interface name or no setting
    socket_exclude = "^lo,docker,veth,kube,cali,flannel,cni,virbr,vmnet,tun,tap"
    os.environ["NCCL_SOCKET_IFNAME"] = socket_exclude
    # Gloo/TP: don't set exclusion-based selection; let them auto-detect or set an explicit interface
    _gloo_iface = None
    try:
        import subprocess
        result = subprocess.run(
            ["ip", "-o", "-4", "addr", "show"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            _skip = {"lo", "docker", "veth", "kube", "cali", "flannel", "cni", "virbr", "vmnet", "tun", "tap"}
            for line in result.stdout.strip().split("\n"):
                parts = line.split()
                if len(parts) >= 2:
                    iface = parts[1]
                    if not any(iface.startswith(s) for s in _skip):
                        _gloo_iface = iface
                        break
    except Exception:
        pass
    if _gloo_iface:
        os.environ["GLOO_SOCKET_IFNAME"] = _gloo_iface
        os.environ["TP_SOCKET_IFNAME"] = _gloo_iface
        print(f"[NCCL_AUTO_CONFIG][{hostname}] GLOO_SOCKET_IFNAME={_gloo_iface}", flush=True)
    else:
        os.environ.pop("GLOO_SOCKET_IFNAME", None)
        os.environ.pop("TP_SOCKET_IFNAME", None)
        print(f"[NCCL_AUTO_CONFIG][{hostname}] GLOO_SOCKET_IFNAME not set (auto)", flush=True)
    print(f"[NCCL_AUTO_CONFIG][{hostname}] NCCL_SOCKET_IFNAME={socket_exclude}", flush=True)

    # -------------------------------------------------------------------------
    # 3. GPU type detection (for logging only)
    # -------------------------------------------------------------------------
    gpu_type = _detect_gpu_type()
    print(f"[NCCL_AUTO_CONFIG][{hostname}] Detected GPU type: {gpu_type or 'unknown'}", flush=True)

    # -------------------------------------------------------------------------
    # 4. IB/RoCE device and GID probing
    # -------------------------------------------------------------------------
    # H100/H800/A800: some IB devices have empty GIDs; must force an ACTIVE device
    # H200: GPU-NIC is 1:1 bound, cannot lock to a single device
    found_ib_hca = None

    if gpu_type in ('H100', 'H800', 'A800', 'A100'):
        mlx_devs = sorted(glob.glob("/sys/class/infiniband/mlx5_*"))
        for dev_path in mlx_devs:
            try:
                port_state_file = os.path.join(dev_path, "ports", "1", "state")
                if os.path.exists(port_state_file):
                    with open(port_state_file, 'r') as f:
                        state = f.read().strip()
                        if "ACTIVE" in state:
                            found_ib_hca = os.path.basename(dev_path)
                            break
            except Exception:
                continue

        if not found_ib_hca and mlx_devs:
            found_ib_hca = os.path.basename(mlx_devs[0])

        if found_ib_hca:
            os.environ["NCCL_IB_HCA"] = found_ib_hca
            print(f"[NCCL_AUTO_CONFIG][{hostname}] NCCL_IB_HCA={found_ib_hca} (forced for {gpu_type})", flush=True)
    else:
        print(f"[NCCL_AUTO_CONFIG][{hostname}] NCCL_IB_HCA not set (auto for {gpu_type or 'unknown'})", flush=True)

    # Auto-detect GID Index (required for RoCE)
    found_gid_index = None
    ib_hca_for_gid = found_ib_hca or "mlx5_0"
    if shutil.which("show_gids"):
        try:
            proc = subprocess.run(["show_gids"], capture_output=True, text=True)
            for line in proc.stdout.strip().split('\n'):
                if target_ip_prefix in line and ib_hca_for_gid in line and "v2" in line:
                    parts = line.split()
                    try:
                        for part in parts:
                            if part.isdigit() and int(part) < 255 and int(part) > 0:
                                if "." not in part:
                                    found_gid_index = part
                                    break
                    except:
                        pass
                    if found_gid_index: 
                        break
        except Exception:
            pass

    if found_gid_index:
        os.environ['NCCL_IB_GID_INDEX'] = str(found_gid_index)
    else:
        os.environ['NCCL_IB_GID_INDEX'] = "3"
    print(f"[NCCL_AUTO_CONFIG][{hostname}] NCCL_IB_GID_INDEX={os.environ.get('NCCL_IB_GID_INDEX')}", flush=True)

    # -------------------------------------------------------------------------
    # 5. Hardware compatibility and stability patches (fixes errno 22)
    # -------------------------------------------------------------------------
    os.environ["NCCL_IB_PCI_RELAXED_ORDERING"] = "0"
    os.environ["NCCL_IB_ROCE_VERSION_NUM"] = "2"
    os.environ["NCCL_SHARP_DISABLE"] = "1"
    os.environ["NCCL_COLLNET_ENABLE"] = "0"

    # H800/A800: disable GDR; H200/H100: enable GDR
    if gpu_type in ('H800', 'A800'):
        os.environ.setdefault("NCCL_NET_GDR_LEVEL", "0")
        print(f"[NCCL_AUTO_CONFIG][{hostname}] NCCL_NET_GDR_LEVEL=0 (disabled for {gpu_type})", flush=True)
    else:
        print(f"[NCCL_AUTO_CONFIG][{hostname}] NCCL_NET_GDR_LEVEL not set (GDR enabled for {gpu_type or 'unknown'})", flush=True)

    os.environ.setdefault("NCCL_IB_QPS_PER_CONNECTION", "1")
    os.environ["NCCL_IB_TIMEOUT"] = "22"
    os.environ.setdefault("NCCL_IB_RETRY_CNT", "7")
    os.environ.setdefault("NCCL_P2P_DISABLE", "0")
    os.environ.setdefault("NCCL_IB_DISABLE", "0")
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
    
    print(f"[NCCL_AUTO_CONFIG][{hostname}] NCCL config done. GPU={gpu_type}, IB_HCA={os.environ.get('NCCL_IB_HCA', 'N/A')}, GDR={os.environ.get('NCCL_NET_GDR_LEVEL')}, SOCKET_IF={os.environ.get('NCCL_SOCKET_IFNAME')}", flush=True)


@hydra.main(config_path="config", config_name="sft_trainer_engine", version_base=None)
def main(config):
    # Flush immediately so logs are visible
    print("="*80, flush=True)
    print(f"🚀 Megatron SFT Trainer Starting (Rank {os.environ.get('RANK', '?')})", flush=True)
    print("="*80, flush=True)
    
    # Configure NCCL before initializing distributed training
    auto_configure_nccl_env()
    
    print(f"✅ NCCL configuration completed, starting training...", flush=True)
    run_sft(config)


def create_sft_dataset(data_paths, data_config, tokenizer):
    """Create a dataset."""
    # build dataset
    # First check if a custom dataset class is specified
    if data_config.custom_cls.get("path", None):
        from verl.utils.import_utils import load_extern_type

        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
    # Then check if multi-turn dataset should be used
    # Check multiple ways to detect single-turn format (OmegaConf compatibility)
    elif (data_config.get("multiturn", {}).get("enable", None) is False or
          hasattr(data_config, "prompt_key") or 
          "prompt_key" in dir(data_config) or
          (hasattr(data_config, "get") and data_config.get("prompt_key", None) is not None)):
        dataset_cls = SFTDataset
    else:
        # Default to multi-turn dataset
        dataset_cls = MultiTurnSFTDataset

    # Create datasets based on the selected class
    dataset = dataset_cls(parquet_files=data_paths, tokenizer=tokenizer, config=data_config)
    return dataset


if __name__ == "__main__":
    os.environ['TORCH_COMPILE_DISABLE'] = '1'
    main()
