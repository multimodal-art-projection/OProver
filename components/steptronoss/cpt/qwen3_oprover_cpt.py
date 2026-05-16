from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from configurize import Ref

from steptronoss.data.datasets.compile_dataset import CompiledDataset
from steptronoss.exp.base_exp import (
    BaseExp,
    DataConfig,
    GradientManagerConfig,
    ParallelConfig,
    ProfilerConfig,
    TokenizerConfig,
)
from steptronoss.exp.checkpointing import CheckpointConfig
from steptronoss.exp.lr_schedulers import CosineSchedulerConfig
from steptronoss.exp.ntp import NTPTrainerConfig, PretrainMetricConfig
from steptronoss.exp.resources import TorchrunResourceConfig
from steptronoss.model.common.feed_forward import FeedForwardConfig
from steptronoss.model.common.grouped_query_attention import AttentionConfig
from steptronoss.model.common.parallel_embedding import (
    InputEmbeddingConfig,
    OutputEmbeddingConfig,
)
from steptronoss.model.decoder_model import DecoderLLMConfig


QWEN3_EOS_TOKEN_ID = 151643


class Qwen3TokenizerConfig(TokenizerConfig):
    tokenizer_path: str = os.environ.get("OPROVER_QWEN3_TOKENIZER", "Qwen/Qwen3-8B-Base")
    vocab_size = 151936
    make_vocab_size_divisible_by = 1

    def build_tokenizer(self):
        from steptronoss.tokenizer.hf_compat_tokenizer import HFCompatTokenizer

        return HFCompatTokenizer(hf_path=self.tokenizer_path)


class Qwen3AttentionConfig(AttentionConfig):
    def __init__(self):
        super().__init__()
        self.causal = True
        self.attention_dropout = 0.0
        self.use_sliding_window = False
        self.num_attention_heads = 32
        self.num_attention_groups = 8
        self.head_dim = 128
        self.hidden_size = 4096
        self.use_headwise_attn_gate = False
        self.use_qkv_bias = False
        self.sliding_window_size = -1
        self.use_qk_norm = False
        self.layernorm_epsilon = 1e-6
        self.rms_norm_zero_gamma = False
        self.recompute_qknorm_rope = False
        self.qk_rope_head_dim = None
        self.rope_theta = 1_000_000.0
        self.yarn_beta_slow = 1.0
        self.yarn_beta_fast = 32.0
        self.ntk_interp_ratio = 1.0
        self.max_position_embeddings = 327680


class Qwen3FeedForwardConfig(FeedForwardConfig):
    def __init__(self):
        super().__init__()
        self.hidden_size = 4096
        self.ffn_hidden_size = 12288
        self.layernorm_epsilon = 1e-6
        self.rms_norm_zero_gamma = False
        self.swiglu_recompute_silu_out_proj = True


class Qwen3InputEmbeddingConfig(InputEmbeddingConfig):
    def __init__(self):
        super().__init__()
        self.vocab_size = 151936
        self.hidden_size = 4096
        self.embedding_weights_in_fp32 = False
        self.fp32_residual_connection = False


class Qwen3OutputEmbeddingConfig(OutputEmbeddingConfig):
    def __init__(self):
        super().__init__()
        self.vocab_size = 151936
        self.hidden_size = 4096
        self.fp32_rms_norm = True
        self.rms_norm_zero_gamma = False
        self.layernorm_epsilon = 1e-6
        self.gather_output = False


class Qwen3ParallelConfig(ParallelConfig):
    def __init__(self):
        super().__init__()
        self.tensor_model_parallel_size = 8
        self.pipeline_model_parallel_size = 1
        self.virtual_pipeline_model_parallel_size = 1
        self.context_parallel_size = 1
        self.expert_model_parallel_size = 1
        self.expert_tensor_parallel_size = 1


class Qwen3_8BLongContextConfig(DecoderLLMConfig):
    ffn_cfg = Qwen3FeedForwardConfig
    attn_cfg = Qwen3AttentionConfig
    tok_embed_cfg = Qwen3InputEmbeddingConfig
    out_embed_cfg = Qwen3OutputEmbeddingConfig
    parallel_cfg = Qwen3ParallelConfig

    def __init__(self):
        super().__init__()
        self.num_layers = 36
        self.hidden_size = 4096
        self.layernorm_epsilon = 1e-6
        self.rms_norm_zero_gamma = False
        self.recompute = True
        self.tie_embedding = False
        self.params_dtype = torch.bfloat16
        self.variable_seq_lengths = True
        self.tp_cfg.sequence_parallel = True
        self.tp_cfg.async_tensor_model_parallel_allreduce = False
        self.overlap_p2p_comm = True

    def build_model(self):
        from steptronoss.model.qwen_dense import QwenModel

        return QwenModel(cfg=self, layer_map=self.build_layer_map())


class OProverTorchrunResourceConfig(TorchrunResourceConfig):
    def __init__(self):
        super().__init__()
        self.replica = int(os.environ.get("OPROVER_CPT_REPLICA", "1"))
        self.gpu = int(os.environ.get("OPROVER_CPT_GPUS_PER_NODE", "8"))
        self.envs = {
            "TOKENIZERS_PARALLELISM": "false",
            "MEGATRON_STEPCCL_BUFSIZE_MB": os.environ.get("MEGATRON_STEPCCL_BUFSIZE_MB", "4096"),
        }


class TokenizedSample(dict):
    def __len__(self) -> int:
        return len(self["tokens"])


class TokenizedDatasetView:
    def __init__(self, dataset: Any, eos_token_id: int = QWEN3_EOS_TOKEN_ID, add_eos: bool = False) -> None:
        self.dataset = dataset
        self.eos_token_id = eos_token_id
        self.add_eos = add_eos

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> TokenizedSample:
        sample = self.dataset[idx]
        if isinstance(sample, TokenizedSample):
            return sample
        return _normalize_tokenized_sample(sample, eos_token_id=self.eos_token_id, add_eos=self.add_eos)


class TokenizedJsonDataset:
    def __init__(
        self,
        paths: str | list[str],
        tokenizer_path: str | None = None,
        eos_token_id: int = QWEN3_EOS_TOKEN_ID,
        add_eos: bool = True,
    ) -> None:
        self.paths = _expand_data_paths(paths)
        self.tokenizer_path = tokenizer_path
        self.eos_token_id = eos_token_id
        self.add_eos = add_eos
        self._index = _build_json_index(self.paths)
        self._tokenizer = None

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        path, line_no = self._index[idx]
        sample = _read_json_sample(path, line_no)
        return self._normalize_sample(sample)

    def _normalize_sample(self, sample: Any) -> dict[str, list[int]]:
        if isinstance(sample, dict) and sample.get("tokens", sample.get("input_ids")) is None and "text" in sample:
            sample = {**sample, "tokens": self._encode_text(str(sample["text"]))}
        return _normalize_tokenized_sample(sample, eos_token_id=self.eos_token_id, add_eos=self.add_eos)

    def _encode_text(self, text: str) -> list[int]:
        if self._tokenizer is None:
            if not self.tokenizer_path:
                raise ValueError("'text' samples require tokenizer_path.")
            from steptronoss.tokenizer.hf_compat_tokenizer import HFCompatTokenizer

            self._tokenizer = HFCompatTokenizer(hf_path=self.tokenizer_path)
        return self._tokenizer.encode(text, add_special_tokens=False)


class OProverCPTDataConfig(DataConfig):
    data_root: str = os.environ.get("OPROVER_DATA_ROOT", "./data/oprover")
    tokenizer_path: str = Ref("..tokenizer_cfg.tokenizer_path")
    max_packing_seqlen: int = Ref("..trainer_cfg.global_seq_length")
    seqlen_divisible_by: int = 64
    oversize_policy: str = "drop"
    dataset_sampling: str = "random"
    add_eos: bool = True
    async_num_workers: int = 16
    eos_token_id: int = QWEN3_EOS_TOKEN_ID
    global_data_keys = ["cu_seqlens", "position_id"]

    fixed_datasets = [
        ("sft_newformat", "sft_newformat/tokenized"),
        ("statement_proof_1127", "statement_proof/tokenized_1127"),
        ("github_lean_v1", "github_lean_v1/tokenized"),
    ]
    fixed_datasets_target_ratio: float = 0.30
    ratio_datasets = [
        ("nemotron_math", "nemotron_cc_math_4plus/tokenized", 0.30),
        ("opc_annealing", "opc-annealing-corpus/tokenized", 0.20),
        ("openthoughts", "OpenThoughts/tokenized", 0.10),
        ("prolong_64k", "prolong-64k/tokenized", 0.10),
    ]

    def build_dataloader(self, dp_rank=0, dp_size=1):
        from steptronoss.data.dataloader.packed_dataloader import MixedPackedDataloader
        from steptronoss.data.nextable import DPMux, async_accelearte_slowfast

        datasets, epochs = self._build_datasets_and_epochs()
        dataloader = MixedPackedDataloader(
            datasets=datasets,
            epochs=epochs,
            max_length=self.max_packing_seqlen + 1,
            oversize_policy=self.oversize_policy,
            transform=self.pack,
            dataset_sampling=self.dataset_sampling,
        )
        dataloader = DPMux(dataloader, dp_size=dp_size, dp_rank=dp_rank)
        if self.async_num_workers > 0:
            dataloader = async_accelearte_slowfast(dataloader, num_workers=self.async_num_workers)
        return dataloader

    def preprocess(self, batch: dict) -> dict:
        cu_seqlens = batch["cu_seqlens"].to("cuda")
        position_id = batch["position_id"].to("cuda")
        max_seq_len = torch.max(cu_seqlens[1:] - cu_seqlens[:-1])
        return {
            "input_ids": batch["tokens"].to("cuda")[None].contiguous(),
            "labels": batch["labels"].to("cuda")[None].contiguous(),
            "loss_masks": batch["loss_mask"].to("cuda")[None].contiguous(),
            "cu_seqlens": cu_seqlens,
            "max_seq_len": max_seq_len,
            "position_id": position_id.to("cuda"),
        }

    def pack(self, pieces: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        sizes = [max(0, len(piece["tokens"]) - 1) for piece in pieces]
        total_size = sum(sizes)
        if total_size % self.seqlen_divisible_by != 0:
            padding_size = self.seqlen_divisible_by - total_size % self.seqlen_divisible_by
            padding_tokens = [self.eos_token_id] * (padding_size + 1)
            pieces.append({"tokens": padding_tokens, "loss_mask": [0] * len(padding_tokens)})
            sizes.append(padding_size)

        tokens = torch.cat([torch.tensor(piece["tokens"][:-1], dtype=torch.long) for piece in pieces])
        labels = torch.cat([torch.tensor(piece["tokens"][1:], dtype=torch.long) for piece in pieces])
        loss_mask = torch.cat([torch.tensor(piece["loss_mask"][1:], dtype=torch.float32) for piece in pieces])
        size_tensor = torch.tensor(sizes, dtype=torch.int32)
        cu_seqlens = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(size_tensor, 0)])

        from steptronoss.utils.general import get_position_id_from_cu_seqlens

        return {
            "tokens": tokens,
            "labels": labels,
            "loss_mask": loss_mask,
            "cu_seqlens": cu_seqlens,
            "max_seq_len": size_tensor.max(),
            "position_id": get_position_id_from_cu_seqlens(cu_seqlens),
        }

    def _build_datasets_and_epochs(self) -> tuple[list[Any], list[float]]:
        fixed_entries = [(name, self._resolve_path(path), 1.0) for name, path in self.fixed_datasets]
        fixed_token_total = sum(self._estimate_tokens(path) for _, path, _ in fixed_entries)
        if fixed_token_total <= 0:
            raise ValueError("Fixed datasets are empty; cannot derive CPT mixture epochs.")

        total_target_tokens = fixed_token_total / self.fixed_datasets_target_ratio
        ratio_entries = []
        for name, path, target_ratio in self.ratio_datasets:
            resolved_path = self._resolve_path(path)
            available_tokens = self._estimate_tokens(resolved_path)
            target_tokens = total_target_tokens * target_ratio
            epoch = target_tokens / max(available_tokens, 1)
            ratio_entries.append((name, resolved_path, epoch))

        entries = [*fixed_entries, *ratio_entries]
        datasets = [
            _build_dataset(path, tokenizer_path=self.tokenizer_path, eos_token_id=self.eos_token_id, add_eos=self.add_eos)
            for _, path, _ in entries
        ]
        epochs = [epoch for _, _, epoch in entries]
        return datasets, epochs

    def _estimate_tokens(self, path: str) -> int:
        return _estimate_dataset_tokens(path, tokenizer_path=self.tokenizer_path, eos_token_id=self.eos_token_id)

    def _resolve_path(self, path: str) -> str:
        if os.path.isabs(path):
            return path
        return os.path.join(self.data_root, path)


class OProverCPTTrainerConfig(NTPTrainerConfig):
    def __init__(self):
        super().__init__()
        self.global_seq_length = 64 * 1024
        self.micro_batch_size = 1
        self.global_batch_size = 128


class OProverCPTExp(BaseExp):
    log_dir = os.environ.get("OPROVER_LOG_ROOT", "./tensorboard_logs/oprover-cpt")

    resource_cfg = OProverTorchrunResourceConfig
    tokenizer_cfg = Qwen3TokenizerConfig
    model_cfg = Qwen3_8BLongContextConfig
    trainer_cfg = OProverCPTTrainerConfig
    optimizer_cfg = GradientManagerConfig
    scheduler_cfg = CosineSchedulerConfig
    data_cfg = OProverCPTDataConfig
    checkpoint_cfg = CheckpointConfig
    metric_cfg = PretrainMetricConfig
    profiler_cfg = ProfilerConfig

    def __init__(self):
        super().__init__()
        self.optimizer_cfg.optimizer_cfg.lr = 1e-5
        self.optimizer_cfg.optimizer_cfg.weight_decay = 0.1
        self.optimizer_cfg.clip_grad = 1.0
        self.optimizer_cfg.use_distributed_optimizer = True
        self.optimizer_cfg.params_dtype = torch.bfloat16
        self.scheduler_cfg.lr = 1e-5
        self.scheduler_cfg.min_lr = 1e-6
        self.scheduler_cfg.weight_decay = 0.1
        self.scheduler_cfg.total_schedule = 1000
        self.scheduler_cfg.warmup_schedule = 100
        self.scheduler_cfg.scheduler_unit = "iter"
        self.checkpoint_cfg.save_dir = os.environ.get("OPROVER_OUTPUT_ROOT", "./outputs/oprover-cpt")
        self.checkpoint_cfg.save_interval = 100

    def configure_optimizable(self):
        from steptronoss.utils.optimizable import set_optimization

        set_optimization(AttentionCore="flash-attn", default="torch_compile")

    def train(self):
        self.update_from_args()
        self.sanity_check()
        trainer = self.trainer_cfg.get_trainer_cls()(exp=self)
        self.configure_optimizable()
        trainer.train()


def _expand_data_paths(paths: str | list[str]) -> list[Path]:
    raw_paths = [paths] if isinstance(paths, str) else list(paths)
    expanded: list[Path] = []
    for raw_path in raw_paths:
        path = Path(raw_path)
        if path.is_dir():
            if (path / "compiled_dataset.pkl").exists():
                expanded.append(path)
            else:
                expanded.extend(sorted(path.rglob("*.json")))
                expanded.extend(sorted(path.rglob("*.jsonl")))
        elif path.suffix in {".json", ".jsonl"}:
            expanded.append(path)
    if not expanded:
        raise FileNotFoundError(f"No JSON/JSONL or CompiledDataset data found under: {raw_paths}")
    return expanded


def _build_dataset(path: str, tokenizer_path: str, eos_token_id: int, add_eos: bool):
    if (Path(path) / "compiled_dataset.pkl").exists():
        return TokenizedDatasetView(CompiledDataset(path), eos_token_id=eos_token_id, add_eos=add_eos)
    return TokenizedJsonDataset(path, tokenizer_path=tokenizer_path, eos_token_id=eos_token_id, add_eos=add_eos)


def _build_json_index(paths: list[Path]) -> list[tuple[Path, int | None]]:
    index: list[tuple[Path, int | None]] = []
    for path in paths:
        if path.is_dir() and (path / "compiled_dataset.pkl").exists():
            raise ValueError("CompiledDataset paths should bypass TokenizedJsonDataset.")
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle):
                    if line.strip():
                        index.append((path, line_no))
        elif path.suffix == ".json":
            with path.open("r", encoding="utf-8") as handle:
                obj = json.load(handle)
            if isinstance(obj, list):
                index.extend((path, line_no) for line_no in range(len(obj)))
            else:
                index.append((path, None))
    if not index:
        raise ValueError(f"No samples found in {paths}")
    return index


def _read_json_sample(path: Path, line_no: int | None) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            for current_line, line in enumerate(handle):
                if current_line == line_no:
                    return json.loads(line)
        obj = json.load(handle)
    if line_no is None:
        return obj
    return obj[line_no]


def _estimate_dataset_tokens(path: str, tokenizer_path: str = "", eos_token_id: int = QWEN3_EOS_TOKEN_ID) -> int:
    # Estimation uses add_eos=False so that mixture ratios reflect raw token counts,
    # not counts inflated by the per-sample EOS appended at training time.
    dataset = _build_dataset(path, tokenizer_path=tokenizer_path, eos_token_id=eos_token_id, add_eos=False)
    source_dataset = dataset.dataset if isinstance(dataset, TokenizedDatasetView) else dataset
    if isinstance(source_dataset, CompiledDataset) and source_dataset.sample_meta:
        return int(sum(int(meta) for meta in source_dataset.sample_meta if meta is not None))
    return sum(len(dataset[i]["tokens"]) for i in range(len(dataset)))


def _normalize_tokenized_sample(sample: Any, eos_token_id: int, add_eos: bool) -> TokenizedSample:
    if isinstance(sample, list):
        tokens = sample
        loss_mask = None
    elif isinstance(sample, dict):
        tokens = sample.get("tokens", sample.get("input_ids"))
        loss_mask = sample.get("loss_mask", sample.get("loss_masks"))
    else:
        raise TypeError(f"Unsupported sample type: {type(sample).__name__}")

    if tokens is None:
        raise KeyError("Tokenized CPT sample must contain 'tokens', 'input_ids', or 'text'.")

    tokens = _to_int_list(tokens)
    if add_eos and (not tokens or tokens[-1] != eos_token_id):
        tokens = [*tokens, eos_token_id]

    if loss_mask is None:
        mask = [1] * len(tokens)
    else:
        mask = _to_int_list(loss_mask)
        if len(mask) < len(tokens):
            mask = [*mask, *([1] * (len(tokens) - len(mask)))]
        elif len(mask) > len(tokens):
            mask = mask[: len(tokens)]

    return TokenizedSample(tokens=tokens, loss_mask=mask)


def _to_int_list(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        raise TypeError(f"Expected token list, got {type(value).__name__}")
    return [int(item) for item in value]


Exp = OProverCPTExp


if __name__ == "__main__":
    Exp().train()
