#!/usr/bin/env python3
"""Lightweight publication audit for the OProver OSS snapshot."""
from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_CORE_FILES = [
    "scripts/oprover_env.sh",
    "scripts/run_concurrent.sh",
    "components/inference/run_tp_feedback.sh",
    "components/inference/run_tp_feedback.py",
    "components/inference/infer/data_loader.py",
    "components/inference/infer/infer.py",
    "components/inference/post_process/custom_post_processor.py",
    "components/kimina-lean-server/server/proof/start_servers.sh",
    "components/verl/examples/grpo_trainer/prover_rl_new/round2_32b_gspo_415.sh",
    "components/verl/examples/grpo_trainer/prover_lean4_server/run_local_lean4.sh",
    "components/verl/examples/sft/oprover/run_sft.sh",
    "components/verl/examples/sft/oprover/run_sft_local.sh",
    "components/verl/examples/sft/oprover/run_sft_local_megatron.sh",
    "components/verl/examples/sft/oprover/convert_cot_proof_to_sft.sh",
    "components/verl/examples/sft/oprover/qwen3_chat_1205.py",
    "components/verl/examples/sft/oprover/qwen3_chat_1205_megatron.py",
    "components/verl/examples/sft/oprover/qwen3_megatron_32k.py",
    "components/verl/examples/data_preprocess/lean4.py",
    "components/verl/examples/data_preprocess/lean4_streaming.py",
    "components/verl/examples/data_preprocess/merge_retrieval_db.py",
    "components/steptronoss/cpt/qwen3_oprover_cpt.py",
]

SENSITIVE_PATTERNS = [
    "/data/code",
    "/madehua",
]

def read_text(path: Path) -> str:
    try:
        if path.stat().st_size > 2 * 1024 * 1024:
            return ""
        return path.read_text(errors="ignore")
    except OSError:
        return ""

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--all", action="store_true", help="scan all text files, not only supported core files")
    args = parser.parse_args()
    root = args.root.resolve()

    if args.all:
        files = [p for p in root.rglob("*") if p.is_file() and "/.git/" not in str(p)]
    else:
        files = [root / rel for rel in DEFAULT_CORE_FILES]

    hits = []
    missing = []
    for path in files:
        if not path.exists():
            missing.append(str(path.relative_to(root)))
            continue
        text = read_text(path)
        matched = [pattern for pattern in SENSITIVE_PATTERNS if pattern in text]
        for line in text.splitlines():
            if "WANDB_API_KEY=" in line and "${WANDB_API_KEY" not in line:
                matched.append("hardcoded WANDB_API_KEY")
        if matched:
            hits.append((str(path.relative_to(root)), matched))

    if missing:
        print("Missing expected files:")
        for rel in missing:
            print(f"  {rel}")
    if hits:
        print("Publication audit matches:")
        for rel, matched in hits:
            print("  {}: {}".format(rel, ", ".join(matched)))
    else:
        print("Publication audit passed for selected files.")
    return 1 if missing or hits else 0

if __name__ == "__main__":
    raise SystemExit(main())
