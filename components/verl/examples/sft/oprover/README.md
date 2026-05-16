# OProver SFT Examples

Supported files in this directory:

- `qwen3_chat_1205.py`: FSDP-style Qwen3 SFT config
- `qwen3_chat_1205_megatron.py`: Megatron backend SFT config
- `qwen3_megatron_32k.py`: 32K Megatron SFT config
- `run_sft.sh`, `run_sft_local.sh`, `run_sft_local_megatron.sh`: launch helpers
- `convert_cot_proof_to_sft.py` and `convert_cot_proof_to_sft.sh`: SFT data conversion helper

Use environment variables instead of editing absolute paths:

- `OPROVER_DATA_ROOT`
- `OPROVER_MODEL_ROOT`
- `OPROVER_OUTPUT_ROOT`
- `OPROVER_SFT_TRAIN_DATA`
- `OPROVER_SFT_VAL_DATA`
- `OPROVER_SFT_BASE_MODEL`
- `OPROVER_TOKENIZER_PATH`
- `OPROVER_SFT_OUTPUT_DIR`
- `OPROVER_REMOTE_MOUNT`

Historical SFT notes and internal monitoring scripts were moved to `../../../legacy/examples/sft/oprover/`.
