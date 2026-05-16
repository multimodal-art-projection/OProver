# Data merge & retrieval database guide

## Overview

How to merge multiple JSONL training files and extract matching retrieval
entries from the retrieval database.

## Directory layout

```
verl/examples/data_preprocess/
├── lean4.py                 # Main preprocessing script (supports multi-file merge)
├── merge_retrieval_db.py    # Retrieval database merger
└── README_merge_data.md     # This document
```

## 1. Merge training data (JSONL → Parquet)

### Features

- Multiple JSONL files as input
- Optional shuffling (configurable)
- Merged into a single Parquet file
- All metadata preserved

### Usage

```bash
conda activate verl

# Defaults
cd ${OPROVER_VERL_ROOT}/examples/data_preprocess
python3 lean4.py

# Custom inputs
python3 lean4.py \
  --train_files \
    /path/to/file1.jsonl \
    /path/to/file2.jsonl \
    /path/to/file3.jsonl \
  --local_save_dir /path/to/output \
  --shuffle \
  --seed 42

# Without shuffling
python3 lean4.py --no_shuffle
```

### Arguments

| Argument | Description | Default |
|---|---|---|
| `--train_files` | Training JSONL paths (one or more) | see script |
| `--test_file` | Test JSONL path | see script |
| `--local_save_dir` | Output directory | see script |
| `--shuffle` | Shuffle data | True |
| `--no_shuffle` | Disable shuffling | - |
| `--seed` | Random seed | 42 |
| `--use_cot_prompt` | Use chain-of-thought prompt | True |
| `--no_cot_prompt` | Use simple prompt | - |

### Example output

```
============================================================
Lean4 Dataset Preprocessing
============================================================
Train files (2):
  1. ${OPROVER_DATA_ROOT}/.../remaining_data.jsonl
  2. ${OPROVER_DATA_ROOT}/.../merged_72B_lastround.jsonl
...
============================================================

Loading training data from 2 file(s)...
  Loading: ${OPROVER_DATA_ROOT}/.../remaining_data.jsonl
    Loaded 82,913 samples
  Loading: ${OPROVER_DATA_ROOT}/.../merged_72B_lastround.jsonl
    Loaded 25,857 samples

  Total loaded: 108,770 samples
  Shuffling data (seed=42)...
  Data shuffled

Processing 108,770 training examples...
Processed 108,770 training examples
Saved training data to .../train.parquet
```

## 2. Merge the retrieval database

### Features

- Extracts training IDs from a Parquet file
- Scans multiple retrieval-database JSONL files
- Fuzzy ID matching (handles multiple ID formats)
- Outputs a single merged retrieval JSONL

### Usage

```bash
conda activate verl

cd ${OPROVER_VERL_ROOT}/examples/data_preprocess
python3 merge_retrieval_db.py

python3 merge_retrieval_db.py \
  --parquet_file /path/to/train.parquet \
  --retrieval_dir /path/to/retrieval_db_dir \
  --output_file /path/to/merged_retrieval_db.jsonl
```

### Arguments

| Argument | Description | Default |
|---|---|---|
| `--parquet_file` | Training Parquet path | see script |
| `--retrieval_dir` | Retrieval DB directory (many JSONL) | `${OPROVER_DATA_ROOT}/statement_proof_retrieved` |
| `--output_file` | Output merged retrieval JSONL | see script |

### ID matching

The script handles two ID formats:

- **Parquet ID**: `262089_0`, `Goedel-Pset-1157086_0`
- **Retrieval DB ID**: `262089`, `Goedel-Pset-1157086`

Matching logic:
1. Strip the `_0` suffix from Parquet IDs.
2. Try both integer and string forms.
3. Look the result up in the retrieval database.

### Example output

```
============================================================
Retrieval Database Merger
============================================================
Parquet file:    .../train.parquet
Retrieval dir:   ${OPROVER_DATA_ROOT}/statement_proof_retrieved
Output file:     .../merged_retrieval_db.jsonl
============================================================

Loading IDs from .../train.parquet...
  Loaded 108,770 raw IDs
  Generated 217,540 search IDs (with variants)

Scanning retrieval database directory: ${OPROVER_DATA_ROOT}/statement_proof_retrieved
  Found 2017 JSONL files

Processing 2017 files...
[progress bar...]

Matched 101,603 unique IDs
Total 101,603 retrieval entries

Warning: 7,167 IDs not found in retrieval database
  Sample missing IDs: [...]

Writing to .../merged_retrieval_db.jsonl...
Saved 101,603 entries to .../merged_retrieval_db.jsonl

============================================================
Summary:
============================================================
Target IDs:        108,770
Matched IDs:       101,603
Missing IDs:       7,167
Retrieval entries: 101,603
Output file:       .../merged_retrieval_db.jsonl
File size:         2.80 GB
============================================================
```

## 3. End-to-end workflow

### Step 1: merge training data

```bash
conda activate verl
cd ${OPROVER_VERL_ROOT}/examples/data_preprocess

python3 lean4.py \
  --train_files \
    ${OPROVER_DATA_ROOT}/oprover/generated_data/statement_proof_retrieved/Goedel-Prover-V2-32B_results/remaining_data.jsonl \
    ${OPROVER_DATA_ROOT}/oprover/generated_data/filtered_proofs_with_lastround/merged_72B_lastround.jsonl \
  --local_save_dir ${OPROVER_DATA_ROOT}/rl_data/statement_proof_retrieved_32B_remaining_add_lastround_72B \
  --shuffle \
  --seed 42
```

Output: `train.parquet` (109 MB, 108,770 samples)

### Step 2: merge retrieval database

```bash
python3 merge_retrieval_db.py \
  --parquet_file ${OPROVER_DATA_ROOT}/rl_data/statement_proof_retrieved_32B_remaining_add_lastround_72B/train.parquet \
  --retrieval_dir ${OPROVER_DATA_ROOT}/statement_proof_retrieved \
  --output_file ${OPROVER_DATA_ROOT}/rl_data/statement_proof_retrieved_32B_remaining_add_lastround_72B/merged_retrieval_db.jsonl
```

Output: `merged_retrieval_db.jsonl` (2.8 GB, 101,603 entries)

### Step 3: update training config

```bash
TRAIN_DATA="${OPROVER_DATA_ROOT}/rl_data/statement_proof_retrieved_32B_remaining_add_lastround_72B/train.parquet"
RETRIEVAL_DB="${OPROVER_DATA_ROOT}/rl_data/statement_proof_retrieved_32B_remaining_add_lastround_72B/merged_retrieval_db.jsonl"
```

## 4. Data formats

### Training data (Parquet)

```python
{
    "data_source": "lean4_rl",
    "prompt": [{"role": "user", "content": "..."}],
    "ability": "theorem_proving",
    "formal_statement": "import Mathlib\n\ntheorem ...",
    "lean_code": "import Mathlib\n\ntheorem ...",
    "reward_model": {"style": "rule"},
    "extra_info": {
        "id": "262089_0",
        "split": "train",
        "index": 0,
        "original_statement": "theorem ...",
        "full_code": "...",
        "informal_statement": "..."
    }
}
```

### Retrieval database (JSONL)

```python
{
    "id": 262089,
    "lean_code": "import Mathlib\n\ntheorem ...",
    "dataset": "FineLeanCorpus",
    "rag": [
        "import Mathlib\n\ntheorem similar_1 ...",
        "import Mathlib\n\ntheorem similar_2 ...",
        # up to 10 similar theorems
    ]
}
```

## 5. FAQ

### Q1: Why are some IDs unmatched?

Possible reasons:
- The original data has no retrieval (e.g. 32B data sometimes lacks it).
- ID format mismatch.
- The retrieval database is incomplete.

This is expected; the script reports how many IDs were missing.

### Q2: How do I verify the data?

```bash
# Inspect Parquet
python3 -c "
import pandas as pd
df = pd.read_parquet('train.parquet')
print(f'Rows: {len(df):,}')
print(df.columns.tolist())
"

# Inspect retrieval DB
wc -l merged_retrieval_db.jsonl
head -1 merged_retrieval_db.jsonl | python3 -m json.tool
```

### Q3: Out of memory?

- The retrieval-merge script is already streaming.
- If you still hit issues, process in batches or add more RAM.

### Q4: How do I add more training data?

Pass more paths to `--train_files`:

```bash
python3 lean4.py --train_files file1.jsonl file2.jsonl file3.jsonl ...
```

## 6. Performance notes

| Operation | Input | Output | Time |
|---|---|---|---|
| Merge training data | 2 JSONL (108,770 samples) | 109 MB Parquet | ~2 min |
| Merge retrieval DB | 2017 JSONL (44 GB) | 2.8 GB JSONL | ~7 min |

Resources:

- CPU: moderate load
- Memory: < 4 GB
- Disk: enough space for the output files

## 7. Related files

- Training config: `verl/examples/grpo_trainer/prover_rl_new/round2_32b_gspo_415.sh`
- Data preprocessing: `verl/examples/data_preprocess/lean4.py`
- Retrieval merger: `verl/examples/data_preprocess/merge_retrieval_db.py`
