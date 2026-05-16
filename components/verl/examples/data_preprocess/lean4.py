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
"""
Preprocess Lean 4 dataset to parquet format for RL training.
"""

import argparse
import json
import os
import glob
import random
from pathlib import Path

import datasets
from tqdm import tqdm

from verl.utils.hdfs_io import copy, makedirs


def load_jsonl(file_path):
    """Load data from JSONL file"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def load_multiple_jsonl(file_paths, shuffle=True, seed=42):
    """Load and merge data from multiple JSONL files with optional shuffling"""
    all_data = []
    
    for file_path in file_paths:
        print(f"  Loading: {file_path}")
        if not os.path.exists(file_path):
            print(f"    ✗ File not found, skipping")
            continue
        
        try:
            data = load_jsonl(file_path)
            print(f"    ✓ Loaded {len(data):,} samples")
            all_data.extend(data)
        except Exception as e:
            print(f"    ✗ Error loading file: {e}")
    
    print(f"\n  Total loaded: {len(all_data):,} samples")
    
    # Shuffle if requested
    if shuffle and len(all_data) > 0:
        print(f"  🔀 Shuffling data (seed={seed})...")
        random.seed(seed)
        random.shuffle(all_data)
        print(f"  ✓ Data shuffled")
    
    return all_data


def extract_import_statements(lean_code):
    """
    from Lean code extract import statements
    """
    if not lean_code:
        return []
    
    imports = []
    lines = lean_code.strip().split('\n')
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('import '):
            imports.append(stripped)
    
    return imports


def extract_theorem_statement(lean_code):
    """
    Extract the theorem statement header from full Lean code (without proof)
    For example: "theorem example (n : ℕ) : n + 0 = n := by ..."
    -> "theorem example (n : ℕ) : n + 0 = n"
    
    Note: this function only extracts the theorem statement itself, excluding import statements
    """
    if not lean_code:
        return ""
    
    # # Remove import statements
    lines = lean_code.strip().split('\n')
    code_lines = [line for line in lines if not line.strip().startswith('import')]
    code = '\n'.join(code_lines).strip()
    
    # # Extract theorem statement (before :=)
    if ':=' in code:
        statement = code.split(':=')[0].strip()
        return statement
    else:
        # # If no := found, may be incomplete statement, return directly
        return code


def create_prompt_with_cot(statement):
    """
    Build chain-of-thought prompt based on theorem statement
    """
    prompt = f"""Complete the following Lean 4 code:

```lean4
{statement}
```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."""
    
    return prompt


def create_simple_prompt(statement):
    """
    Build simple prompt based on theorem statement
    """
    prompt = f"""Complete the following Lean 4 proof:

```lean4
{statement}
```

Please provide the complete proof."""
    
    return prompt


def process_lean4_data(data_list, split, use_cot_prompt=True):
    """
    Process Lean 4 data and convert to VERL training format
    
    Input data format (example):
    {
        "id": "xxx",
        "lean_code": "theorem example (n : ℕ) : n + 0 = n := by ...",
        "statement": "theorem example (n : ℕ) : n + 0 = n",  # "statement": "theorem example (n : ℕ) : n + 0 = n",  # optional
        "proof": "by ...",  # "proof": "by ...",  # optional
        "informal_statement": "...",  # "informal_statement": "...",  # optional
        ...
    }
    
    Output format:
    {
        "data_source": "lean4_rl",
        "prompt": [{"role": "user", "content": "..."}],
        "ability": "theorem_proving",
        "lean_code": "theorem example (n : ℕ) : n + 0 = n",  # "lean_code": "theorem example (n : ℕ) : n + 0 = n",  # theorem statement header (for verifier)
        "formal_statement": "theorem example (n : ℕ) : n + 0 = n",  # "formal_statement": "theorem example (n : ℕ) : n + 0 = n",  # formal statement (primary field)
        "reward_model": {"style": "rule", "ground_truth": "..."},
        "extra_info": {...}
    }
    """
    processed_data = []
    
    for idx, item in enumerate(tqdm(data_list, desc=f"Processing {split}")):
        # # Extract fields
        item_id = item.get('id', f'{split}_{idx}')
        
        # # Try to get lean code and statement
        lean_code = item.get('lean_code') or item.get('formal_statement') or item.get('code', '')
        statement = item.get('statement') or extract_theorem_statement(lean_code)
        
        if not statement:
            print(f"Warning: Skipping item {item_id} - no valid statement found")
            continue
        
        # # Extract import statements
        imports = extract_import_statements(lean_code)
        
        # # Try to get RAG content
        rag_content = item.get('rag', [])
        
        # # If no rag field, try to extract from retrieval results (top_similar_documents)
        if not rag_content:
            if 'top_similar_documents' in item and isinstance(item['top_similar_documents'], list):
                for doc_item in item['top_similar_documents']:
                    if len(rag_content) >= 2:
                        break
                    if 'document' in doc_item and 'formal_proof' in doc_item['document']:
                        rag_content.append(doc_item['document']['formal_proof'])
        
        # # Build the full formal_statement (including import statements, for RAG matching)
        # # Format: import statements + theorem statement + := by sorry
        if imports:
            # # Has import statements
            import_block = '\n'.join(imports) + '\n\n'
            full_formal_statement = import_block + statement + " := by sorry"
        else:
            # # No import statements, add default imports (matching retrieval library format)
            import_block = "import Mathlib\nimport Aesop\n\n"
            full_formal_statement = import_block + statement + " := by sorry"
        
        # # Create prompt (without import statements, only theorem statement)
        if use_cot_prompt:
            prompt_content = create_prompt_with_cot(statement)
        else:
            prompt_content = create_simple_prompt(statement)
        
        # # Build record
        data = {
            "data_source": "lean4_rl",
            "prompt": [
                {
                    "role": "user",
                    "content": prompt_content,
                }
            ],
            "ability": "theorem_proving",
            "rag": rag_content,  # "rag": rag_content,  # keep RAG content in output
            # formal_statement: # formal_statement: full formal statement (including imports, for RAG matching and verifier)
            "formal_statement": full_formal_statement,
            # lean_code: # lean_code: backward compat (points to formal_statement)
            "lean_code": full_formal_statement,
            "reward_model": {
                "style": "rule",
                "ground_truth": full_formal_statement,
            },
            "extra_info": {
                "split": split,
                "index": idx,
                "id": item_id,
                "original_statement": statement,
                "full_code": lean_code,  # "full_code": lean_code,  # keep full code for reference
                "informal_statement": item.get('informal_statement', ''),
            },
        }
        
        processed_data.append(data)
    
    return processed_data


def _resolve_oprover_path(path: str) -> str:
    data_root = os.environ.get("OPROVER_DATA_ROOT", "data")
    return path.replace("{OPROVER_DATA_ROOT}", data_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Lean4 dataset for RL training")
    parser.add_argument(
        "--train_files", 
        nargs='+',
        default=[
            "{OPROVER_DATA_ROOT}/oprover/generated_data/statement_proof_retrieved/Goedel-Prover-V2-32B_results/remaining_data.jsonl",
            "{OPROVER_DATA_ROOT}/oprover/generated_data/filtered_proofs_with_lastround/merged_72B_lastround.jsonl"
        ],
        help="Path(s) to training data JSONL file(s) - can specify multiple files"
    )
    parser.add_argument(
        "--test_file", 
        default="{OPROVER_DATA_ROOT}/minif2f_test/lean_statement_part_00.jsonl",
        help="Path to test data JSONL file"
    )
    parser.add_argument(
        "--local_save_dir", 
        default="{OPROVER_DATA_ROOT}/rl_data/statement_proof_retrieved_32B_remaining_add_lastround_72B",
        help="Directory to save preprocessed parquet files"
    )
    parser.add_argument(
        "--hdfs_dir", 
        default=None,
        help="Optional HDFS directory to copy the data"
    )
    parser.add_argument(
        "--use_cot_prompt",
        action="store_true",
        default=True,
        help="Use chain-of-thought prompt format"
    )
    parser.add_argument(
        "--no_cot_prompt",
        action="store_false",
        dest="use_cot_prompt",
        help="Use simple prompt format"
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        default=True,
        help="Shuffle training data before processing"
    )
    parser.add_argument(
        "--no_shuffle",
        action="store_false",
        dest="shuffle",
        help="Do not shuffle training data"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling (default: 42)"
    )
    
    args = parser.parse_args()

    # Expand directories in train_files
    expanded_train_files = []
    for path in args.train_files:
        if os.path.isdir(path):
            print(f"Expanding directory: {path}")
            jsonl_files = sorted(glob.glob(os.path.join(path, "*.jsonl")))
            print(f"  Found {len(jsonl_files)} JSONL files")
            expanded_train_files.extend(jsonl_files)
        else:
            expanded_train_files.append(path)
    args.train_files = expanded_train_files
    
    # Create output directory
    os.makedirs(args.local_save_dir, exist_ok=True)
    
    print("=" * 60)
    print("Lean4 Dataset Preprocessing")
    print("=" * 60)
    print(f"Train files ({len(args.train_files)}):")
    for i, f in enumerate(args.train_files, 1):
        print(f"  {i}. {f}")
    print(f"Test file: {args.test_file}")
    print(f"Output directory: {args.local_save_dir}")
    print(f"Use CoT prompt: {args.use_cot_prompt}")
    print(f"Shuffle: {args.shuffle}")
    if args.shuffle:
        print(f"Random seed: {args.seed}")
    print("=" * 60)
    
    # Load and process training data from multiple files
    print(f"\nLoading training data from {len(args.train_files)} file(s)...")
    train_data = load_multiple_jsonl(
        args.train_files, 
        shuffle=args.shuffle, 
        seed=args.seed
    )
    
    if len(train_data) > 0:
        print(f"\nProcessing {len(train_data):,} training examples...")
        train_processed = process_lean4_data(
            train_data, 
            split="train", 
            use_cot_prompt=args.use_cot_prompt
        )
        print(f"✓ Processed {len(train_processed):,} training examples")
        
        # Convert to HuggingFace dataset and save
        train_dataset = datasets.Dataset.from_list(train_processed)
        train_output = os.path.join(args.local_save_dir, "train.parquet")
        train_dataset.to_parquet(train_output)
        print(f"✓ Saved training data to {train_output}")
    else:
        print(f"✗ Warning: No training data loaded")
    
    # Load and process test data
    if os.path.exists(args.test_file):
        print(f"\nLoading test data from {args.test_file}...")
        test_data = load_jsonl(args.test_file)
        print(f"Loaded {len(test_data)} test examples")
        
        test_processed = process_lean4_data(
            test_data, 
            split="test", 
            use_cot_prompt=args.use_cot_prompt
        )
        print(f"Processed {len(test_processed)} test examples")
        
        # Convert to HuggingFace dataset and save
        test_dataset = datasets.Dataset.from_list(test_processed)
        test_output = os.path.join(args.local_save_dir, "test.parquet")
        test_dataset.to_parquet(test_output)
        print(f"✓ Saved test data to {test_output}")
    else:
        print(f"Warning: Test file not found: {args.test_file}")
    
    # Copy to HDFS if specified
    if args.hdfs_dir is not None:
        print(f"\nCopying data to HDFS: {args.hdfs_dir}")
        makedirs(args.hdfs_dir)
        copy(src=args.local_save_dir, dst=args.hdfs_dir)
        print("✓ HDFS copy complete")
    
    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)
    print(f"\nYou can now use these files for training:")
    print(f"  Train: {os.path.join(args.local_save_dir, 'train.parquet')}")
    print(f"  Test:  {os.path.join(args.local_save_dir, 'test.parquet')}")
    print(f"\nExample usage in training script:")
    print(f"  data.train_files={os.path.join(args.local_save_dir, 'train.parquet')} \\")
    print(f"  data.val_files={os.path.join(args.local_save_dir, 'test.parquet')} \\")
    print(f"  data.reward_fn_key=data_source \\")

