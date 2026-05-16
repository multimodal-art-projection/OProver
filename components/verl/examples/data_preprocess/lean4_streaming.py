#!/usr/bin/env python3
"""
Stream Lean4 JSONL files into parquet for RL training.

Unlike `lean4.py`, this script avoids loading the full training set into memory,
which is important for large retrieved-RAG directories with 200k+ samples.
"""

import argparse
import glob
import json
import os
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


SCHEMA = pa.schema(
    [
        pa.field("data_source", pa.string()),
        pa.field(
            "prompt",
            pa.list_(
                pa.struct(
                    [
                        pa.field("content", pa.string()),
                        pa.field("role", pa.string()),
                    ]
                )
            ),
        ),
        pa.field("ability", pa.string()),
        pa.field("rag", pa.list_(pa.string())),
        pa.field("formal_statement", pa.string()),
        pa.field("lean_code", pa.string()),
        pa.field("reward_model", pa.struct([pa.field("style", pa.string())])),
        pa.field(
            "extra_info",
            pa.struct(
                [
                    pa.field("split", pa.string()),
                    pa.field("index", pa.int64()),
                    pa.field("id", pa.string()),
                    pa.field("original_statement", pa.string()),
                    pa.field("full_code", pa.string()),
                    pa.field("informal_statement", pa.string()),
                ]
            ),
        ),
    ]
)


def extract_import_statements(lean_code):
    if not lean_code:
        return []

    imports = []
    for line in lean_code.strip().split("\n"):
        stripped = line.strip()
        if stripped.startswith("import "):
            imports.append(stripped)
    return imports


def extract_theorem_statement(lean_code):
    if not lean_code:
        return ""

    lines = lean_code.strip().split("\n")
    code_lines = [line for line in lines if not line.strip().startswith("import")]
    code = "\n".join(code_lines).strip()
    if ":=" in code:
        return code.split(":=")[0].strip()
    return code


def create_prompt_with_cot(statement):
    return f"""Complete the following Lean 4 code:

```lean4
{statement}
```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."""


def create_simple_prompt(statement):
    return f"""Complete the following Lean 4 proof:

```lean4
{statement}
```

Please provide the complete proof."""


def expand_train_files(paths):
    expanded = []
    for path in paths:
        if os.path.isdir(path):
            jsonl_files = sorted(glob.glob(os.path.join(path, "*.jsonl")))
            expanded.extend(jsonl_files)
        else:
            expanded.append(path)
    return expanded


def process_item(item, split, idx, use_cot_prompt):
    item_id = item.get("id", f"{split}_{idx}")
    lean_code = item.get("lean_code") or item.get("formal_statement") or item.get("code", "")
    statement = item.get("statement") or extract_theorem_statement(lean_code)

    if not statement:
        return None

    imports = extract_import_statements(lean_code)
    rag_content = item.get("rag", [])

    if not rag_content and "top_similar_documents" in item and isinstance(item["top_similar_documents"], list):
        rag_content = []
        for doc_item in item["top_similar_documents"]:
            if len(rag_content) >= 2:
                break
            if "document" in doc_item and "formal_proof" in doc_item["document"]:
                rag_content.append(doc_item["document"]["formal_proof"])

    if imports:
        import_block = "\n".join(imports) + "\n\n"
    else:
        import_block = "import Mathlib\nimport Aesop\n\n"

    full_formal_statement = import_block + statement + " := by sorry"
    prompt_content = create_prompt_with_cot(statement) if use_cot_prompt else create_simple_prompt(statement)

    return {
        "data_source": "lean4_rl",
        "prompt": [{"role": "user", "content": prompt_content}],
        "ability": "theorem_proving",
        "rag": rag_content,
        "formal_statement": full_formal_statement,
        "lean_code": full_formal_statement,
        "reward_model": {"style": "rule"},
        "extra_info": {
            "split": split,
            "index": idx,
            "id": str(item_id),
            "original_statement": statement,
            "full_code": lean_code,
            "informal_statement": item.get("informal_statement", "") or "",
        },
    }


def write_pylist_batch(batch, writer, output_path):
    if not batch:
        return writer

    table = pa.Table.from_pylist(batch, schema=SCHEMA)
    if writer is None:
        writer = pq.ParquetWriter(
            where=output_path,
            schema=SCHEMA,
            compression="zstd",
        )
    writer.write_table(table)
    return writer


def stream_train_to_parquet(train_files, output_path, use_cot_prompt, batch_size, shuffle_files, seed):
    file_list = list(train_files)
    if shuffle_files:
        random.Random(seed).shuffle(file_list)

    writer = None
    batch = []
    total_seen = 0
    total_written = 0
    skipped = 0

    for file_path in file_list:
        print(f"Loading: {file_path}")
        if not os.path.exists(file_path):
            print("  File not found, skipping")
            continue

        file_rows = 0
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                total_seen += 1
                item = json.loads(line)
                row = process_item(item, split="train", idx=total_seen - 1, use_cot_prompt=use_cot_prompt)
                if row is None:
                    skipped += 1
                    continue
                batch.append(row)
                file_rows += 1
                total_written += 1

                if len(batch) >= batch_size:
                    writer = write_pylist_batch(batch, writer, output_path)
                    batch = []

        print(f"  Wrote {file_rows:,} rows from file")

    if batch:
        writer = write_pylist_batch(batch, writer, output_path)
        batch = []

    if writer is not None:
        writer.close()

    print(f"Train rows seen:    {total_seen:,}")
    print(f"Train rows written: {total_written:,}")
    print(f"Train rows skipped: {skipped:,}")


def jsonl_to_parquet(input_file, output_path, split, use_cot_prompt, batch_size):
    writer = None
    batch = []
    total_written = 0
    skipped = 0

    with open(input_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            row = process_item(item, split=split, idx=idx, use_cot_prompt=use_cot_prompt)
            if row is None:
                skipped += 1
                continue
            batch.append(row)
            total_written += 1
            if len(batch) >= batch_size:
                writer = write_pylist_batch(batch, writer, output_path)
                batch = []

    if batch:
        writer = write_pylist_batch(batch, writer, output_path)

    if writer is not None:
        writer.close()

    print(f"{split.capitalize()} rows written: {total_written:,}")
    print(f"{split.capitalize()} rows skipped: {skipped:,}")


def main():
    parser = argparse.ArgumentParser(description="Stream Lean4 dataset to parquet for RL training")
    parser.add_argument(
        "--train_files",
        nargs="+",
        required=True,
        help="Training jsonl file(s) or directory/directories containing jsonl files",
    )
    parser.add_argument(
        "--test_file",
        default="{OPROVER_DATA_ROOT}/minif2f_test/lean_statement_part_00.jsonl",
        help="Optional test jsonl file",
    )
    parser.add_argument(
        "--local_save_dir",
        required=True,
        help="Directory to save train.parquet/test.parquet",
    )
    parser.add_argument("--batch_size", type=int, default=2000, help="Rows per parquet write batch")
    parser.add_argument(
        "--use_cot_prompt",
        action="store_true",
        default=True,
        help="Use chain-of-thought prompt format",
    )
    parser.add_argument(
        "--no_cot_prompt",
        action="store_false",
        dest="use_cot_prompt",
        help="Use simple prompt format",
    )
    parser.add_argument(
        "--shuffle_files",
        action="store_true",
        default=False,
        help="Shuffle file order only; full-sample shuffle is omitted to stay memory-safe",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_files = expand_train_files(args.train_files)
    os.makedirs(args.local_save_dir, exist_ok=True)

    train_output = os.path.join(args.local_save_dir, "train.parquet")
    test_output = os.path.join(args.local_save_dir, "test.parquet")

    print("=" * 60)
    print("Lean4 Streaming Dataset Preprocessing")
    print("=" * 60)
    print(f"Train files:    {len(train_files)}")
    print(f"Output dir:     {args.local_save_dir}")
    print(f"Train parquet:  {train_output}")
    print(f"Test parquet:   {test_output}")
    print(f"Batch size:     {args.batch_size}")
    print(f"Use CoT prompt: {args.use_cot_prompt}")
    print("=" * 60)

    stream_train_to_parquet(
        train_files=train_files,
        output_path=train_output,
        use_cot_prompt=args.use_cot_prompt,
        batch_size=args.batch_size,
        shuffle_files=args.shuffle_files,
        seed=args.seed,
    )
    print(f"Saved training data to {train_output}")

    if args.test_file and os.path.exists(args.test_file):
        jsonl_to_parquet(
            input_file=args.test_file,
            output_path=test_output,
            split="test",
            use_cot_prompt=args.use_cot_prompt,
            batch_size=args.batch_size,
        )
        print(f"Saved test data to {test_output}")
    else:
        print(f"Warning: Test file not found: {args.test_file}")


def _resolve_oprover_path(path: str) -> str:
    data_root = os.environ.get("OPROVER_DATA_ROOT", "data")
    return path.replace("{OPROVER_DATA_ROOT}", data_root)


if __name__ == "__main__":
    main()
