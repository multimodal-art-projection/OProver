#!/usr/bin/env python3
"""
Merge retrieval databases from multiple JSONL files and merge into a single file
"""

import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from collections import defaultdict


def load_ids_from_parquet(parquet_file):
    """Load all IDs from file ID"""
    print(f"Loading IDs from {parquet_file}...")
    df = pd.read_parquet(parquet_file)
    
    # Extract from within）
    # Note: ID may have suffix like _0, strip it to match retrieval data
    ids = set()
    raw_ids = set()
    
    for idx, row in df.iterrows():
        if 'extra_info' in row and 'id' in row['extra_info']:
            full_id = row['extra_info']['id']
            raw_ids.add(full_id)
            
            # Try stripping suffix
            if full_id.endswith('_0'):
                base_id = full_id[:-2]
                ids.add(base_id)
                
                # If pure numeric, also add integer form
                try:
                    ids.add(int(base_id))
                except ValueError:
                    pass
            else:
                ids.add(full_id)
    
    print(f"  ✓ Loaded {len(raw_ids):,} raw IDs")
    print(f"  ✓ Generated {len(ids):,} search IDs (with variants)")
    return ids, raw_ids


def load_retrieval_data_from_jsonl(jsonl_file, target_ids):
    """Load matching retrieval data from a single JSONL file"""
    matched_data = []
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            try:
                item = json.loads(line)
                item_id = item.get('id')
                
                # Check if ID is in target set with multiple format support）
                if item_id in target_ids:
                    matched_data.append(item)
                # Also try string form
                elif str(item_id) in target_ids:
                    matched_data.append(item)
            except json.JSONDecodeError as e:
                print(f"    ✗ JSON decode error in {jsonl_file}: {e}")
                continue
    
    return matched_data


def merge_retrieval_databases(retrieval_dir, target_ids, output_file):
    """
    Extract and merge matching data from retrieval database directory
    
    Args:
        retrieval_dir: Retrieval data directory (contains multiple lean_statement_part_*.jsonl files)）
        target_ids: Target ID set
        output_file: Output file path
    """
    print(f"\nScanning retrieval database directory: {retrieval_dir}")
    
    # Find all JSONL files
    jsonl_files = sorted(Path(retrieval_dir).glob("lean_statement_part_*.jsonl"))
    print(f"  Found {len(jsonl_files)} JSONL files")
    
    if len(jsonl_files) == 0:
        print(f"  ✗ No JSONL files found in {retrieval_dir}")
        return
    
    # Statistical info
    all_matched_data = []
    matched_ids = set()
    
    # Process files one by one
    print(f"\nProcessing {len(jsonl_files)} files...")
    for jsonl_file in tqdm(jsonl_files, desc="Processing files"):
        matched_data = load_retrieval_data_from_jsonl(jsonl_file, target_ids)
        
        if matched_data:
            all_matched_data.extend(matched_data)
            for item in matched_data:
                matched_ids.add(item.get('id'))
    
    print(f"\n✓ Matched {len(matched_ids):,} unique IDs")
    print(f"✓ Total {len(all_matched_data):,} retrieval entries")
    
    # Check for missing IDs ID
    missing_ids = target_ids - matched_ids
    if missing_ids:
        print(f"\n⚠ Warning: {len(missing_ids):,} IDs not found in retrieval database")
        print(f"  Sample missing IDs: {list(missing_ids)[:5]}")
    
    # Write to output file
    print(f"\nWriting to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in tqdm(all_matched_data, desc="Writing"):
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ Saved {len(all_matched_data):,} entries to {output_file}")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    print(f"Target IDs:        {len(target_ids):,}")
    print(f"Matched IDs:       {len(matched_ids):,}")
    print(f"Missing IDs:       {len(missing_ids):,}")
    print(f"Retrieval entries: {len(all_matched_data):,}")
    print(f"Output file:       {output_file}")
    print(f"File size:         {os.path.getsize(output_file) / (1024**2):.2f} MB")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Merge retrieval database from multiple JSONL files based on IDs in parquet file"
    )
    parser.add_argument(
        "--parquet_file",
        default="{OPROVER_DATA_ROOT}/rl_data/oprover-rl-merged-statements/train.parquet",
        help="Path to the parquet file containing training data with IDs"
    )
    parser.add_argument(
        "--retrieval_dir",
        default="{OPROVER_DATA_ROOT}/statement_proof_retrieved",
        help="Directory containing retrieval database JSONL files"
    )
    parser.add_argument(
        "--output_file",
        default="{OPROVER_DATA_ROOT}/rl_data/oprover-rl-merged-statements/merged_retrieval_db.jsonl",
        help="Output merged retrieval database file"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Retrieval Database Merger")
    print("=" * 60)
    print(f"Parquet file:    {_resolve_oprover_path(args.parquet_file)}")
    print(f"Retrieval dir:   {_resolve_oprover_path(args.retrieval_dir)}")
    print(f"Output file:     {_resolve_oprover_path(args.output_file)}")
    print("=" * 60)
    
    # Validate input files
    if not os.path.exists(_resolve_oprover_path(args.parquet_file)):
        print(f"✗ Error: Parquet file not found: {_resolve_oprover_path(args.parquet_file)}")
        return
    
    if not os.path.exists(_resolve_oprover_path(args.retrieval_dir)):
        print(f"✗ Error: Retrieval directory not found: {_resolve_oprover_path(args.retrieval_dir)}")
        return
    
    # Load target IDs ID
    target_ids, raw_ids = load_ids_from_parquet(_resolve_oprover_path(args.parquet_file))
    
    if not target_ids:
        print("✗ Error: No IDs found in parquet file")
        return
    
    # Merge retrieval data
    merge_retrieval_databases(_resolve_oprover_path(args.retrieval_dir), target_ids, _resolve_oprover_path(args.output_file))
    
    print("\n✓ Done!")


def _resolve_oprover_path(path: str) -> str:
    data_root = os.environ.get("OPROVER_DATA_ROOT", "data")
    return path.replace("{OPROVER_DATA_ROOT}", data_root)


if __name__ == "__main__":
    main()

