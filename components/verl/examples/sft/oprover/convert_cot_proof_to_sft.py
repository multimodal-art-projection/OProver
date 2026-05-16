#!/usr/bin/env python3
"""
Convert unified CoT proof data to SFT training format

Overview：
1. Read unified-format JSONL files (with prompt and cot_proof) cot_proof）
2. Use prompt as question, cot_proof as answer answer
3. Convert and save as SFT parquet file

Data format：
- question: JSONL field in the JSONL input file
- answer: JSONL field in JSONL (already unified format)）
"""

import json
import os
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def convert_to_sft(input_file: Path, output_file: Path):
    """
    Convert unified JSONL file to SFT format
    
    Args:
        input_file: Input JSONL file path (with prompt and cot_proof) cot_proof）
        output_file: Output parquet file path
    """
    print(f"Processing: {input_file}")
    print(f"Output: {output_file}")
    
    sft_data = []
    total = 0
    skipped = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Converting"):
            line = line.strip()
            if not line:
                continue
            
            total += 1
            
            try:
                record = json.loads(line)
                
                # Get prompt and cot_proof cot_proof
                prompt = record.get('prompt', '')
                cot_proof = record.get('cot_proof', '')
                
                # Validate required fields
                if not prompt:
                    if total <= 5:
                        print(f"Warning: No prompt found for line {total}")
                    skipped += 1
                    continue
                
                if not cot_proof:
                    if total <= 5:
                        print(f"Warning: No cot_proof found for line {total}")
                    skipped += 1
                    continue
                
                # Create SFT format entry
                sft_entry = {
                    "extra_info": {
                        "question": prompt,
                        "answer": cot_proof
                    }
                }
                
                # Optionally include ID for tracking
                if 'id' in record:
                    sft_entry['id'] = record['id']
                elif 'uuid' in record:
                    sft_entry['id'] = record['uuid']
                
                sft_data.append(sft_entry)
                
            except json.JSONDecodeError as e:
                if total <= 5:
                    print(f"Warning: Skipping line {total}: {e}")
                skipped += 1
                continue
            except Exception as e:
                if total <= 5:
                    print(f"Error processing line {total}: {e}")
                skipped += 1
                continue
    
    # Save as parquet parquet
    if sft_data:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df = pd.DataFrame(sft_data)
        df.to_parquet(output_file, engine='pyarrow', index=False)
        print(f"\n{'='*80}")
        print(f"Conversion complete!")
        print(f"{'='*80}")
        print(f"Total records: {total:,}")
        print(f"Converted: {len(sft_data):,}")
        print(f"Skipped: {skipped:,}")
        print(f"\nOutput saved to: {output_file}")
        
        # Show sample
        if len(sft_data) > 0:
            print(f"\n{'='*80}")
            print("Sample Data Preview:")
            print('='*80)
            sample = sft_data[0]
            extra_info = sample['extra_info']
            print(f"\nQuestion (first 300 chars):")
            print(f"  {extra_info['question'][:300]}...")
            print(f"\nAnswer (first 500 chars):")
            print(f"  {extra_info['answer'][:500]}...")
    else:
        print(f"\nError: No data to save!")


def convert_multiple_files(input_files: list, output_file: Path):
    """
    Merge multiple JSONL files into a single SFT parquet
    
    Args:
        input_files: List of input JSONL file paths
        output_file: Output parquet file path
    """
    print(f"Processing {len(input_files)} files")
    print(f"Output: {output_file}")
    
    all_sft_data = []
    total_all = 0
    skipped_all = 0
    
    for input_file in input_files:
        print(f"\n{'='*80}")
        print(f"Processing: {input_file}")
        print('='*80)
        
        sft_data = []
        total = 0
        skipped = 0
        
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc=f"Converting {Path(input_file).name}"):
                line = line.strip()
                if not line:
                    continue
                
                total += 1
                total_all += 1
                
                try:
                    record = json.loads(line)
                    
                    # Get prompt and cot_proof cot_proof
                    prompt = record.get('prompt', '')
                    cot_proof = record.get('cot_proof', '')
                    
                    # Validate required fields
                    if not prompt:
                        if total <= 5:
                            print(f"Warning: No prompt found for line {total}")
                        skipped += 1
                        skipped_all += 1
                        continue
                    
                    if not cot_proof:
                        if total <= 5:
                            print(f"Warning: No cot_proof found for line {total}")
                        skipped += 1
                        skipped_all += 1
                        continue
                    
                    # Create SFT format entry
                    sft_entry = {
                        "extra_info": {
                            "question": prompt,
                            "answer": cot_proof
                        }
                    }
                    
                    # Optionally include ID for tracking
                    if 'id' in record:
                        sft_entry['id'] = record['id']
                    elif 'uuid' in record:
                        sft_entry['id'] = record['uuid']
                    
                    sft_data.append(sft_entry)
                    
                except json.JSONDecodeError as e:
                    if total <= 5:
                        print(f"Warning: Skipping line {total}: {e}")
                    skipped += 1
                    skipped_all += 1
                    continue
                except Exception as e:
                    if total <= 5:
                        print(f"Error processing line {total}: {e}")
                    skipped += 1
                    skipped_all += 1
                    continue
        
        print(f"  Processed: {len(sft_data):,} samples")
        all_sft_data.extend(sft_data)
    
    # Save as parquet parquet
    if all_sft_data:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df = pd.DataFrame(all_sft_data)
        df.to_parquet(output_file, engine='pyarrow', index=False)
        print(f"\n{'='*80}")
        print(f"Conversion complete!")
        print(f"{'='*80}")
        print(f"Total records: {total_all:,}")
        print(f"Converted: {len(all_sft_data):,}")
        print(f"Skipped: {skipped_all:,}")
        print(f"\nOutput saved to: {output_file}")
        
        # Show sample
        if len(all_sft_data) > 0:
            print(f"\n{'='*80}")
            print("Sample Data Preview:")
            print('='*80)
            sample = all_sft_data[0]
            extra_info = sample['extra_info']
            print(f"\nQuestion (first 300 chars):")
            print(f"  {extra_info['question'][:300]}...")
            print(f"\nAnswer (first 500 chars):")
            print(f"  {extra_info['answer'][:500]}...")
    else:
        print(f"\nError: No data to save!")


def main():
    parser = argparse.ArgumentParser(
        description="Convert unified CoT proof data to SFT format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert single file
  python convert_cot_proof_to_sft.py input.jsonl -o output.parquet
  
  # Convert and merge multiple files into parquet）
  python convert_cot_proof_to_sft.py file1.jsonl file2.jsonl -o output.parquet
        """
    )
    parser.add_argument(
        'input_files',
        nargs='+',
        type=str,
        help='Input JSONL file(s) (can specify multiple files to merge)'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Output parquet file path'
    )
    
    args = parser.parse_args()
    
    input_files = [Path(f) for f in args.input_files]
    output_file = Path(args.output)
    
    # Verify input files exist
    for input_file in input_files:
        if not input_file.exists():
            print(f"Error: Input file not found: {input_file}")
            return
    
    # If only one file, use single-file conversion
    if len(input_files) == 1:
        convert_to_sft(input_files[0], output_file)
    else:
        # Multiple files: merge and convert
        convert_multiple_files(input_files, output_file)

if __name__ == "__main__":
    main()

