#!/usr/bin/env python3

"""
Embed lean_code using vLLM
Batch process all jsonl files in a directory
"""

# ============================================================
# Option 1: Fully disable Torch Compile (must set before importing vLLM)
# ============================================================
import os
import argparse
from pathlib import Path
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['VLLM_TORCH_COMPILE_LEVEL'] = '0'

# Additional stability config (optional but recommended）
os.environ['VLLM_ATTENTION_BACKEND'] = 'FLASH_ATTN'  # using Flash Attention
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'  # memory optimization

print("✅ Torch Compile Disabled (Eager mode）")
print("  - Benefits: max stability + fast startup + no concurrent compile conflicts")
print("  - VRAM saved: ~600 MB (no compile overhead）")
print()
# ============================================================

import json
import glob
import torch
import numpy as np
from vllm import LLM
from tqdm import tqdm
import threading
from queue import Queue
from typing import Optional, Dict, Any

def get_detailed_instruct(task_description: str, query: str) -> str:
    """Add task instruction to query"""
    return f'Instruct: {task_description}\nQuery:{query}'

def read_jsonl(file_path: str):
    """Read jsonl file"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"Warning: Failed to decode JSON line in {file_path}")
    return data

def async_writer_worker(
    write_queue: Queue,
    output_file: str,
    progress_dict: Dict[str, Any]
):
    """
    Async writer worker thread
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as outf:
        while True:
            item = write_queue.get()
            
            # Receive None as end signal
            if item is None:
                write_queue.task_done()
                break
            
            try:
                # Write data
                outf.write(json.dumps(item, ensure_ascii=False) + '\n')
                # batch flush logic could be added here for performance, 
                # but per-line flush ensures data safety. 
                # Removed per-line flush for speed, relies on OS buffering or manual periodic flush if needed.
                
                # Update stats
                progress_dict['written_count'] += 1
                
            except Exception as e:
                progress_dict['errors'].append(f"Write error: {str(e)}")
            finally:
                write_queue.task_done()

def process_single_file(
    model: LLM,
    input_file: str,
    output_file: str,
    batch_size: int,
    task_description: Optional[str],
    queue_size: int
):
    """
    Process single file
    """
    if os.path.exists(output_file):
        print(f"Output file exists, skipping: {output_file}")
        return

    print(f"Reading input file: {input_file}")
    data = read_jsonl(input_file)
    if not data:
        print(f"File is empty or failed to read: {input_file}")
        return
        
    print(f"Total {len(data)} records read")
    
    # Extract lean_code and original data
    target_texts = []
    original_data = []
    
    for item in data:
        # Changed to extract lean_code
        text = item.get('lean_code', '')
        if not text:
            # Fallback to formal_statement, or leave empty
            text = item.get('formal_statement', '')
            if not text:
                print(f"WARN: record missing 'lean_code' and 'formal_statement' fields: {item.get('id', 'unknown')}")
        
        target_texts.append(text)
        original_data.append(item)

    # Async write queue
    write_queue = Queue(maxsize=queue_size)
    progress_dict = {
        'written_count': 0,
        'errors': []
    }
    
    # Start writer thread
    writer_thread = threading.Thread(
        target=async_writer_worker,
        args=(write_queue, output_file, progress_dict),
        daemon=True
    )
    writer_thread.start()
    
    try:
        # Batch process
        for i in tqdm(range(0, len(target_texts), batch_size), desc=f"inferring {os.path.basename(input_file)}"):
            batch_texts_raw = target_texts[i:i + batch_size]
            batch_data = original_data[i:i + batch_size]
            
            # If instruction needed
            if task_description:
                batch_texts = [get_detailed_instruct(task_description, text) for text in batch_texts_raw]
            else:
                batch_texts = batch_texts_raw
            
            # Inference
            # But ideally we filter them out? For now keeping logic simple.
            outputs = model.embed(batch_texts)
            
            # Extract embeddings
            for j, output in enumerate(outputs):
                embedding = output.outputs.embedding
                
                # Convert embedding to list
                if isinstance(embedding, torch.Tensor):
                    embedding_list = embedding.cpu().tolist()
                elif isinstance(embedding, np.ndarray):
                    embedding_list = embedding.tolist()
                elif isinstance(embedding, list):
                    embedding_list = embedding
                else:
                    embedding_list = list(embedding)
                
                # Build output data
                output_item = batch_data[j].copy()
                output_item['embedding'] = embedding_list
                
                write_queue.put(output_item)
        
        # Finish writing
        write_queue.put(None)
        write_queue.join()
        writer_thread.join(timeout=30)
        
        if progress_dict['errors']:
            print(f"Error processing file {input_file}: {progress_dict['errors']}")

    except Exception as e:
        print(f"Exception while processing {input_file}: {str(e)}")
        # Cleanup attempt
        write_queue.put(None)
        writer_thread.join(timeout=5)
        raise e

def embed_directory(
    input_dir: str,
    output_dir: str,
    model_name: str,
    batch_size: int = 1000,
    task_description: Optional[str] = None,
    tensor_parallel_size: int = 8,
    gpu_memory_utilization: float = 0.9,
    queue_size: int = 1000
):
    """
    Run embedding on all jsonl files in a directory
    """
    # Get all jsonl files
    files = sorted(glob.glob(os.path.join(input_dir, "*.jsonl")))
    print(f"Found {len(files)} files in {input_dir}")
    
    if not files:
        return

    # Initialize model (only init once)
    print(f"Init model: {model_name}")
    model = LLM(
        model=model_name,
        task="embed",
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True 
    )
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Filter already processed
    files_to_process = []
    skipped_count = 0
    for input_file in files:
        file_name = os.path.basename(input_file)
        output_file = os.path.join(output_dir, file_name)
        
        if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
            skipped_count += 1
            print(f"Skip existing files: {output_file}")
            continue
        
        files_to_process.append(input_file)
    
    print(f"Out of {len(files)} files, skip {skipped_count}, processing remaining {len(files_to_process)} file(s)")
    
    if not files_to_process:
        print("All files already processed, nothing to do")
        return
    
    # Iterate and process each file
    for input_file in tqdm(files_to_process, desc="Total progress"):
        file_name = os.path.basename(input_file)
        output_file = os.path.join(output_dir, file_name)
        
        process_single_file(
            model=model,
            input_file=input_file,
            output_file=output_file,
            batch_size=batch_size,
            task_description=task_description,
            queue_size=queue_size
        )

if __name__ == "__main__":
    oprover_root = Path(os.environ.get("OPROVER_ROOT", Path(__file__).resolve().parents[2])).resolve()
    oprover_data_root = Path(os.environ.get("OPROVER_DATA_ROOT", oprover_root / "data")).resolve()
    oprover_model_root = Path(os.environ.get("OPROVER_MODEL_ROOT", oprover_root / "models")).resolve()

    parser = argparse.ArgumentParser(description="Embed lean code using vLLM")
    parser.add_argument("--input_dir", type=str, default=str(oprover_data_root / "rag_queries"), help="Input directory containing jsonl files")
    parser.add_argument("--output_dir", type=str, default=str(oprover_data_root / "rag_queries_embeddings"), help="Output directory for embeddings")
    parser.add_argument("--model_path", type=str, default=str(oprover_model_root / "Qwen3-Embedding-8B"), help="Path to the embedding model")
    
    args = parser.parse_args()

    # Auto-detect GPU count
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    else:
        num_gpus = torch.cuda.device_count()
    
    print(f"Auto-detected {num_gpus} GPUs. Setting tensor_parallel_size={num_gpus}")

    embed_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_name=args.model_path,
        batch_size=10000,
        task_description=None,  # Embedding lean_code needs no specific instruction unless for asymmetric retrieval
        tensor_parallel_size=num_gpus,
        gpu_memory_utilization=0.9,
        queue_size=10000
    )
