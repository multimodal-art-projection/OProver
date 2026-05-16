#!/usr/bin/env python3

"""
Vector similarity retrieval: dual-layer parallel ultra-fast version (Dual-Layer Parallelism)
1. Layer 1 (Thread): Parallel process multiple Query files (I/O & FAISS scheduling)
2. Layer 2 (Process): Parallel JSON parsing (CPU-intensive work)
3. Shared resources: single FAISS index + unified worker process pool
"""

import json
import numpy as np
from tqdm import tqdm
from typing import List, Dict
import faiss
import os
import glob
import argparse
import time
import multiprocessing
import mmap
import concurrent.futures
import threading
import hashlib


def _safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _doc_signature(document_file: str) -> str:
    """
    Build a stable-ish signature for the doc file to separate caches.
    Uses (basename, size, mtime) so it changes when content changes.
    """
    st = os.stat(document_file)
    base = os.path.basename(document_file)
    sig = f"{base}|{st.st_size}|{int(st.st_mtime)}"
    h = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:10]
    return f"{base}__{h}"


def _load_cache_meta(meta_path: str):
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_cache_meta(meta_path: str, document_file: str) -> None:
    st = os.stat(document_file)
    meta = {
        "document_file": os.path.abspath(document_file),
        "basename": os.path.basename(document_file),
        "size": st.st_size,
        "mtime": int(st.st_mtime),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

# ==========================================
# Global shared resources (Worker Process)
# ==========================================

worker_mmap = None
worker_offsets = None

def worker_initializer(doc_path: str, offsets: np.ndarray):
    """Subprocess initialize: set up mmap mapping"""
    global worker_mmap, worker_offsets
    worker_offsets = offsets
    try:
        f = open(doc_path, "rb")
        worker_mmap = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except Exception as e:
        print(f"Worker init failed: {e}")

def worker_fetch_batch(tasks: List[int]) -> List[Dict]:
    """Subprocess work: read and parse from mmap JSON"""
    results = []
    global worker_mmap, worker_offsets
    
    # Debug: check if globals properly initialized
    if worker_mmap is None or worker_offsets is None:
        return [{"error": f"worker not initialized: mmap={worker_mmap is not None}, offsets={worker_offsets is not None}"}] * len(tasks)
    
    for idx in tasks:
        if idx >= len(worker_offsets):
            results.append({"error": f"index {idx} out of bounds (max={len(worker_offsets)})"})
            continue
            
        start_pos = int(worker_offsets[idx])
        try:
            end_pos = worker_mmap.find(b'\n', start_pos)
            if end_pos == -1:
                data = worker_mmap[start_pos:]
            else:
                data = worker_mmap[start_pos:end_pos]
            results.append(json.loads(data))
        except Exception as e:
            results.append({"error": f"load failed: {e}"})
    return results

# ==========================================
# Helper functions
# ==========================================

def count_jsonl_lines(file_path: str) -> int:
    if not os.path.exists(file_path): return 0
    file_size = os.path.getsize(file_path)
    count = 0
    with open(file_path, 'rb') as f:
        with tqdm(total=file_size, unit='B', unit_scale=True, desc="  [Pre] Scan line counts") as pbar:
            while True:
                buffer = f.read(1024 * 1024 * 32)
                if not buffer: break
                count += buffer.count(b'\n')
                pbar.update(len(buffer))
    return count

def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return embeddings / norms

def build_faiss_index(document_file: str, index_save_path: str, offset_save_path: str):
    """Build or load index"""
    if os.path.exists(index_save_path) and os.path.exists(offset_save_path):
        print(f"  ✓ Load cached index: {os.path.basename(index_save_path)}")
        index = faiss.read_index(index_save_path)
        offsets = np.load(offset_save_path)
        print(f"    - Index Size: {index.ntotal:,}")
        return index, offsets

    print(f"\n>>> First time building index...")
    # 1. Build Offsets
    total_docs = count_jsonl_lines(document_file)
    os.makedirs(os.path.dirname(offset_save_path), exist_ok=True)
    
    offsets = [0]
    with open(document_file, 'rb') as f:
        with tqdm(total=os.path.getsize(document_file), unit='B', unit_scale=True, desc="  Offset Index") as pbar:
            while True:
                line = f.readline()
                if not line: break
                offsets.append(f.tell())
                pbar.update(len(line))
    if offsets[-1] == os.path.getsize(document_file): offsets.pop()
    np_offsets = np.array(offsets, dtype=np.int64)
    np.save(offset_save_path, np_offsets)

# 2. Build FAISS (streaming/batched, avoid OOM from loading all embeddings into memory)
    dimension = None
    index = None
    batch: List[List[float]] = []
    batch_size = 8192

    def flush_batch():
        nonlocal batch, index, dimension
        if not batch:
            return
        arr = np.array(batch, dtype=np.float32)
        arr = normalize_embeddings(arr)
        if index is None:
            dimension = arr.shape[1]
            index = faiss.IndexFlatIP(dimension)
        index.add(arr)
        batch = []

    with open(document_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, total=total_docs, desc="  Reading Embeds"):
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
                emb = doc.get('embedding', None)
                if emb is None:
                    continue
                batch.append(emb)
                if len(batch) >= batch_size:
                    flush_batch()
            except Exception:
                continue

    flush_batch()
    if index is None:
        raise RuntimeError("Failed to build index: no valid embeddings found in document_file")

    tmp_index_path = index_save_path + ".tmp"
    faiss.write_index(index, tmp_index_path)
    os.replace(tmp_index_path, index_save_path)
    
    return index, np_offsets

# ==========================================
# Core logic: single file processing (called by thread)
# ==========================================

def process_single_file(
    q_file: str, 
    output_dir: str, 
    faiss_index: faiss.Index, 
    process_pool: multiprocessing.Pool,
    top_k: int = 10,
    min_sim: float = -1.0,
    max_sim: float = 1.0
):
    """
    Complete flow for processing a single file。
    This function runs inside ThreadPoolExecutor。
    """
    fname = os.path.basename(q_file)
    out_name = fname.replace(".jsonl", "_retrieved.jsonl")
    out_path = os.path.join(output_dir, out_name)
    
    if os.path.exists(out_path):
        return f"Skip {fname}"

    # 1. Read Query
    queries = []
    try:
        with open(q_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip(): queries.append(json.loads(line))
    except Exception as e:
        return f"Error reading {fname}: {e}"
        
    if not queries: return f"Empty {fname}"

    # 2. Prepare vectors
    q_embeddings = np.array([q['embedding'] for q in queries], dtype=np.float32)
    q_embeddings = normalize_embeddings(q_embeddings)
    
    # 3. Batch process (larger batch to reduce per-batch overhead)
    batch_size = 2048 
    total = len(queries)
    
    # Use temp file, rename at end, to prevent partial file on interrupt
    temp_path = out_path + ".tmp"
    
    # Expand search to ensure enough results survive filtering
    # If max_sim < 1.0, filter high-sim, need search more
    # Because early results may all be filtered by max_sim
    # Test: for high-sim queries, search_k >= 1000 to find < 0.7 sim
    if max_sim < 0.95:
        search_k = max(20000, top_k * 1000)  # Expand search significantly to ensure enough low-sim results
    else:
        search_k = max(100, top_k * 5)
    
    with open(temp_path, 'w', encoding='utf-8') as outf:
        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            batch_q = q_embeddings[start_idx:end_idx]
            
            # [A] FAISS Search (C++ internal lock-free; thread-safe under multi-thread)
            dists, indices = faiss_index.search(batch_q, search_k)
            
            # [B] Filter results (by similarity range)
            filtered_tasks = []
            filtered_scores = []
            
            # Debug: count filter stats
            debug_total_candidates = 0
            debug_filtered_high = 0
            debug_filtered_low = 0
            debug_kept = 0
            
            for i in range(len(batch_q)):
                q_dists = dists[i]
                q_indices = indices[i]
                
                valid_indices = []
                valid_scores = []
                
                for d, idx in zip(q_dists, q_indices):
                    debug_total_candidates += 1
                    # Filter logic：min_sim <= score <= max_sim
                    if d > max_sim:
                        debug_filtered_high += 1
                    elif d < min_sim:
                        debug_filtered_low += 1
                    elif min_sim <= d <= max_sim:
                        debug_kept += 1
                        valid_indices.append(int(idx))
                        valid_scores.append(float(d))
                        if len(valid_indices) >= top_k:
                            break
                
                filtered_tasks.append(valid_indices)
                filtered_scores.append(valid_scores)
            
            # Print debug info for first batch
            if start_idx == 0:
                print(f"[DEBUG] {fname}: cands={debug_total_candidates}, above_max_sim={debug_filtered_high}, below_min_sim={debug_filtered_low}, kept={debug_kept}")
                # Extra debug: print first few filtered_tasks
                non_empty = [t for t in filtered_tasks if t]
                print(f"[DEBUG] {fname}: filtered_tasks non-empty={len(non_empty)}/{len(filtered_tasks)}, first 3 non-empty: {non_empty[:3]}")
            
            # [C] Submit to global process pool (only fetch filtered docs)
            fetched_docs_batch = process_pool.map(worker_fetch_batch, filtered_tasks)
            
            # Debug: check fetched_docs_batch results
            if start_idx == 0:
                non_empty_docs = [d for d in fetched_docs_batch if d]
                # Simplify output, skip full doc (embedding too long）
                sample_info = []
                for d_list in non_empty_docs[:3]:
                    if d_list:
                        first_doc = d_list[0] if isinstance(d_list, list) else d_list
                        sample_info.append(f"len={len(d_list) if isinstance(d_list, list) else 1}, has_error={'error' in first_doc}")
                print(f"[DEBUG] {fname}: fetched_docs_batch non-empty={len(non_empty_docs)}/{len(fetched_docs_batch)}, sample: {sample_info}")
            
            # [D] Writing results
            debug_written_count = 0
            for i, docs in enumerate(fetched_docs_batch):
                abs_idx = start_idx + i
                q_item = queries[abs_idx]
                if 'embedding' in q_item: del q_item['embedding']
                
                formatted_docs = []
                for rank, (doc, score) in enumerate(zip(docs, filtered_scores[i])):
                    if 'embedding' in doc: del doc['embedding']
                    formatted_docs.append({
                        'rank': rank + 1,
                        'similarity': score,
                        'document': doc
                    })
                if formatted_docs:
                    debug_written_count += 1
                q_item['top_similar_documents'] = formatted_docs
                outf.write(json.dumps(q_item, ensure_ascii=False) + '\n')
            
            if start_idx == 0:
                print(f"[DEBUG] {fname}: Wrote {debug_written_count}/{len(fetched_docs_batch)} non-empty results")
    
    os.rename(temp_path, out_path)
    return f"Done {fname} ({total} queries)"

# ==========================================
# Main
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--document_file", type=str, 
                        required=True,
                        help="Document library jsonl with embeddings")
    parser.add_argument("--query_dir", type=str, 
                        required=True,
                        help="Directory containing query embedding jsonl files")
    parser.add_argument("--output_dir", type=str, 
                        required=True,
                        help="Output directory for *_retrieved.jsonl files")
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--total_shards", type=int, default=1)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="",
        help="FAISS cache directory (to allow multiple caches for different doc files).",
    )
    # New concurrency params
    parser.add_argument("--file_concurrency", type=int, default=64, help="Concurrent file count (num threads)")
    # New filter params
    parser.add_argument("--min_sim", type=float, default=-1.0, help="Min similarity threshold")
    parser.add_argument("--max_sim", type=float, default=1.0, help="Max similarity threshold")
    parser.add_argument("--top_k", type=int, default=10, help="Max docs per Query")
    
    args = parser.parse_args()

    # Path handling
    if args.output_dir is None:
        parent_dir = os.path.dirname(args.query_dir.rstrip('/'))
        args.output_dir = os.path.join(parent_dir, "retrieval_results_v4")
    os.makedirs(args.output_dir, exist_ok=True)

    # Resource config
    num_cpus = multiprocessing.cpu_count()
    # FAISS Use fewer threads per search since we have multi-file concurrency
    # If file_concurrency=4, each search uses num_cpus/4 threads
    faiss_threads = max(1, num_cpus // args.file_concurrency)
    faiss.omp_set_num_threads(faiss_threads)

    print(f"\n{'='*80}")
    print(f"Vector retrieval dual-layer parallel (Files Threads: {args.file_concurrency} | Workers: {num_cpus})")
    print(f"{'='*80}")
    print(f"  Doc File : {args.document_file}")
    print(f"  Query Dir: {args.query_dir}")
    print(f"  Out Dir  : {args.output_dir}")
    print(f"{'='*80}\n")

    # 1. Get tasks
    files = sorted(glob.glob(os.path.join(args.query_dir, "*.jsonl")))
    if not files: return
    my_files = files[args.idx::args.total_shards]
    if not my_files: 
        print("No tasks")
        exit(0)

    # 2. Prepare resources (main process)
    base_cache_root = (
        args.cache_dir.strip()
        if args.cache_dir and args.cache_dir.strip()
        else os.path.join(os.path.dirname(args.document_file), "faiss_cache_flat_cpu")
    )
    # Make caches doc-specific to avoid offsets mismatch across different doc files.
    doc_cache_dir = os.path.join(base_cache_root, _doc_signature(args.document_file))
    _safe_makedirs(doc_cache_dir)
    meta_path = os.path.join(doc_cache_dir, "cache_meta.json")

    # If user explicitly provided cache_dir, we treat it as the root; doc-specific subdir is still used.
    # This prevents accidental reuse/overwrite and keeps multiple caches.
    idx_path = os.path.join(doc_cache_dir, "faiss_index.bin")
    off_path = os.path.join(doc_cache_dir, "offsets.npy")

    old_meta = _load_cache_meta(meta_path)
    if old_meta is not None:
        try:
            st = os.stat(args.document_file)
            if (
                old_meta.get("size") != st.st_size
                or int(old_meta.get("mtime", -1)) != int(st.st_mtime)
                or old_meta.get("basename") != os.path.basename(args.document_file)
            ):
                print("  ⚠️  Cache meta mismatch detected; will rebuild cache in this doc-specific directory.")
                # remove stale files in this doc-specific dir only
                for p in [idx_path, off_path]:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except Exception:
                            pass
        except FileNotFoundError:
            pass
    
    print(">>> Loading/rebuilding index...")
    faiss_index, offsets = build_faiss_index(args.document_file, idx_path, off_path)
    _write_cache_meta(meta_path, args.document_file)

    # 3. Start global process pool (for parsing)
    print(f">>> Start computing process pool ({num_cpus} Workers)...")
    process_pool = multiprocessing.Pool(
        processes=num_cpus,
        initializer=worker_initializer,
        initargs=(args.document_file, offsets)
    )

    # 4. Start file processing thread pool (for scheduling)
    print(f">>> Start parallel process {len(my_files)} files (concurrency: {args.file_concurrency})...")
    start_time = time.time()
    
    # Progress bar
    pbar = tqdm(total=len(my_files), desc="Total Progress")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.file_concurrency) as thread_pool:
        # Submit all tasks
        futures = []
        for q_file in my_files:
            future = thread_pool.submit(
                process_single_file, 
                q_file, 
                args.output_dir, 
                faiss_index, 
                process_pool,
                args.top_k,
                args.min_sim,
                args.max_sim
            )
            futures.append(future)
        
        # Get results
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            pbar.set_postfix_str(res[-30:]) # Show last bit of state
            pbar.update(1)

    pbar.close()
    process_pool.close()
    process_pool.join()

    print(f"All done! Total time: {time.time() - start_time:.1f}s")

if __name__ == "__main__":
    try:
        multiprocessing.set_start_method('fork')
    except RuntimeError: pass
    main()
