#!/usr/bin/env python3
"""
Merge retrieval results from multiple RAG document libraries.

For each query, combines top_similar_documents from all sources,
deduplicates by formal_statement/lean_code, sorts globally by similarity,
and retains the top_k results.

Usage:
    python3 merge_retrieved.py \
        --source_dirs /path/to/source_0 /path/to/source_1 \
        --output_dir /path/to/merged \
        --top_k 30
"""

import json
import os
import glob
import argparse
from collections import defaultdict


def merge_file(source_files, output_path, top_k):
    all_sources = []
    for sf in source_files:
        entries = []
        with open(sf, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))
        all_sources.append(entries)

    n_queries = len(all_sources[0])
    for src in all_sources:
        assert len(src) == n_queries, (
            f"Source file length mismatch: {len(src)} vs {n_queries}"
        )

    with open(output_path, 'w', encoding='utf-8') as outf:
        for qi in range(n_queries):
            base_entry = json.loads(json.dumps(all_sources[0][qi]))
            seen_statements = set()
            all_docs = []

            for src in all_sources:
                entry = src[qi]
                for doc_info in entry.get('top_similar_documents', []):
                    doc = doc_info.get('document', {})
                    stmt = (doc.get('formal_statement')
                            or doc.get('formal_proof')
                            or doc.get('lean_code', ''))
                    if stmt and stmt in seen_statements:
                        continue
                    if stmt:
                        seen_statements.add(stmt)
                    all_docs.append(doc_info)

            all_docs.sort(key=lambda x: x.get('similarity', 0), reverse=True)
            top_docs = all_docs[:top_k]

            for rank, doc_info in enumerate(top_docs, 1):
                doc_info['rank'] = rank

            base_entry['top_similar_documents'] = top_docs
            outf.write(json.dumps(base_entry, ensure_ascii=False) + '\n')

    return n_queries


def main():
    parser = argparse.ArgumentParser(
        description='Merge retrieval results from multiple RAG libraries'
    )
    parser.add_argument('--source_dirs', nargs='+', required=True,
                        help='Directories containing *_retrieved.jsonl files')
    parser.add_argument('--output_dir', required=True,
                        help='Output directory for merged results')
    parser.add_argument('--top_k', type=int, default=30,
                        help='Number of top documents to keep after merging')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    file_map = defaultdict(list)
    for src_dir in args.source_dirs:
        for fpath in sorted(glob.glob(os.path.join(src_dir, '*_retrieved.jsonl'))):
            fname = os.path.basename(fpath)
            file_map[fname].append(fpath)

    if not file_map:
        print(f"No *_retrieved.jsonl files found in source dirs")
        return

    print(f"Merging {len(file_map)} files from {len(args.source_dirs)} sources "
          f"(top_k={args.top_k})")

    total_queries = 0
    for fname in sorted(file_map.keys()):
        sources = file_map[fname]
        if len(sources) < len(args.source_dirs):
            print(f"  Warning: {fname} only found in {len(sources)}/{len(args.source_dirs)} sources")
        output_path = os.path.join(args.output_dir, fname)
        n = merge_file(sources, output_path, args.top_k)
        total_queries += n

    print(f"Done! Merged {total_queries} queries across {len(file_map)} files "
          f"into {args.output_dir}")


if __name__ == '__main__':
    main()
