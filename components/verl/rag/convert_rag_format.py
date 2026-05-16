#!/usr/bin/env python3
"""
Convert retrieved results to RAG format.

Input format (retrieved_new/lean_statement_part_X_retrieved.jsonl):
{
    "id": "...",
    "lean_code": "...",
    "top_similar_documents": [
        {
            "rank": 1,
            "similarity": 0.69,
            "document": {
                "formal_statement": "...",
                "lean_code": "...",
                "formal_proof": "...",          # standard RAG doc
                "error_proofs": {               # error-conditioned RAG doc
                    "unsolved_goals": ["proof1", ...],
                    "tactic_logic_failed": ["proof2", ...],
                    ...
                },
                "error_types": [...]
            }
        },
        ...
    ]
}

Output format (lean_statement_part_X.jsonl):
{
    "id": "...",
    "lean_code": "...",
    "rag": ["proof_1", "proof_2", ...]
    # Future field for error-conditioned retrieval (not populated yet):
    # "rag_error_conditioned": [
    #     {
    #         "formal_statement": "...",
    #         "similarity": 0.69,
    #         "error_proofs": {"unsolved_goals": [...], ...},
    #         "error_types": [...]
    #     },
    #     ...
    # ]
}

Field mapping for "rag" (baseline, non-error-type-aware):
  error-conditioned index  → pick first proof from any error_proofs bucket
  standard index           → formal_proof > formal_statement > lean_code
"""

import json
import os
import glob
import argparse
from tqdm import tqdm


def _pick_proof(doc: dict) -> str:
    """
    Extract a single proof string from a retrieved document.

    For error-conditioned RAG index records (contain 'error_proofs'):
      Pick the first proof from the first non-empty error bucket.
      This gives one concrete proof per neighbor for the baseline 'rag' field.

    For standard RAG index records:
      Fall back to formal_proof > formal_statement > lean_code.
    """
    error_proofs = doc.get('error_proofs')
    if error_proofs and isinstance(error_proofs, dict):
        for proofs in error_proofs.values():
            if proofs:
                return proofs[0]

    return doc.get('formal_proof') or doc.get('formal_statement') or doc.get('lean_code', '')


def convert_file(input_path: str, output_path: str):
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:

        for line in fin:
            if not line.strip():
                continue

            data = json.loads(line)
            top_docs = data.get('top_similar_documents', [])

            # --- Baseline RAG field (non-error-type-aware) ---
            # One proof string per neighbor, ordered by similarity (desc).
            rag_contents = []
            for doc_info in top_docs:
                doc = doc_info.get('document', {})
                proof = _pick_proof(doc)
                if proof:
                    rag_contents.append(proof)

            # --- Error-conditioned RAG field ---
            # Aggregate proofs across all 50 neighbors, grouped by error type.
            # Neighbors are already sorted by similarity (desc), so the first proof
            # we encounter for each error type comes from the most similar neighbor.
            # We keep at most 2 proofs per error type (deduped by content).
            rag_error_conditioned: dict = {}
            for doc_info in top_docs:
                doc = doc_info.get('document', {})
                error_proofs = doc.get('error_proofs')
                if not error_proofs or not isinstance(error_proofs, dict):
                    continue
                for etype, proofs in error_proofs.items():
                    if not proofs:
                        continue
                    bucket = rag_error_conditioned.setdefault(etype, [])
                    for proof in proofs:
                        if len(bucket) >= 2:
                            break
                        # Deduplicate: skip if identical proof already collected
                        if proof not in bucket:
                            bucket.append(proof)

            output = {
                'id': data.get('id', ''),
                'lean_code': data.get('lean_code', ''),
                'rag': rag_contents,
                'rag_error_conditioned': rag_error_conditioned,
            }

            fout.write(json.dumps(output, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Convert retrieved results to RAG format')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory containing *_retrieved.jsonl files')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for converted files')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    input_files = sorted(glob.glob(os.path.join(args.input_dir, '*_retrieved.jsonl')))
    
    if not input_files:
        print(f"No *_retrieved.jsonl files found in {args.input_dir}")
        return
    
    print(f"Found {len(input_files)} files to convert")
    
    for input_path in tqdm(input_files, desc="Converting"):
        basename = os.path.basename(input_path)
        output_name = basename.replace('_retrieved.jsonl', '.jsonl')
        output_path = os.path.join(args.output_dir, output_name)
        
        convert_file(input_path, output_path)
    
    print(f"Done! Converted {len(input_files)} files to {args.output_dir}")


if __name__ == '__main__':
    main()
