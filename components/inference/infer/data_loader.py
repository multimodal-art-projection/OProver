from utils.common import read_yaml, read_json_or_jsonl, read_json_or_jsonl_with_idx
import os
import hashlib
import random

def load_data(split='', mode=''):
    # Check if split is a full file path
    if split.endswith('.jsonl') or split.startswith('/'):
        # If it's a full path or .jsonl file, use it directly
        data_path = ''
        file_name = split
    elif '/' in split:
        # If split contains a path separator, use original logic
        data_path = os.environ.get("OPROVER_DATA_ROOT", "data")
        file_name = split
    else:
        # Otherwise use original logic
        data_path = 'data'
        file_name = split

    # Use the provided split parameter directly, skip env var check
    print(f"Loading data from: {split}")

    # If split is an absolute path, use it directly
    if os.path.isabs(split):
        sample = read_json_or_jsonl_with_idx(data_path='.', split=split)
    else:
        sample = read_json_or_jsonl(data_path, file_name)

    if not sample:
        print(f"Warning: Could not read data for split: {split}")
        return

    # Pre-scan: based on (base_id + normalized lean_code) unique key, collect already-successful keys in this input for strict filtering
    # base_id definition: convert validation result id like "63_0" back to "63"
    # Normalization function: strip trailing whitespace and trim both ends
    def _norm_text(s: str) -> str:
        if not isinstance(s, str):
            return ''
        return '\n'.join(line.rstrip() for line in s.strip().splitlines()).strip()

    def _build_unique_key(item) -> str:
        # Use lean_code as the primary unique identifier (content-based)
        # This avoids issues with ID formats being inconsistent across rounds
        lean_code_val = item.get('lean_code') or item.get('statement') or ''
        key_str = _norm_text(lean_code_val)
        return hashlib.sha256(key_str.encode('utf-8')).hexdigest()

    # Collection of successful unique keys
    successful_unique_keys = set()
    for it in sample:
        try:
            if it.get('success') is True:
                successful_unique_keys.add(_build_unique_key(it))
        except Exception:
            continue

    # Handle data differently based on mode
    if mode in ['proof_cot_feedback-bon', 'proof_kimina_feedback-bon', 'proof_rag_feedback-bon']:
        # Support feedback mode prompt format
        config = mode.replace('-bon', '')
        template = read_yaml(config)

        # Global cache for original RAG data (dual-indexed: by ID and by lean_code)
        _ORIGINAL_DATA_CACHE = None

        def get_original_rag_data(original_file_path):
            nonlocal _ORIGINAL_DATA_CACHE
            if _ORIGINAL_DATA_CACHE is not None:
                return _ORIGINAL_DATA_CACHE

            print(f"Loading original data from {original_file_path} for RAG lookup...")
            id_mapping = {}
            lean_code_mapping = {}
            # Determine if it's a relative or absolute path for reading
            if os.path.isabs(original_file_path):
                data = read_json_or_jsonl_with_idx(data_path='.', split=original_file_path)
            else:
                data = read_json_or_jsonl_with_idx(data_path='.', split=original_file_path)

            if not data:
                print(f"Warning: Could not read original data from {original_file_path}")
                _ORIGINAL_DATA_CACHE = {'id': {}, 'lean_code': {}}
                return _ORIGINAL_DATA_CACHE

            for item in data:
                # Store only RAG data to save memory
                rag_info = {}
                if 'rag' in item: rag_info['rag'] = item['rag']
                if 'top_similar_documents' in item: rag_info['top_similar_documents'] = item['top_similar_documents']
                # error-conditioned RAG: dict keyed by error_type → [proof, ...]
                if 'rag_error_conditioned' in item: rag_info['rag_error_conditioned'] = item['rag_error_conditioned']
                if not rag_info:
                    continue
                
                # Index 1: by full ID (exact match)
                raw_id = item.get('id')
                if raw_id is not None:
                    id_mapping[str(raw_id)] = rag_info
                
                # Index 2: by normalized lean_code (content-based match, most reliable)
                lc = item.get('lean_code', '')
                if lc:
                    norm_lc = _normalize_statement(lc)
                    if norm_lc:
                        lean_code_mapping[norm_lc] = rag_info
            
            _ORIGINAL_DATA_CACHE = {'id': id_mapping, 'lean_code': lean_code_mapping}
            print(f"Loaded RAG data: {len(id_mapping)} by ID, {len(lean_code_mapping)} by lean_code.")
            return _ORIGINAL_DATA_CACHE

        def _normalize_statement(statement: str) -> str:
            if not statement:
                return ""
            lines = statement.strip().split('\n')
            filtered_lines = []
            for line in lines:
                stripped = line.strip()
                if stripped and not stripped.startswith('import '):
                    filtered_lines.append(line)
            normalized = '\n'.join(filtered_lines)
            normalized = ' '.join(normalized.split())
            patterns_to_remove = [' := by sorry', ':= by sorry', ' := by', ':= by']
            for pattern in patterns_to_remove:
                if normalized.endswith(pattern):
                    normalized = normalized[:-len(pattern)].strip()
                    break
            return normalized

        # Run-level seed: same across all rounds within one run, different across runs.
        # Set via env RAG_RUN_SEED, or defaults to 0 (fully deterministic top-k).
        _rag_run_seed = int(os.environ.get('RAG_RUN_SEED', '0'))

        def _get_rag_context(item, current_error_type: str = ""):
            min_similarity = 0.3
            top_k = 2
            query_statement = item.get('formal_statement') or item.get('lean_code', '')
            normalized_query = _normalize_statement(query_statement)
            
            # Try 'top_similar_documents' first (complex structure), then 'rag' (simple list of strings)
            similar_docs = item.get('top_similar_documents', [])
            rag_list = item.get('rag', [])
            rag_error_conditioned = item.get('rag_error_conditioned', {})

            # If no RAG data in current item (e.g. Round 2+ where validation output
            # doesn't carry rag), look up from original file using dual-index strategy
            if not similar_docs and not rag_list and not rag_error_conditioned:
                orig_path = os.environ.get('ORIGINAL_DATA_FILE')
                if orig_path and os.path.exists(orig_path):
                    cache = get_original_rag_data(orig_path)
                    orig_item = None
                    
                    # Strategy 1: Match by full ID (exact)
                    curr_id = str(item.get('id', ''))
                    if curr_id and curr_id in cache['id']:
                        orig_item = cache['id'][curr_id]
                    
                    # Strategy 2: Match by normalized lean_code (content-based, most reliable)
                    # This works even when IDs are mangled by validation pipeline
                    if orig_item is None and normalized_query:
                        if normalized_query in cache['lean_code']:
                            orig_item = cache['lean_code'][normalized_query]
                    
                    if orig_item is not None:
                        similar_docs = orig_item.get('top_similar_documents', [])
                        rag_list = orig_item.get('rag', [])
                        rag_error_conditioned = orig_item.get('rag_error_conditioned', {})

            retrieved_text_parts = []

            # ── Error-type-aware retrieval (hybrid: 1 generic + 1 error-conditioned) ──
            # slot-0: rag[0]  — most similar generic proof
            # slot-1: first proof from rag_error_conditioned[error_type] that differs from slot-0
            #         If no matching proof in current error type bucket, try other buckets
            #         If no bucket has a valid proof, fall back to rag[1]
            # slot-0 and slot-1 are guaranteed to be different
            if current_error_type and rag_error_conditioned and rag_list:
                slot0 = rag_list[0]

                # First look in the exact bucket, then iterate other buckets
                ec_candidates = list(rag_error_conditioned.get(current_error_type, []))
                for etype, proofs in rag_error_conditioned.items():
                    if etype != current_error_type:
                        ec_candidates.extend(p for p in proofs if p not in ec_candidates)
                slot1 = next((p for p in ec_candidates if p != slot0), None)

                # If error-conditioned cannot provide a different proof, fall back to rag[1]
                if slot1 is None and len(rag_list) > 1:
                    slot1 = rag_list[1]

                retrieved_text_parts = [slot0, slot1] if slot1 else [slot0]

            if retrieved_text_parts:
                # Hybrid or error-conditioned proofs found; skip generic retrieval
                pass
            elif similar_docs:
                # Handle complex structure: [{'document': {'formal_proof': ...}, 'similarity': ...}]
                similar_docs = [doc for doc in similar_docs if doc.get('similarity', 0) >= min_similarity]
                filtered_docs = []
                for doc_item in similar_docs:
                     document = doc_item.get('document', {})
                     doc_statement = document.get('formal_statement', '')
                     normalized_doc = _normalize_statement(doc_statement)
                     if normalized_doc and normalized_doc == normalized_query:
                         continue
                     filtered_docs.append(doc_item)
                
                if not filtered_docs:
                    return ""
                
                # Deterministic per-problem selection: seed = hash(lean_code) + run_seed
                # Same problem + same run → same RAG in all rounds
                # Same problem + different run → different RAG (if run_seed differs)
                if _rag_run_seed and len(filtered_docs) > top_k:
                    problem_seed = int(hashlib.md5(normalized_query.encode()).hexdigest(), 16) + _rag_run_seed
                    per_problem_rng = random.Random(problem_seed)
                    candidates_count = min(len(filtered_docs), 10)
                    selected_docs = per_problem_rng.sample(filtered_docs[:candidates_count], top_k)
                else:
                    selected_docs = filtered_docs[:top_k]
                
                for doc_item in selected_docs:
                    proof = doc_item.get('document', {}).get('formal_proof', '')
                    if proof:
                        retrieved_text_parts.append(proof)
                        
            elif rag_list:
                # Handle simple structure: ['proof string 1', 'proof string 2', ...]
                # rag_list is pre-sorted by similarity (most similar first).
                # Deterministic per-problem selection for cross-round consistency.
                if _rag_run_seed and len(rag_list) > top_k:
                    problem_seed = int(hashlib.md5(normalized_query.encode()).hexdigest(), 16) + _rag_run_seed
                    per_problem_rng = random.Random(problem_seed)
                    candidates_count = min(len(rag_list), 10)
                    retrieved_text_parts = per_problem_rng.sample(rag_list[:candidates_count], top_k)
                else:
                    retrieved_text_parts = rag_list[:top_k]
            
            if not retrieved_text_parts:
                return ""
            
            retrieved_text = "\n\n".join(retrieved_text_parts)
            return f"\n\nReference theorems and proofs:\n{retrieved_text}"

        for item in sample:
            # Compute unique key for this item and filter based on success set
            uniq_key = _build_unique_key(item)
            if uniq_key in successful_unique_keys and os.environ.get('CONTINUE_ON_SUCCESS') != 'true':
                continue
            # Inject in-memory field, not written to disk
            item['__unique_key__'] = uniq_key
            
            # Convert ID format: only strip validation-appended numeric suffix (e.g. "63_0" -> "63")
            # Do not modify IDs with meaningful underscores (e.g. "putnam_1962_a1", "mathd_algebra_478")
            if 'id' in item and isinstance(item['id'], str):
                import re as _re
                _m = _re.match(r'^(.+?)_(\d+)$', item['id'])
                if _m:
                    _base, _suffix = _m.group(1), _m.group(2)
                    # Only strip if the base itself looks like a valid original ID
                    # (i.e. it's not a substring that loses meaning)
                    # Heuristic: if base contains no underscore and is numeric, or
                    # if base is a UUID-like string, strip the suffix
                    # For safety: check if the base+suffix pattern looks like validation output
                    # Validation adds _0, _1 etc. to all IDs, so suffix is typically 0-based index
                    if _suffix.isdigit() and int(_suffix) < 100:
                        # Check original file mapping to decide
                        orig_path = os.environ.get('ORIGINAL_DATA_FILE')
                        if orig_path:
                            _cache = get_original_rag_data(orig_path)
                            # If full ID exists in original, keep it; otherwise try base
                            if item['id'] not in _cache.get('id', {}):
                                if _base in _cache.get('id', {}):
                                    item['id'] = _base
                        else:
                            # No original file reference, use conservative approach:
                            # only strip if base is purely numeric (like "63_0" -> "63")
                            if _base.isdigit():
                                item['id'] = _base
            
            # Get basic info - lean_code field stores the original statement
            lean_code = item.get('lean_code') or "No lean code provided"
            
            # Get feedback info
            is_success = item.get('success', False)
            if is_success and os.environ.get('CONTINUE_ON_SUCCESS') == 'true':
                 proof_of_last_round = "No previous attempt"
                 error_messages = "No error messages"
            else:
                 proof_of_last_round = item.get('proof_of_last_round') or "No previous attempt"
                 error_messages = item.get('error_messages') or "No error messages"
            
            # Build prompt format: different modes have different parameter order
            if mode == 'proof_kimina_feedback-bon':
                # kimina mode: proof_of_last_round, error_messages, lean_code
                prompt_format = [proof_of_last_round, error_messages, lean_code]
                prompt = template['user_prompt_format'][0].format(*prompt_format)
            elif mode == 'proof_rag_feedback-bon':
                # proof_rag_feedback mode: lean_code, rag_context, proof_of_last_round, error_messages
                # error_type comes from validation result (lean_proof_v2.py output), used for error-conditioned RAG retrieval
                current_error_type = item.get('error_type', '')
                rag_context = _get_rag_context(item, current_error_type=current_error_type)
                prompt_format = [lean_code, rag_context, proof_of_last_round, error_messages]
                prompt = template['prompt_format'][0].format(*prompt_format)
            else:
                # proof_cot_feedback mode: lean_code, proof_of_last_round, error_messages
                prompt_format = [lean_code, proof_of_last_round, error_messages]
                prompt = template['prompt_format'][0].format(*prompt_format)
            yield prompt, item
    
    elif mode in ['proof_kimina-bon', 'proof_cot-bon', 'proof-bon']:
        # support Kimina, proof_cot, proof mode prompt format
        config = mode.replace('-bon', '')
        template = read_yaml(config)
        for item in sample:
            # Compute unique key for this item and filter based on success set
            uniq_key = _build_unique_key(item)
            if uniq_key in successful_unique_keys and os.environ.get('CONTINUE_ON_SUCCESS') != 'true':
                continue
            # Inject in-memory field, not written to disk
            item['__unique_key__'] = uniq_key
            
            # Convert ID format: only strip validation-appended numeric suffix (e.g. "63_0" -> "63")
            # Do not modify IDs with meaningful underscores (e.g. "putnam_1962_a1", "mathd_algebra_478")
            if 'id' in item and isinstance(item['id'], str):
                import re as _re
                _m = _re.match(r'^(.+?)_(\d+)$', item['id'])
                if _m:
                    _base, _suffix = _m.group(1), _m.group(2)
                    # Conservative: only strip if base is purely numeric (like "63_0" -> "63")
                    if _base.isdigit():
                        item['id'] = _base
            
            # Get basic info
            lean_code = item.get('lean_code') or item.get('statement') or "No lean code provided"
            
            # Build prompt format: lean_code
            # Choose different template key based on mode
            if mode == 'proof_kimina-bon':
                prompt = template['user_prompt_format'][0].format(lean_code)
            else:
                prompt = template['prompt_format'][0].format(lean_code)
            yield prompt, item
    
    else:
        print(f"Warning: Unsupported mode '{mode}' for lean_statement_part data")
        return

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python data_loader.py <mode>")
        sys.exit(1)
        
    mode = sys.argv[1]
    last_prompt = None
    from tqdm import tqdm
    for prompt, sample in tqdm(load_data('SuperGPQA-all', mode), desc='Loading data'):
        last_prompt = prompt
        last_sample = sample
        break

    if last_prompt is not None:
        print(last_prompt)
        print('-'*100)
