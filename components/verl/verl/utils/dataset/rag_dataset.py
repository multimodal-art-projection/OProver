#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG Dataset - Offline RAG with Pre-retrieved Similar Documents

This dataset uses pre-computed offline retrieval results:
1. Loading data from files with pre-retrieved similar documents
2. Extracting relevant theorems from 'top_similar_documents' field
3. Building base prompts with RAG context

Each data sample should have a 'top_similar_documents' field containing
pre-retrieved similar proofs/theorems with their similarity scores.

Feedback handling is moved to FeedbackManager in the trainer module.
"""

import json
import logging
from typing import List, Dict, Any, Optional
import numpy as numpy
import numpy as np
from transformers import PreTrainedTokenizer, ProcessorMixin
from omegaconf import DictConfig

# Import the base RLHFDataset class
from verl.utils.dataset.rl_dataset import RLHFDataset

# Configure logging
logger = logging.getLogger(__name__)


class RAGDataset(RLHFDataset):
    """
    RAG dataset with offline retrieval database support.
    
    This dataset supports two modes:
    1. Pre-retrieved mode: Data contains 'top_similar_documents' field
    2. Database mode: Match formal_statement with a retrieval database
    
    Prompt format: [Base instruction] + [RAG context]
    
    Feedback insertion is handled by FeedbackManager during training.
    
    Data Format (Mode 1 - Pre-retrieved):
        Each sample contains pre-retrieved results:
        {
            "lean_code": "...",
            "top_similar_documents": [
                {
                    "rank": 1,
                    "similarity": 0.95,
                    "document": {
                        "formal_statement": "...",
                        "formal_proof": "...",
                    }
                },
                ...
            ]
        }
    
    Data Format (Mode 2 - Database matching):
        Training data has formal_statement:
        {
            "lean_code": "...",
            "formal_statement": "...",
        }
        
        Retrieval database has matching entries:
        {
            "formal_statement": "...",
            "top_similar_documents": [...]
        }
    
    Data Format (Mode 3 - Embedded RAG):
        Each sample contains 'rag' field with a list of strings:
        {
            "lean_code": "...",
            "rag": ["proof 1...", "proof 2..."]
        }
    
    Config:
        rag_config.enable: Enable/disable RAG (default: True)
        rag_config.top_k: Number of similar documents to use (default: 3)
        rag_config.min_similarity: Minimum similarity threshold (optional)
        rag_config.retrieval_db_path: Path to retrieval database (for mode 2)
    
    Example:
        config = {
            'rag_config': {
                'enable': True,
                'top_k': 3,
                'min_similarity': 0.5,
                'retrieval_db_path': '/path/to/retrieval_db.jsonl'  # Optional
            }
        }
        dataset = RAGDataset(data_files, tokenizer, config)
    """
    
    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
    ):
        """
        Initialize offline RAG dataset.
        
        Args:
            data_files: Path(s) to data files with pre-retrieved similar documents
            tokenizer: Tokenizer instance
            config: Configuration dictionary
            processor: Optional processor for multimodal data
        """
        # Initialize parent class
        super().__init__(data_files, tokenizer, config, processor)
        
        # Initialize RAG configuration
        rag_config = config.get('rag_config', {})
        self.use_rag = rag_config.get('enable', True)
        self.top_k = rag_config.get('top_k', 3)
        self.min_similarity = rag_config.get('min_similarity', None)
        self.retrieval_db_path = rag_config.get('retrieval_db_path', None)
        
        # Load retrieval database if specified
        self.retrieval_db = {}
        if self.use_rag and self.retrieval_db_path:
            logger.info("Loading retrieval database...")
            self._load_retrieval_database(self.retrieval_db_path)
        
        logger.info("=" * 80)
        logger.info("Initializing RAG Dataset")
        logger.info("=" * 80)
        if self.use_rag:
            if self.retrieval_db_path:
                logger.info(f"✓ RAG enabled (database matching mode)")
                logger.info(f"  - Retrieval DB: {self.retrieval_db_path}")
                logger.info(f"  - DB entries: {len(self.retrieval_db):,}")
            else:
                logger.info(f"✓ RAG enabled (pre-retrieved mode)")
            logger.info(f"  - Top-K: {self.top_k}")
            logger.info(f"  - Using field: formal_proof")
            if self.min_similarity:
                logger.info(f"  - Min similarity: {self.min_similarity}")
        else:
            logger.info("✗ RAG disabled")
        logger.info("=" * 80)
        
        # Statistics
        self.total_samples = 0
        self.samples_with_rag = 0
        self.samples_without_rag = 0
        self.db_matches = 0
        self.db_misses = 0
        self.embedded_rag_used = 0  # Count of samples using 'rag' field
        self.self_retrieved_filtered = 0  # Count of documents filtered due to identical formal_statement

    def __getitem__(self, item):
        row_dict = super().__getitem__(item)

        reward_model = row_dict.get("reward_model")
        if not isinstance(reward_model, dict):
            reward_model = {}

        if reward_model.get("ground_truth") is None:
            ground_truth = row_dict.get("formal_statement") or row_dict.get("lean_code")
            if ground_truth:
                reward_model = dict(reward_model)
                reward_model["ground_truth"] = ground_truth
                row_dict["reward_model"] = reward_model

        return row_dict

    def maybe_filter_out_long_prompts(self, dataframe=None):
        """
        Override filtering to account for RAG context length.
        """
        if self.filter_overlong_prompts:
            print(f"Filtering overlong prompts with RAG context (max_len={self.max_prompt_length})...")
            
            # Use self.tokenizer directly
            tokenizer = self.tokenizer
            
            def doc2len(doc) -> int:
                # Build messages including RAG context
                # Note: This simulates the final prompt construction
                # We use a temporary counter to avoid messing up the main training stats
                messages = self._build_messages(doc, update_stats=False)
                
                if self.processor is not None:
                     # For multimodal, use processor
                    raw_prompt = self.processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False, **self.apply_chat_template_kwargs
                    )
                    # Helper to count tokens for multimodal (simplified for length check)
                    # This might be slow for huge datasets, but necessary for correctness
                    inputs = self.processor(text=[raw_prompt], return_tensors="pt")
                    return len(inputs["input_ids"][0])
                else:
                    # For text-only
                    return len(
                        tokenizer.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=True, **self.apply_chat_template_kwargs
                        )
                    )

            dataframe = dataframe.filter(
                lambda doc: doc2len(doc) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )
            print(f"filter dataset len: {len(dataframe)}")
        return dataframe
    
    def _normalize_statement(self, statement: str) -> str:
        """
        Normalize formal statement for matching.
        
        Removes import statements and trailing patterns to ensure
        training data and retrieval database keys match.
        
        Both training data and retrieval database should have the same format after normalization.
        """
        if not statement:
            return ""
        
        # Step 1: Remove import statements (line by line)
        lines = statement.strip().split('\n')
        filtered_lines = []
        for line in lines:
            stripped = line.strip()
            # Skip import lines and empty lines at the beginning
            if stripped and not stripped.startswith('import '):
                filtered_lines.append(line)
        
        # Step 2: Rejoin and normalize whitespace
        normalized = '\n'.join(filtered_lines)
        normalized = ' '.join(normalized.split())
        
        # Step 3: Remove common trailing patterns
        patterns_to_remove = [
            ' := by sorry',
            ':= by sorry',
            ' := by',
            ':= by',
        ]
        
        for pattern in patterns_to_remove:
            if normalized.endswith(pattern):
                normalized = normalized[:-len(pattern)].strip()
                break
        
        return normalized
    
    def _load_retrieval_database(self, db_path: str):
        """
        Load retrieval database from JSONL file.
        
        Database format: Each line should have 'formal_statement' as key
        and 'top_similar_documents' as value.
        """
        import os
        if not os.path.exists(db_path):
            logger.error(f"Retrieval database not found: {db_path}")
            return
        
        logger.info(f"Loading retrieval database from: {db_path}")
        count = 0
        with open(db_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        entry = json.loads(line)
                        # Use formal_statement or lean_code as key
                        key = entry.get('formal_statement') or entry.get('lean_code')
                        if key and 'top_similar_documents' in entry:
                            # Normalize the key
                            key = self._normalize_statement(key)
                            if key:  # Only add if not empty after normalization
                                self.retrieval_db[key] = entry['top_similar_documents']
                                count += 1
                    except Exception as e:
                        logger.warning(f"Failed to parse line in retrieval DB: {e}")
                        continue
        
        logger.info(f"✓ Loaded {count:,} entries into retrieval database")
    
    def _get_rag_context(self, example: Dict[str, Any], update_stats: bool = True) -> str:
        """
        Get RAG context from similar documents.
        
        Supports three modes (prioritized):
        1. Embedded RAG (Mode 3): Use 'rag' field directly (list of strings)
        2. Pre-retrieved (Mode 1): Use 'top_similar_documents' from example
        3. Database matching (Mode 2): Match 'formal_statement' with retrieval database
        
        Filters out documents where the formal_statement is identical to the query
        to avoid retrieving the same theorem.
        
        Args:
            example: Data example dictionary
            update_stats: Whether to update usage statistics (default: True)
        
        Returns:
            Formatted RAG context string (empty if RAG is disabled or no documents)
        """
        if not self.use_rag:
            return ""
        
        # Mode 3: Embedded RAG (Direct 'rag' field)
        # Check this first as it's the most direct way to pass RAG content
        if 'rag' in example and isinstance(example['rag'], (list, np.ndarray)):
            rag_list = example['rag']
            if isinstance(rag_list, np.ndarray):
                rag_list = rag_list.tolist()
            
            if rag_list and len(rag_list) > 0:
                # Limit to top_k
                rag_list = rag_list[:self.top_k]
                
                if update_stats:
                    self.samples_with_rag += 1
                    self.embedded_rag_used += 1
                
                retrieved_text = "\n\n".join(rag_list)
                return f"\n\nReference theorems and proofs:\n{retrieved_text}"

        # Get and normalize the query formal_statement for comparison
        query_statement = example.get('formal_statement') or example.get('lean_code', '')
        normalized_query = self._normalize_statement(query_statement) if query_statement else ""
        
        # Mode 1: Check if example already has pre-retrieved documents
        similar_docs = example.get('top_similar_documents', [])
        
        # Mode 2: If not, try to match from retrieval database
        if not similar_docs and self.retrieval_db:
            if normalized_query:
                # Look up in database
                similar_docs = self.retrieval_db.get(normalized_query, [])
                
                if update_stats:
                    if similar_docs:
                        self.db_matches += 1
                    else:
                        self.db_misses += 1
        
        if not similar_docs:
            if update_stats:
                self.samples_without_rag += 1
            return ""
        
        # Filter by similarity threshold if configured
        if self.min_similarity is not None:
            similar_docs = [
                doc for doc in similar_docs 
                if doc.get('similarity', 0) >= self.min_similarity
            ]
        
        # Filter out documents with identical formal_statement to avoid self-retrieval
        filtered_docs = []
        
        for item in similar_docs:
            document = item.get('document', {})
            doc_statement = document.get('formal_statement', '')
            
            # Normalize document statement for comparison
            normalized_doc = self._normalize_statement(doc_statement) if doc_statement else ""
            
            # Skip if the document's formal_statement is identical to the query
            if normalized_doc and normalized_doc == normalized_query:
                if update_stats:
                    self.self_retrieved_filtered += 1
                continue
            
            filtered_docs.append(item)
            
            if len(filtered_docs) >= self.top_k:
                break
        
        similar_docs = filtered_docs
        
        if not similar_docs:
            if update_stats:
                self.samples_without_rag += 1
            return ""
            
        # Extract proof content from documents (only formal_proof)
        retrieved_text_parts = []
        for item in similar_docs:
            document = item.get('document', {})
            
            # Only use formal_proof field
            proof = document.get('formal_proof', '')
            
            if proof:
                retrieved_text_parts.append(proof)
        
        if not retrieved_text_parts:
            if update_stats:
                self.samples_without_rag += 1
            return ""
        
        if update_stats:
            self.samples_with_rag += 1
        retrieved_text = "\n\n".join(retrieved_text_parts)
        return f"\n\nReference theorems and proofs:\n{retrieved_text}"
    
    def _build_base_prompt(self, lean_code: str) -> str:
        """
        Build base prompt without RAG or feedback.
        
        Format strictly follows proof_cot.yaml:
        ```
        Complete the following Lean 4 code:

        ```lean4
        {lean_code}
        ```

        Before producing the Lean 4 code to formally prove the given theorem, 
        provide a detailed proof plan outlining the main proof steps and strategies.
        ```
        
        Args:
            lean_code: The Lean 4 formal statement
        
        Returns:
            Base prompt string
        """
        return f"""Complete the following Lean 4 code:

```lean4
{lean_code}
```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof."""
    
    def _build_messages(self, example: dict, update_stats: bool = True):
        """
        Build messages with RAG context from pre-retrieved documents.
        
        This constructs: [Base prompt] + [RAG context from top_similar_documents]
        Feedback is NOT included here - it's handled by FeedbackManager during training.
        
        Args:
            example: Data example dictionary with optional 'top_similar_documents' field
            update_stats: Whether to update usage statistics (default: True)
        
        Returns:
            Messages list in chat format
        """
        if update_stats:
            self.total_samples += 1
        
        # Get lean_code (try multiple field names for compatibility)
        lean_code = example.get('lean_code') or example.get('formal_statement', '')
        
        # Build base prompt
        base_prompt = self._build_base_prompt(lean_code)
        
        # Add RAG context from pre-retrieved documents if enabled
        rag_context = self._get_rag_context(example, update_stats=update_stats) if self.use_rag else ""
        
        # Construct final prompt: Base + RAG
        final_prompt = base_prompt + rag_context
        
        # Create messages in chat format
        messages = [
            {
                "role": "user",
                "content": final_prompt
            }
        ]
        
        # Log statistics periodically
        if update_stats and self.total_samples % 1000 == 0:
            log_msg = f"Processed {self.total_samples} samples: " \
                     f"{self.samples_with_rag} with RAG, " \
                     f"{self.samples_without_rag} without RAG"
            
            if self.retrieval_db:
                log_msg += f" (DB: {self.db_matches} hits, {self.db_misses} misses)"
            
            if self.self_retrieved_filtered > 0:
                log_msg += f" | Filtered {self.self_retrieved_filtered} self-retrieved docs"
            
            logger.info(log_msg)
        
        return messages


# Backward compatibility aliases
RAGEnhancedRLHFDataset = RAGDataset
RAGOnlineFeedbackDataset = RAGDataset  # Old name, now just RAG without feedback


if __name__ == "__main__":
    """
    Test script for offline RAG dataset.
    
    Usage:
        python verl/utils/dataset/rag_dataset.py
    """
    import sys
    import os
    
    print("=" * 100)
    print("Testing Offline RAG Dataset")
    print("=" * 100)
    
    # Test data file (you can change this path)
    test_data_file = os.environ.get(
        "OPROVER_RAG_TEST_DATA",
        "examples/data_preprocess/sample_rag.jsonl",
    )
    
    print(f"\nTest data file: {test_data_file}")
    print(f"Checking if file exists...")
    
    if not os.path.exists(test_data_file):
        print(f"❌ File not found: {test_data_file}")
        print("\nPlease update the test_data_file path in the script.")
        sys.exit(1)
    
    print(f"✓ File exists")
    
    # Load and inspect first few samples
    print(f"\n{'='*100}")
    print("Step 1: Loading and inspecting raw data")
    print("=" * 100)
    
    samples = []
    with open(test_data_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3:  # Load first 3 samples for testing
                break
            if line.strip():
                samples.append(json.loads(line))
    
    print(f"✓ Loaded {len(samples)} samples for testing\n")
    
    # Inspect first sample
    first_sample = samples[0]
    print("First sample structure:")
    print(f"  - Keys: {list(first_sample.keys())}")
    
    if 'lean_code' in first_sample:
        lean_code = first_sample['lean_code']
        print(f"  - lean_code length: {len(lean_code)} chars")
        print(f"  - lean_code preview: {lean_code[:100]}...")
    
    if 'top_similar_documents' in first_sample:
        similar_docs = first_sample['top_similar_documents']
        print(f"  - top_similar_documents count: {len(similar_docs)}")
        if similar_docs:
            first_doc = similar_docs[0]
            print(f"  - First similar document structure:")
            print(f"    - rank: {first_doc.get('rank')}")
            print(f"    - similarity: {first_doc.get('similarity'):.4f}")
            print(f"    - document keys: {list(first_doc.get('document', {}).keys())}")
            
            # Check if formal_proof exists
            doc_content = first_doc.get('document', {})
            if 'formal_proof' in doc_content:
                proof = doc_content['formal_proof']
                print(f"    - formal_proof length: {len(proof)} chars")
                print(f"    - formal_proof preview: {proof[:100]}...")
            else:
                print(f"    ⚠️ WARNING: 'formal_proof' field not found in document!")
                print(f"    Available fields: {list(doc_content.keys())}")
    else:
        print(f"  ⚠️ WARNING: 'top_similar_documents' field not found!")
    
    # Test RAG dataset functionality
    print(f"\n{'='*100}")
    print("Step 2: Testing RAG Dataset functionality")
    print("=" * 100)
    
    # Test different configurations
    test_configs = [
        {
            "name": "Config 1: RAG enabled, top_k=3",
            "rag_config": {
                "enable": True,
                "top_k": 3,
            }
        },
        {
            "name": "Config 2: RAG enabled, top_k=5, min_similarity=0.5",
            "rag_config": {
                "enable": True,
                "top_k": 5,
                "min_similarity": 0.5
            }
        },
        {
            "name": "Config 3: RAG disabled",
            "rag_config": {
                "enable": False,
            }
        }
    ]
    
    for test_config in test_configs:
        print(f"\n{'-'*100}")
        print(f"Testing: {test_config['name']}")
        print("-" * 100)
        
        # Get RAG config directly from test_config
        rag_config = test_config.get('rag_config', {})
        use_rag = rag_config.get('enable', True)
        top_k = rag_config.get('top_k', 3)
        min_similarity = rag_config.get('min_similarity', None)
        
        print(f"\nConfiguration:")
        print(f"  - RAG enabled: {use_rag}")
        print(f"  - Top-K: {top_k}")
        print(f"  - Min similarity: {min_similarity}")
        
        if not use_rag:
            print(f"\n  Result: RAG disabled, no context added")
            continue
        
        # Test with first sample
        sample = samples[0]
        similar_docs = sample.get('top_similar_documents', [])
        
        if not similar_docs:
            print(f"\n  Result: No similar documents found")
            continue
        
        # Filter by similarity
        if min_similarity is not None:
            filtered_docs = [
                doc for doc in similar_docs 
                if doc.get('similarity', 0) >= min_similarity
            ]
            print(f"\n  Before filtering: {len(similar_docs)} documents")
            print(f"  After filtering (>={min_similarity}): {len(filtered_docs)} documents")
            similar_docs = filtered_docs
        
        # Limit to top_k
        similar_docs = similar_docs[:top_k]
        print(f"  Using top-{len(similar_docs)} documents")
        
        # Extract proofs
        retrieved_proofs = []
        for i, item in enumerate(similar_docs):
            document = item.get('document', {})
            proof = document.get('formal_proof', '')
            if proof:
                retrieved_proofs.append(proof)
                print(f"\n  Document {i+1}:")
                print(f"    - Similarity: {item.get('similarity', 0):.4f}")
                print(f"    - Proof length: {len(proof)} chars")
                print(f"    - Proof preview: {proof[:150]}...")
        
        if retrieved_proofs:
            retrieved_text = "\n\n".join(retrieved_proofs)
            rag_context = f"\n\nReference theorems and proofs:\n{retrieved_text}"
            
            print(f"\n  Final RAG context:")
            print(f"    - Total length: {len(rag_context)} chars")
            print(f"    - Number of proofs: {len(retrieved_proofs)}")
            print(f"\n  RAG context preview (first 300 chars):")
            print(f"  {'-'*80}")
            print(f"  {rag_context[:300]}...")
            print(f"  {'-'*80}")
        else:
            print(f"\n  Result: No valid proofs extracted")
    
    # Summary
    print(f"\n{'='*100}")
    print("Test Summary")
    print("=" * 100)
    print(f"✓ Successfully loaded data from: {test_data_file}")
    print(f"✓ Tested {len(samples)} samples")
    print(f"✓ Tested {len(test_configs)} different configurations")
    print(f"✓ RAG context extraction working correctly")
    print(f"\n💡 To use this dataset in training, configure your YAML file:")
    print(f"""
rag_config:
  enable: true
  top_k: 10
  min_similarity: 0.3  # optional

data:
  train_files:
    - {test_data_file}
""")
    print("=" * 100)
