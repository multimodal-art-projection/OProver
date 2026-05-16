from __future__ import annotations

from typing import Any, Dict, List

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from .common import decode_data_url_to_pil, extract_from_messages


def load_model(model_name: str, model_args: Dict[str, Any], use_accel: bool = True):
    """Load model using vLLM backend."""
    model_path = model_args.get('model_path_or_name')
    tp = model_args.get('tp', 8)
    max_model_len = model_args.get('max_model_len', None)

    model_components: Dict[str, Any] = {}
    model_components['use_accel'] = True
    model_components['tokenizer'] = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    llm_kwargs = {
        "model": model_path,
        "tokenizer": model_path,
        "tensor_parallel_size": tp,
        "gpu_memory_utilization": 0.95,
        "trust_remote_code": True,
        "disable_custom_all_reduce": True,
        "enforce_eager": False,
    }
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = max_model_len

    model_components['model'] = LLM(**llm_kwargs)
    model_components['model_name'] = model_name
    return model_components


def infer(prompts, historys=[{}], system_prompt: str = '', **kwargs):
    """vLLM inference implementation."""
    model: LLM = kwargs.get('model')
    tokenizer = kwargs.get('tokenizer', None)
    model_name = kwargs.get('model_name', None)
    
    # runtime generation params passed from caller (inference.py)
    max_tokens = kwargs.get('max_tokens', 1024)
    top_p = kwargs.get('top_p', 1.0)
    temperature = kwargs.get('temperature', 0.7)
    stop_token_ids = kwargs.get('stop_token_ids', None)
    # number of generations per prompt
    num_generation = kwargs.get('num_generation', 1)
    # chat template controls forwarded from caller
    chat_truncation = kwargs.get('truncation', None)
    prompt_max_length = kwargs.get('prompt_max_length', None)

    # Normalize inputs to a batch list
    if not isinstance(prompts, list):
        batch = [prompts]
    else:
        batch = prompts

    prompt_entries: List[Any] = []
    multimodal_entries: List[Dict[str, Any]] = []
    has_mm = False

    for p in batch:
        # Case 1: messages (list of {role, content})
        if isinstance(p, list) and p and isinstance(p[0], dict) and 'role' in p[0]:
            prompt_tokens, images = extract_from_messages(
                p, tokenizer, chat_truncation, prompt_max_length, return_tokens=False
            )
            if images:
                has_mm = True
                multimodal_entries.append({
                    "prompt": prompt_tokens,
                    "multi_modal_data": {"image": images[0]},
                })
            else:
                prompt_entries.append(prompt_tokens)
        # Case 2: dict with {'prompt': str, 'images': [data_url,...]}
        elif isinstance(p, dict) and 'prompt' in p:
            text = p.get('prompt', '')
            images = p.get('images') or []
            if images:
                has_mm = True
                pil = decode_data_url_to_pil(images[0]) if isinstance(images[0], str) else None
                multimodal_entries.append({
                    "prompt": text,
                    "multi_modal_data": {"image": pil} if pil is not None else {"image": None},
                })
            else:
                prompt_entries.append(text)
        # Case 3: plain text
        elif isinstance(p, str):
            prompt_entries.append(p)
        else:
            prompt_entries.append(str(p))

    # Build sampling params (default to eos if available)
    stop_token_ids = [tokenizer.eos_token_id] if getattr(tokenizer, 'eos_token_id', None) is not None else None
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        top_p=top_p,
        stop_token_ids=stop_token_ids,
        temperature=temperature,
    )

    # For each input prompt, collect a list of responses
    responses_per_prompt: List[List[str]] = []

    if has_mm:
        outputs = model.generate(multimodal_entries, sampling_params=sampling_params)
        for out in outputs:
            texts = [o.text for o in out.outputs]
            responses_per_prompt.append(texts)
    if prompt_entries:
        # Use prompt strings path for vLLM
        outputs = model.generate(prompt_entries, sampling_params=sampling_params)
        for out in outputs:
            texts = [o.text for o in out.outputs]
            responses_per_prompt.append(texts)

    # Keep API parity with other infer: return (responses, meta)
    return responses_per_prompt, [None] * len(responses_per_prompt)