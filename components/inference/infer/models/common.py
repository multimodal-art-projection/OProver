"""
Common utilities shared between different inference backends.
"""

import base64
from io import BytesIO
from typing import Any, Dict, List, Tuple

from PIL import Image


def decode_data_url_to_pil(data_url: str) -> Image.Image | None:
    """Convert data URL to PIL Image."""
    try:
        if data_url.startswith("data:image") and ";base64," in data_url:
            b64 = data_url.split(",", 1)[1]
            data = base64.b64decode(b64)
            return Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        return None
    return None


def extract_from_messages(
    messages: List[Dict[str, Any]],
    tokenizer,
    truncation: bool | None = None,
    max_length: int | None = None,
    return_tokens: bool = False
) -> Tuple[str, List[Image.Image]]:
    """
    Build a chat prompt via apply_chat_template and extract images.
    
    Args:
        messages: List of message dicts with role/content
        tokenizer: Tokenizer to use
        truncation: Whether to truncate
        max_length: Max sequence length
        return_tokens: If True, return token IDs; if False, return text
    
    Returns:
        Tuple of (prompt_text_or_tokens, images_list)
    """
    # Extract first image from content blocks if present
    images: List[Image.Image] = []
    try:
        user_content = messages[0].get('content', None)
        if isinstance(user_content, list):
            for block in user_content:
                if isinstance(block, dict) and block.get('type') in ('image_url', 'image'):
                    url = None
                    if block.get('type') == 'image_url':
                        url = block.get('image_url', {}).get('url')
                    elif block.get('type') == 'image':
                        url = block.get('url') or block.get('image_url', {}).get('url')
                    if url:
                        pil = decode_data_url_to_pil(url)
                        if pil is not None:
                            images.append(pil)
                            break
    except Exception:
        pass

    # Build prompt text using tokenizer's chat template
    apply_kwargs = {
        'add_generation_prompt': True,
        'tokenize': return_tokens,
    }
    if truncation is not None:
        apply_kwargs['truncation'] = bool(truncation)
    if max_length is not None:
        apply_kwargs['max_length'] = int(max_length)
    
    prompt_result = tokenizer.apply_chat_template(messages, **apply_kwargs)
    return prompt_result, images
