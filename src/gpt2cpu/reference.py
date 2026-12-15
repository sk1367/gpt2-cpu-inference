"""Hugging Face GPT-2, used only as a correctness reference for the from-scratch model.

transformers is a dev dependency, so it is imported inside the functions.
"""

from pathlib import Path

import torch


def load_reference(weights_dir: str | Path):
    """Load GPT2LMHeadModel from a local folder (config.json + model.safetensors), in eval mode."""
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained(str(weights_dir), torch_dtype=torch.float32)
    return model.eval()


@torch.inference_mode()
def reference_logits(model, ids: torch.Tensor) -> torch.Tensor:
    """Logits for a 1-D id tensor, shape (seq_len, vocab_size)."""
    return model(ids.unsqueeze(0)).logits[0]


@torch.inference_mode()
def reference_greedy(model, ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Greedy decoding with Hugging Face's own cache. Returns prompt plus new tokens, 1-D."""
    out = model.generate(
        ids.unsqueeze(0),
        attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=model.config.eos_token_id,
    )
    return out[0]
