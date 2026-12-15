"""GPT-2's byte-pair tokenizer, via tiktoken (the first call downloads a 1 MB vocabulary)."""

from functools import cache

import tiktoken
import torch


@cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def encode(text: str) -> torch.Tensor:
    """Text to a 1-D tensor of token ids."""
    return torch.tensor(_encoding().encode(text, allowed_special={"<|endoftext|>"}))


def decode(ids: torch.Tensor | list[int]) -> str:
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    return _encoding().decode(ids)
