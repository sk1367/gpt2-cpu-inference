"""Correctness spec for the from-scratch model, checked against Hugging Face.

These pin behaviour, not internals: logits must match Hugging Face, and every
generation strategy must produce the same greedy tokens as the naive one.
"""

import pytest
import torch

from gpt2cpu import model as model_mod
from gpt2cpu.config import TINY
from gpt2cpu.reference import load_reference, reference_greedy, reference_logits
from gpt2cpu.weights import load_state


@pytest.fixture(scope="module")
def pair(tiny_hf_dir):
    ours = model_mod.GPT2(TINY, load_state(tiny_hf_dir, TINY))
    return ours, load_reference(tiny_hf_dir)


def test_logits_match_reference(pair):
    ours, ref = pair
    ids = torch.randint(0, TINY.vocab_size, (20,), generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        torch.testing.assert_close(ours(ids), reference_logits(ref, ids), atol=1e-4, rtol=0)


def test_naive_generation_matches_reference(pair):
    ours, ref = pair
    ids = torch.tensor([3, 1, 4, 1, 5])
    assert torch.equal(model_mod.generate_naive(ours, ids, 10), reference_greedy(ref, ids, 10))


def test_kv_cache_gives_identical_tokens(pair):
    ours, _ = pair
    ids = torch.tensor([9, 2, 6])
    assert torch.equal(
        model_mod.generate_cached(ours, ids, 30), model_mod.generate_naive(ours, ids, 30)
    )
