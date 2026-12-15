"""Correctness spec for the from-scratch model.

These tests are skipped until src/gpt2cpu/model.py exists. They pin the behaviour,
not the internals: logits must match Hugging Face, and every generation strategy
must produce the same greedy tokens as the naive one.

Expected interface (change the tests if the design ends up different):
    GPT2(cfg, state)                       build from load_state() output
    model(ids) -> logits                   ids 1-D, logits (seq_len, vocab_size)
    generate_naive(model, ids, n) -> ids   prompt plus n greedy tokens, 1-D
    generate_cached(model, ids, n) -> ids  same, with a KV-cache
"""

import pytest
import torch

from gpt2cpu.config import TINY
from gpt2cpu.reference import load_reference, reference_greedy, reference_logits
from gpt2cpu.weights import load_state

model_mod = pytest.importorskip("gpt2cpu.model", reason="from-scratch model not written yet")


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
    if not hasattr(model_mod, "generate_cached"):
        pytest.skip("KV-cache not written yet")
    ours, _ = pair
    ids = torch.tensor([9, 2, 6])
    assert torch.equal(
        model_mod.generate_cached(ours, ids, 30), model_mod.generate_naive(ours, ids, 30)
    )
