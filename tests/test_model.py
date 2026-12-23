import pytest
import torch

from gpt2cpu.config import TINY
from gpt2cpu.model import GPT2, generate_cached, generate_naive
from gpt2cpu.weights import random_state


@pytest.fixture(scope="module")
def model():
    return GPT2(TINY, random_state(TINY, seed=3))


def _ids(n, seed=0):
    return torch.randint(0, TINY.vocab_size, (n,), generator=torch.Generator().manual_seed(seed))


def test_logits_shape(model):
    assert model(_ids(10)).shape == (10, TINY.vocab_size)


def test_chunked_prefill_with_cache_matches_one_pass(model):
    # Feeding 12 tokens as 5 + 4 + 3 through the cache must give the same logits as one pass.
    ids = _ids(12)
    full = model(ids)
    cache = model.new_cache()
    parts = [model(chunk, cache) for chunk in ids.split([5, 4, 3])]
    torch.testing.assert_close(torch.cat(parts), full, atol=1e-5, rtol=0)
    assert cache.length == 12


def test_cached_generation_matches_naive_over_long_run(model):
    ids = _ids(4, seed=1)
    n = TINY.n_positions - 4  # fill the whole context
    assert torch.equal(generate_cached(model, ids, n), generate_naive(model, ids, n))


def test_future_tokens_do_not_change_past_logits(model):
    # Causality: appending tokens must not change any earlier position's logits.
    ids = _ids(10)
    torch.testing.assert_close(model(ids[:6]), model(ids)[:6], atol=1e-5, rtol=0)


def test_context_overflow_is_an_error(model):
    with pytest.raises(ValueError, match="n_positions"):
        model(_ids(TINY.n_positions + 1))


def test_cache_overflow_is_an_error(model):
    cache = model.new_cache(max_len=8)
    model(_ids(6), cache)
    with pytest.raises(ValueError, match="cache full"):
        model(_ids(3), cache)


def test_cache_size_is_what_the_formula_says(model):
    cache = model.new_cache(max_len=10)
    # 2 (keys and values) x layers x positions x width x 4 bytes
    assert cache.nbytes() == 2 * TINY.n_layer * 10 * TINY.n_embd * 4
