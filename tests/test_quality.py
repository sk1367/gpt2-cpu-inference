import math

import pytest
import torch

from gpt2cpu.config import TINY
from gpt2cpu.quality import perplexity, run_quality, token_agreement
from gpt2cpu.weights import random_state


class Uniform:
    """A model that is equally unsure about every token: its perplexity is the vocab size."""

    def __call__(self, ids):
        return torch.zeros(len(ids), 50)


def test_uniform_model_perplexity_equals_vocab_size():
    ids = torch.randint(0, 50, (300,))
    out = perplexity(Uniform(), ids, window=64, stride=32)
    assert math.isclose(out["perplexity"], 50, rel_tol=1e-5)


def test_overlapping_windows_score_every_token_after_the_first_once():
    ids = torch.randint(0, 50, (300,))
    for window, stride in [(64, 32), (100, 7), (1024, 512)]:
        assert perplexity(Uniform(), ids, window=window, stride=stride)["tokens_scored"] == 299


def test_non_overlapping_windows_skip_each_windows_first_token():
    # With stride == window, the first token of every window has no context to predict it
    # from, so it is never scored: 300 tokens in windows of 64 leave 300 - 5 = 295.
    ids = torch.randint(0, 50, (300,))
    assert perplexity(Uniform(), ids, window=64, stride=64)["tokens_scored"] == 295


def test_token_agreement():
    a = torch.tensor([1, 2, 3, 4, 5])
    b = torch.tensor([1, 2, 3, 9, 5])
    out = token_agreement(a, b, prompt_len=2)
    assert out["match_rate"] == pytest.approx(2 / 3)
    assert out["first_divergence"] == 1
    assert token_agreement(a, a, 2)["first_divergence"] is None


def test_run_quality_rows():
    state = random_state(TINY, seed=2)
    text = torch.randint(0, TINY.vocab_size, (200,))
    prompts = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
    rows = {r["variant"]: r for r in run_quality(TINY, state, text, prompts, new_tokens=8)}
    assert set(rows) == {"naive", "kv-cache", "int8-own", "int8-torch", "int8-torch-pc"}
    assert rows["kv-cache"]["prompts_identical_to_naive"] == 2
    assert rows["kv-cache"]["perplexity"] == rows["naive"]["perplexity"]
    assert rows["kv-cache"]["max_logit_diff_vs_naive"] < 1e-4
