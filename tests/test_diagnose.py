import torch

from gpt2cpu.config import TINY
from gpt2cpu.diagnose import _int8_error, layer_stats, summary
from gpt2cpu.model import GPT2
from gpt2cpu.weights import random_state


def test_per_channel_beats_per_tensor_when_one_row_has_an_outlier():
    w = torch.randn(16, 32) * 0.02
    w[0, 0] = 5.0
    assert _int8_error(w, per_channel=True) < _int8_error(w, per_channel=False)


def test_layer_stats_covers_every_linear():
    rows = layer_stats(GPT2(TINY, random_state(TINY)), torch.arange(20))
    assert len(rows) == 4 * TINY.n_layer  # c_attn, attn c_proj, c_fc, mlp c_proj
    assert "mean over" in summary(rows)
