import torch
from torch import nn

from gpt2cpu.bench import model_size_mb
from gpt2cpu.config import TINY
from gpt2cpu.model import GPT2
from gpt2cpu.quant import Int8Linear, quantise_own, quantise_torch
from gpt2cpu.weights import random_state


def _linear(seed=0):
    torch.manual_seed(seed)
    return nn.Linear(64, 32)


def test_int8_weights_are_int8_with_one_scale_per_output_row():
    q = Int8Linear(_linear())
    assert q.q.dtype == torch.int8 and q.q.shape == (32, 64)
    assert q.scale.shape == (32,)
    assert q.q.abs().max() <= 127


def test_rounding_error_is_at_most_half_a_step():
    lin = _linear()
    q = Int8Linear(lin)
    err = (q.dequantised() - lin.weight).abs()
    assert (err <= q.scale[:, None] / 2 + 1e-7).all()


def test_int8_linear_output_close_to_fp32():
    lin = _linear()
    x = torch.randn(5, 64)
    out, ref = Int8Linear(lin)(x), lin(x)
    assert ((out - ref).norm() / ref.norm()) < 0.01


def test_one_outlier_only_costs_precision_in_its_own_row():
    lin = _linear()
    with torch.no_grad():
        lin.weight[0, 0] = 100.0  # a huge weight in row 0
    q = Int8Linear(lin)
    err = (q.dequantised() - lin.weight).abs()
    assert err[1:].max() < 0.01  # every other row keeps its fine scale


def _model():
    return GPT2(TINY, random_state(TINY, seed=1))


def test_quantise_own_keeps_embeddings_fp32_and_shrinks_blocks():
    m = _model()
    q = quantise_own(m)
    assert q.wte.weight.dtype == torch.float32
    assert isinstance(q.h[0].attn.c_attn, Int8Linear)
    assert isinstance(m.h[0].attn.c_attn, nn.Linear)  # the original is untouched
    assert model_size_mb(q) < model_size_mb(m)


def test_both_int8_models_stay_close_to_fp32():
    m = _model()
    ids = torch.arange(20)
    ref = m(ids)
    for q in (quantise_own(m), quantise_torch(m)):
        rel = (q(ids) - ref).norm() / ref.norm()
        assert rel < 0.05


def test_torch_per_channel_uses_per_channel_scales():
    q = quantise_torch(_model(), per_channel=True)
    assert "per_channel" in str(q.h[0].attn.c_attn.weight().qscheme())
    d = quantise_torch(_model())
    assert "per_tensor" in str(d.h[0].attn.c_attn.weight().qscheme())
