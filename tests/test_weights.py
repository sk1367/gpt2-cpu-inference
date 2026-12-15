import pytest
import torch
from safetensors.torch import save_file

from gpt2cpu.config import TINY
from gpt2cpu.weights import expected_shapes, load_state


def test_expected_shapes_count_gpt2_small_parameters():
    # 124,439,808 is GPT-2 small's parameter count (lm_head is tied, so not counted twice).
    from gpt2cpu.config import GPT2Config

    total = sum(torch.Size(s).numel() for s in expected_shapes(GPT2Config()).values())
    assert total == 124_439_808


def test_loads_hf_checkpoint_and_strips_prefix(tiny_hf_dir):
    state = load_state(tiny_hf_dir, TINY)
    assert state.keys() == expected_shapes(TINY).keys()
    assert all(t.dtype == torch.float32 for t in state.values())


def test_conv1d_weights_are_in_by_out(tiny_hf_dir):
    state = load_state(tiny_hf_dir, TINY)
    assert state["h.0.attn.c_attn.weight"].shape == (TINY.n_embd, 3 * TINY.n_embd)


def test_missing_tensor_fails_loudly(tiny_hf_dir, tmp_path):
    state = load_state(tiny_hf_dir, TINY)
    del state["h.1.mlp.c_fc.bias"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing h.1.mlp.c_fc.bias"):
        load_state(tmp_path, TINY)


def test_wrong_shape_fails_loudly(tiny_hf_dir, tmp_path):
    state = load_state(tiny_hf_dir, TINY)
    state["ln_f.bias"] = torch.zeros(TINY.n_embd + 1)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="ln_f.bias"):
        load_state(tmp_path, TINY)
