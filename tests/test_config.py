import pytest

from gpt2cpu.config import TINY, GPT2Config


def test_default_is_gpt2_small():
    cfg = GPT2Config()
    assert (cfg.n_layer, cfg.n_head, cfg.n_embd) == (12, 12, 768)
    assert cfg.head_dim == 64


def test_tiny_config_heads_divide_width():
    assert TINY.n_embd % TINY.n_head == 0


def test_rejects_width_not_divisible_by_heads():
    with pytest.raises(ValueError):
        GPT2Config(n_embd=10, n_head=3)


def test_reads_hf_config(tiny_hf_dir):
    assert GPT2Config.from_hf_json(tiny_hf_dir / "config.json") == TINY
