from gpt2cpu.config import TINY, GPT2Config


def test_default_is_gpt2_small():
    cfg = GPT2Config()
    assert (cfg.n_layer, cfg.n_head, cfg.n_embd) == (12, 12, 768)
    assert cfg.head_dim == 64


def test_tiny_config_heads_divide_width():
    assert TINY.n_embd % TINY.n_head == 0
