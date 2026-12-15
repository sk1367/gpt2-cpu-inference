import pytest
import torch

from gpt2cpu.config import TINY


@pytest.fixture(scope="session")
def tiny_hf_dir(tmp_path_factory):
    """A randomly initialised Hugging Face GPT-2 with the TINY shape, saved as safetensors.

    It stands in for the real 550 MB checkpoint, so loader and reference tests run offline.
    """
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    hf_cfg = transformers.GPT2Config(
        vocab_size=TINY.vocab_size,
        n_positions=TINY.n_positions,
        n_embd=TINY.n_embd,
        n_layer=TINY.n_layer,
        n_head=TINY.n_head,
        layer_norm_epsilon=TINY.layer_norm_eps,
    )
    model = transformers.GPT2LMHeadModel(hf_cfg).eval()
    out = tmp_path_factory.mktemp("tiny_gpt2")
    model.save_pretrained(out, safe_serialization=True)
    return out
