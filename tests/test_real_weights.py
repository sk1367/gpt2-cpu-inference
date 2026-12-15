"""Checks against the real GPT-2 checkpoint. Run on a laptop after `python -m gpt2cpu download`."""

import pytest
import torch

from gpt2cpu.config import GPT2Config
from gpt2cpu.paths import WEIGHTS_DIR

pytestmark = pytest.mark.weights


@pytest.fixture(scope="module")
def weights_dir():
    if not (WEIGHTS_DIR / "model.safetensors").exists():
        pytest.skip("run `python -m gpt2cpu download weights` first")
    return WEIGHTS_DIR


def test_real_checkpoint_loads(weights_dir):
    from gpt2cpu.weights import load_state

    cfg = GPT2Config.from_hf_json(weights_dir / "config.json")
    assert cfg == GPT2Config()
    state = load_state(weights_dir, cfg)
    assert sum(t.numel() for t in state.values()) == 124_439_808


def test_reference_continues_a_known_prompt(weights_dir):
    from gpt2cpu import tokenizer
    from gpt2cpu.reference import load_reference, reference_greedy

    model = load_reference(weights_dir)
    out = reference_greedy(model, tokenizer.encode("The capital of France is"), 3)
    assert tokenizer.decode(out).startswith("The capital of France is")
    assert torch.isfinite(model(out.unsqueeze(0)).logits).all()
