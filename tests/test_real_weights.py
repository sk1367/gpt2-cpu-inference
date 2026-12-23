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
    with torch.inference_mode():
        assert torch.isfinite(model(out.unsqueeze(0)).logits).all()


def test_from_scratch_logits_match_hf_on_real_weights(weights_dir):
    from gpt2cpu import tokenizer
    from gpt2cpu.model import GPT2
    from gpt2cpu.reference import load_reference, reference_logits
    from gpt2cpu.weights import load_state

    cfg = GPT2Config.from_hf_json(weights_dir / "config.json")
    ours = GPT2(cfg, load_state(weights_dir, cfg))
    ids = tokenizer.encode("Running a language model on a laptop CPU is slow because")
    mine, ref = ours(ids), reference_logits(load_reference(weights_dir), ids)
    # Logits reach about 150 in magnitude, so fp32 rounding alone gives absolute
    # differences around 1e-4 (both implementations are that far from a float64 run).
    torch.testing.assert_close(mine, ref, atol=1e-3, rtol=1e-5)
    assert torch.equal(mine.argmax(-1), ref.argmax(-1))


def test_fp32_variants_match_reference_greedy_text(weights_dir):
    from gpt2cpu import tokenizer
    from gpt2cpu.reference import load_reference, reference_greedy
    from gpt2cpu.variants import VARIANTS, build
    from gpt2cpu.weights import load_state

    cfg = GPT2Config.from_hf_json(weights_dir / "config.json")
    state = load_state(weights_dir, cfg)
    ids = tokenizer.encode("The capital of France is")
    outs = {}
    for name in VARIANTS:
        variant, model = build(name, cfg, state)
        outs[name] = variant.generate(model, ids, 20)
    ref = reference_greedy(load_reference(weights_dir), ids, 20)
    assert torch.equal(outs["naive"], ref)
    assert torch.equal(outs["kv-cache"], ref)
    for name in ("int8-own", "int8-torch"):  # int8 may drift later, but starts the same way
        assert tokenizer.decode(outs[name]).startswith("The capital of France is")
