import torch

from gpt2cpu.config import TINY
from gpt2cpu.reference import load_reference, reference_greedy, reference_logits


def test_reference_logits_shape(tiny_hf_dir):
    model = load_reference(tiny_hf_dir)
    ids = torch.tensor([1, 2, 3, 4])
    assert reference_logits(model, ids).shape == (4, TINY.vocab_size)


def test_reference_greedy_is_deterministic_and_matches_argmax(tiny_hf_dir):
    model = load_reference(tiny_hf_dir)
    ids = torch.tensor([5, 6, 7])
    out = reference_greedy(model, ids, max_new_tokens=6)
    assert len(out) == 3 + 6
    assert torch.equal(out, reference_greedy(model, ids, max_new_tokens=6))
    # The first new token must be the argmax of the last prompt position.
    assert out[3] == reference_logits(model, ids)[-1].argmax()
