"""Load the official GPT-2 weights into a plain dict of tensors.

The keys keep Hugging Face's names without the "transformer." prefix, for example
"h.0.attn.c_attn.weight". Watch out: GPT-2 stores its linear layers as Conv1D, so
those weight matrices are (in_features, out_features), the transpose of nn.Linear.
The loader leaves them as they are; the model decides how to use them.
"""

from pathlib import Path

import torch
from safetensors.torch import load_file

from gpt2cpu.config import GPT2Config

# Causal-mask buffers that some checkpoints save alongside the weights. They are not parameters.
_SKIP_SUFFIXES = (".attn.bias", ".attn.masked_bias")


def expected_shapes(cfg: GPT2Config) -> dict[str, tuple[int, ...]]:
    """Every parameter GPT-2 needs, with its shape, for a given config."""
    d, hidden = cfg.n_embd, 4 * cfg.n_embd
    shapes: dict[str, tuple[int, ...]] = {
        "wte.weight": (cfg.vocab_size, d),
        "wpe.weight": (cfg.n_positions, d),
        "ln_f.weight": (d,),
        "ln_f.bias": (d,),
    }
    for i in range(cfg.n_layer):
        p = f"h.{i}."
        shapes |= {
            p + "ln_1.weight": (d,),
            p + "ln_1.bias": (d,),
            p + "attn.c_attn.weight": (d, 3 * d),
            p + "attn.c_attn.bias": (3 * d,),
            p + "attn.c_proj.weight": (d, d),
            p + "attn.c_proj.bias": (d,),
            p + "ln_2.weight": (d,),
            p + "ln_2.bias": (d,),
            p + "mlp.c_fc.weight": (d, hidden),
            p + "mlp.c_fc.bias": (hidden,),
            p + "mlp.c_proj.weight": (hidden, d),
            p + "mlp.c_proj.bias": (d,),
        }
    return shapes


def load_state(path: str | Path, cfg: GPT2Config) -> dict[str, torch.Tensor]:
    """Read a .safetensors file (or a folder holding model.safetensors) and check every shape.

    Raises ValueError listing any missing, unexpected or wrongly shaped tensors, so a bad
    download fails loudly here rather than as a silent wrong answer later.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "model.safetensors"
    raw = load_file(str(path))

    state = {}
    for key, tensor in raw.items():
        key = key.removeprefix("transformer.")
        if key.endswith(_SKIP_SUFFIXES) or key == "lm_head.weight":
            continue  # lm_head is tied to wte in GPT-2, so it carries no extra information
        state[key] = tensor.float()

    want = expected_shapes(cfg)
    problems = [f"missing {k}" for k in want.keys() - state.keys()]
    problems += [f"unexpected {k}" for k in state.keys() - want.keys()]
    problems += [
        f"{k}: expected {want[k]}, got {tuple(state[k].shape)}"
        for k in want.keys() & state.keys()
        if tuple(state[k].shape) != want[k]
    ]
    if problems:
        raise ValueError("Weights do not match the config:\n  " + "\n  ".join(sorted(problems)))
    return state


def random_state(cfg: GPT2Config, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights with the right names and shapes, for tests and the --tiny benchmark."""
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for key, shape in expected_shapes(cfg).items():
        if key.endswith("ln_1.weight") or key.endswith("ln_2.weight") or key == "ln_f.weight":
            state[key] = torch.ones(shape)
        elif key.endswith(".bias"):
            state[key] = torch.zeros(shape)
        else:
            state[key] = torch.randn(shape, generator=gen) * 0.02  # GPT-2's init scale
    return state
