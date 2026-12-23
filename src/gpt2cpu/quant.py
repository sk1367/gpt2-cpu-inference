"""Two ways to store GPT-2's linear layers as 8-bit integers.

Own int8 (variant C): symmetric, one scale per output channel, weights kept as int8 and
converted back to float inside every matmul. It saves memory but not arithmetic.

PyTorch int8 (variant D): torch.ao dynamic quantisation, which quantises activations on
the fly and runs the matmul with integer kernels (fbgemm on x86, qnnpack on ARM).

Only the transformer blocks are quantised. The token embedding (38.6M of the 124M
parameters) stays fp32 because it doubles as the output layer, where rounding errors
land directly on the logits.
"""

import copy
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from gpt2cpu.model import GPT2


class Int8Linear(nn.Module):
    """A Linear layer whose weight is stored as int8 with a per-output-channel scale."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach()  # (out, in)
        # One scale per output row: a single large weight only costs precision in its own row.
        scale = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
        q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", linear.bias.detach().clone())
        self.in_features, self.out_features = linear.in_features, linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x @ (q * s).T == (x @ q.T) * s because s is per output column, so scale the
        # (T, out) result rather than the (out, in) weight: fewer multiplications.
        return F.linear(x, self.q.to(x.dtype)) * self.scale + self.bias

    def dequantised(self) -> torch.Tensor:
        return self.q.float() * self.scale[:, None]


def _swap_linears(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8Linear(child))
        else:
            _swap_linears(child)


def quantise_own(model: GPT2, inplace: bool = False) -> GPT2:
    """Model with every block Linear replaced by Int8Linear (variant C).

    Works on a copy unless inplace is set; in place avoids holding fp32 and int8 at once.
    """
    q = model if inplace else copy.deepcopy(model)
    _swap_linears(q.h)
    return q.eval()


def _pick_engine() -> str:
    engines = torch.backends.quantized.supported_engines
    for engine in ("x86", "fbgemm", "qnnpack"):
        if engine in engines:
            return engine
    raise RuntimeError(f"no int8 engine available in this PyTorch build: {engines}")


def quantise_torch(model: GPT2, inplace: bool = False) -> GPT2:
    """Model with PyTorch dynamic int8 Linear layers in the blocks (variant D)."""
    torch.backends.quantized.engine = _pick_engine()
    q = model if inplace else copy.deepcopy(model)
    with warnings.catch_warnings():
        # torch.ao.quantization is marked for migration to torchao; it still works and
        # is the stock CPU int8 path, which is what this comparison needs.
        warnings.simplefilter("ignore")
        q.h = torch.ao.quantization.quantize_dynamic(q.h, {nn.Linear}, dtype=torch.qint8)
    return q.eval()
