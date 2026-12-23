"""Why does an int8 scheme lose quality? Per-layer weight and activation statistics.

For every Linear layer in the blocks this measures:
- weight error with one scale per matrix versus one scale per output channel, and
- how extreme the layer's inputs are: the largest absolute activation divided by the
  median absolute activation. Dynamic int8 gives each input row one scale, so a few very
  large values force every other value in that row into a handful of int8 levels.
"""

import torch
from torch import nn

from gpt2cpu.model import GPT2


def _int8_error(w: torch.Tensor, per_channel: bool) -> float:
    """Relative Frobenius error of symmetric int8 rounding of w."""
    amax = w.abs().amax(dim=1, keepdim=True) if per_channel else w.abs().max()
    scale = amax.clamp(min=1e-12) / 127
    deq = torch.round(w / scale).clamp(-127, 127) * scale
    return ((deq - w).norm() / w.norm()).item()


def _act_int8_error(x: torch.Tensor) -> float:
    """Relative error of quantising each row of x to int8 with its own scale."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127
    deq = torch.round(x / scale).clamp(-127, 127) * scale
    return ((deq - x).norm() / x.norm()).item()


@torch.inference_mode()
def layer_stats(model: GPT2, ids: torch.Tensor) -> list[dict]:
    inputs: dict[str, torch.Tensor] = {}

    def keep_input(name: str):
        def hook(module, args, output):  # returns None, so the output is left unchanged
            inputs[name] = args[0]

        return hook

    hooks = [
        mod.register_forward_hook(keep_input(name))
        for name, mod in model.h.named_modules()
        if isinstance(mod, nn.Linear)
    ]
    model(ids)
    for h in hooks:
        h.remove()

    rows = []
    for name, mod in model.h.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        x = inputs[name]
        absx = x.abs()
        rows.append({
            "layer": f"h.{name}",
            "weight_err_per_tensor": _int8_error(mod.weight, per_channel=False),
            "weight_err_per_channel": _int8_error(mod.weight, per_channel=True),
            "act_absmax": absx.max().item(),
            "act_outlier_ratio": (absx.max() / absx.median().clamp(min=1e-12)).item(),
            "act_err_int8": _act_int8_error(x),
        })  # fmt: skip
    return rows


def summary(rows: list[dict]) -> str:
    worst = sorted(rows, key=lambda r: r["act_err_int8"], reverse=True)[:6]
    lines = [
        "layer | weight err (per-tensor) | weight err (per-channel) | input absmax | "
        "input max/median | input int8 err",
        "---|---|---|---|---|---",
    ]
    for r in worst:
        lines.append(
            f"{r['layer']} | {r['weight_err_per_tensor']:.2%} | {r['weight_err_per_channel']:.2%} |"
            f" {r['act_absmax']:.1f} | {r['act_outlier_ratio']:.0f} | {r['act_err_int8']:.2%}"
        )
    mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    lines.append(
        f"mean over {len(rows)} layers | {mean('weight_err_per_tensor'):.2%} |"
        f" {mean('weight_err_per_channel'):.2%} | | | {mean('act_err_int8'):.2%}"
    )
    return "\n".join(lines)
