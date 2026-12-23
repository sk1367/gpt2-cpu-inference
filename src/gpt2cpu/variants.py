"""The four configurations being compared, built from one set of fp32 weights."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from gpt2cpu.config import GPT2Config
from gpt2cpu.model import GPT2, generate_cached, generate_naive
from gpt2cpu.quant import quantise_own, quantise_torch


@dataclass(frozen=True)
class Variant:
    name: str
    label: str
    cached: bool  # does generation use the KV-cache?
    build: Callable[[GPT2], GPT2]  # fresh fp32 model -> model for this variant (may reuse it)

    def generate(self, model: GPT2, ids: torch.Tensor, n: int) -> torch.Tensor:
        return (generate_cached if self.cached else generate_naive)(model, ids, n)


def _same(model: GPT2) -> GPT2:
    return model


def _own(model: GPT2) -> GPT2:
    return quantise_own(model, inplace=True)


def _torch(model: GPT2) -> GPT2:
    return quantise_torch(model, inplace=True)


def _torch_pc(model: GPT2) -> GPT2:
    return quantise_torch(model, inplace=True, per_channel=True)


VARIANTS: dict[str, Variant] = {
    v.name: v
    for v in [
        Variant("naive", "A. naive fp32", cached=False, build=_same),
        Variant("kv-cache", "B. KV-cache fp32", cached=True, build=_same),
        Variant("int8-own", "C. KV-cache + own int8", cached=True, build=_own),
        Variant("int8-torch", "D. KV-cache + PyTorch int8", cached=True, build=_torch),
        Variant(
            "int8-torch-pc", "E. KV-cache + PyTorch int8, per-channel", cached=True, build=_torch_pc
        ),
    ]
}


def build(name: str, cfg: GPT2Config, state: dict[str, torch.Tensor]) -> tuple[Variant, GPT2]:
    variant = VARIANTS[name]
    return variant, variant.build(GPT2(cfg, state))
