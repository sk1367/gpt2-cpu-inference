"""Output quality: perplexity on WikiText-2 and greedy-token agreement between variants."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from gpt2cpu.model import GPT2

# Fixed prompts for the agreement check: a spread of topics and styles.
AGREEMENT_PROMPTS = [
    "The capital of France is",
    "In 1905, Albert Einstein published",
    "The best way to learn a programming language is",
    "Once upon a time, in a small village by the sea,",
    "def fibonacci(n):",
    "The Bank of England raised interest rates because",
    "Photosynthesis is the process by which",
    "London Underground trains are delayed today due to",
    "The main difference between a list and a tuple in Python is",
    "To make a cup of tea, first",
]


@torch.inference_mode()
def perplexity(
    model: GPT2,
    ids: torch.Tensor,
    window: int = 1024,
    stride: int = 512,
    max_tokens: int | None = None,
    progress: bool = False,
) -> dict[str, float]:
    """Sliding-window perplexity over a long 1-D token sequence.

    Each window is window tokens long and moves on by stride, so every scored token has
    at least window - stride tokens of context. Only the tokens not already scored by the
    previous window count towards the loss. This is the standard GPT-2 evaluation; with
    stride = window it becomes the cheaper but harsher non-overlapping version.
    """
    if max_tokens is not None:
        ids = ids[:max_tokens]
    nll_sum, n_scored, prev_end = 0.0, 0, 0
    starts = range(0, len(ids) - 1, stride)
    for k, start in enumerate(starts):
        end = min(start + window, len(ids))
        chunk = ids[start:end]
        logits = model(chunk)
        # Predict token t+1 from position t; score only the targets beyond prev_end.
        targets = chunk[1:]
        first_new = max(prev_end - start - 1, 0)
        loss = F.cross_entropy(logits[:-1][first_new:], targets[first_new:], reduction="sum")
        nll_sum += loss.item()
        n_scored += len(targets) - first_new
        prev_end = end
        if progress and k % 50 == 0:
            print(f"  window {k + 1}/{len(starts)}  running ppl {math.exp(nll_sum / n_scored):.2f}")
        if end == len(ids):
            break
    return {"perplexity": math.exp(nll_sum / n_scored), "tokens_scored": n_scored}


def wikitext_ids(path: str | Path) -> torch.Tensor:
    from gpt2cpu import tokenizer

    return tokenizer.encode(Path(path).read_text(encoding="utf-8"))


def token_agreement(a: torch.Tensor, b: torch.Tensor, prompt_len: int) -> dict[str, float]:
    """How closely two greedy continuations of the same prompt match.

    match_rate: share of generated positions where the tokens are equal.
    first_divergence: index of the first different generated token (None if identical).
    Once two greedy runs differ, the rest usually differs too, so first_divergence is
    the more telling number.
    """
    ga, gb = a[prompt_len:], b[prompt_len:]
    same = ga == gb
    diverge = (~same).nonzero()
    return {
        "match_rate": same.float().mean().item(),
        "first_divergence": int(diverge[0]) if len(diverge) else None,
    }


def run_quality(
    cfg,
    state: dict[str, torch.Tensor],
    text_ids: torch.Tensor,
    prompts: list[torch.Tensor],
    new_tokens: int = 32,
    max_tokens: int | None = None,
    reference=None,
    progress: bool = False,
    variants: list[str] | None = None,
) -> list[dict]:
    """Perplexity, agreement with variant A and logit error for every variant.

    A and B share weights and differ only in how generation runs, so B's row reports its
    own agreement with A (it should be exact) and reuses A's perplexity.
    """
    from gpt2cpu.variants import VARIANTS, build

    base = GPT2(cfg, state)
    naive_out = [VARIANTS["naive"].generate(base, p, new_tokens) for p in prompts]
    window = min(1024, cfg.n_positions)  # 1024 for GPT-2; smaller for the tiny test model
    probe = text_ids[: min(256, window)]
    base_logits = base(probe)

    rows, ppl_cache = [], {}
    for name, variant in VARIANTS.items():
        if variants is not None and name not in variants:
            continue
        if progress:
            print(f"[quality] {variant.label}", flush=True)
        _, model = build(name, cfg, state)
        weights_key = "fp32" if name in ("naive", "kv-cache") else name
        if weights_key not in ppl_cache:
            ppl_cache[weights_key] = perplexity(
                model, text_ids, window, window // 2, max_tokens, progress
            )
        agree = [
            token_agreement(variant.generate(model, p, new_tokens), ref, len(p))
            for p, ref in zip(prompts, naive_out, strict=True)
        ]
        rows.append({
            "variant": name,
            "label": variant.label,
            **ppl_cache[weights_key],
            "max_logit_diff_vs_naive": (model(probe) - base_logits).abs().max().item(),
            "match_rate_vs_naive": sum(a["match_rate"] for a in agree) / len(agree),
            "prompts_identical_to_naive": sum(a["first_divergence"] is None for a in agree),
            "n_prompts": len(agree),
        })  # fmt: skip

    if reference is not None:
        from gpt2cpu.reference import reference_logits

        ref_logits = reference_logits(reference, probe)
        hf_diff = (base_logits - ref_logits).abs().max().item()
        for r in rows:
            if r["variant"] in ("naive", "kv-cache"):
                r["max_logit_diff_vs_hf"] = hf_diff
        if progress:
            print("[quality] Hugging Face reference", flush=True)

        class _HF:  # adapts the reference to the (ids) -> logits call perplexity() expects
            def __call__(self, ids):
                return reference_logits(reference, ids)

        rows.append({
            "variant": "reference",
            "label": "Hugging Face reference",
            **perplexity(_HF(), text_ids, window, window // 2, max_tokens, progress),
        })  # fmt: skip
    return rows
