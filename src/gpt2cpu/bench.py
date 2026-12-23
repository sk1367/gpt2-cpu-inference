"""Speed and memory benchmark for each variant.

Every variant runs in its own Python process, so peak memory is that variant's alone and
no variant warms caches for the next. Inputs are seeded random token ids: greedy decoding
does the same arithmetic whatever the tokens are, so content does not change the timing.

    python -m gpt2cpu bench            # real weights, all variants, writes results/
    python -m gpt2cpu bench --tiny     # random tiny model, seconds, for CI and smoke tests
"""

import argparse
import gc
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from gpt2cpu.config import TINY, GPT2Config
from gpt2cpu.model import GPT2
from gpt2cpu.paths import RESULTS_DIR, WEIGHTS_DIR
from gpt2cpu.stats import environment, memory_mb, summarise, write_results
from gpt2cpu.variants import VARIANTS, Variant, build

DEFAULTS = {
    "prefill_lens": [16, 128, 512],
    "decode_prompt_len": 16,
    "new_tokens": 128,
    "warmup": 3,
    "runs": 10,
}


def model_size_mb(model: torch.nn.Module) -> float:
    """Size of everything the model needs to run, measured by serialising its state dict.

    This counts int8 weights, scales and PyTorch's packed int8 parameters on equal terms.
    """
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def time_prefill(variant: Variant, model: GPT2, ids: torch.Tensor) -> float:
    """One forward pass over the whole prompt, in ms (fills the cache for cached variants)."""
    cache = model.new_cache(len(ids)) if variant.cached else None
    t0 = time.perf_counter()
    model(ids, cache)
    return _ms(t0)


def time_decode(variant: Variant, model: GPT2, ids: torch.Tensor, n: int):
    """Generate n greedy tokens, timing each one. Returns (tokens, per-token ms).

    For cached variants the prompt's prefill happens before the clock starts, so the
    numbers are decode cost only. The naive variant has no separate prefill: each step
    re-reads the whole sequence, which is exactly the cost the chart shows.
    """
    per_token = []
    if variant.cached:
        cache = model.new_cache(len(ids) + n)
        logits = model(ids, cache)
        out = [ids]
        for step in range(n):
            t0 = time.perf_counter()
            if step:  # step 0 uses the prefill logits
                logits = model(out[-1], cache)
            out.append(logits[-1].argmax().view(1))
            per_token.append(_ms(t0))
        return torch.cat(out), per_token

    for _ in range(n):
        t0 = time.perf_counter()
        ids = torch.cat([ids, model(ids)[-1].argmax().view(1)])
        per_token.append(_ms(t0))
    return ids, per_token


def _repeat(fn, warmup: int, runs: int) -> list:
    for _ in range(warmup):
        fn()
    return [fn() for _ in range(runs)]


def run_variant(
    name: str,
    cfg: GPT2Config,
    state: dict[str, torch.Tensor],
    prefill_lens: list[int],
    decode_prompt_len: int,
    new_tokens: int,
    warmup: int,
    runs: int,
    seed: int = 0,
    baseline_mb: float | None = None,
) -> dict:
    """Benchmark one variant in this process and return one results row.

    Memory is resident memory after generating, minus resident memory before the
    weights were loaded (baseline_mb), so it counts the model, its cache and working
    buffers but not the Python and PyTorch runtime. state is cleared once the model is
    built, so the loaded fp32 tensors do not inflate the int8 numbers.
    """
    variant, model = build(name, cfg, state)
    state.clear()
    gc.collect()
    gen = torch.Generator().manual_seed(seed)
    row: dict = {"variant": name, "label": variant.label, "model_mb": model_size_mb(model)}

    row["prefill_ms"] = {}
    for n in prefill_lens:
        ids = torch.randint(0, cfg.vocab_size, (n,), generator=gen)
        row["prefill_ms"][str(n)] = summarise(
            _repeat(lambda ids=ids: time_prefill(variant, model, ids), warmup, runs)
        )

    prompt = torch.randint(0, cfg.vocab_size, (decode_prompt_len,), generator=gen)
    results = _repeat(lambda: time_decode(variant, model, prompt, new_tokens), warmup, runs)
    tokens = results[0][0]
    # The timed loop must produce exactly what the plain generate function does.
    assert torch.equal(tokens, variant.generate(model, prompt, new_tokens)), "timed loop diverged"

    per_run_totals = [sum(t) for _, t in results]
    per_position = list(zip(*(t for _, t in results), strict=True))
    row["decode_total_ms"] = summarise(per_run_totals)
    row["decode_tok_s"] = new_tokens / (row["decode_total_ms"]["median"] / 1000)
    row["per_token_ms"] = [summarise(list(p))["median"] for p in per_position]
    if variant.cached:
        cache = model.new_cache(decode_prompt_len + new_tokens)
        row["kv_cache_mb"] = cache.nbytes() / 2**20
    gc.collect()
    row["process_memory_mb"] = memory_mb()
    if baseline_mb is not None:
        row["memory_mb"] = row["process_memory_mb"] - baseline_mb
    return row


def _load(tiny: bool, weights: Path) -> tuple[GPT2Config, dict[str, torch.Tensor]]:
    if tiny:
        from gpt2cpu.weights import random_state

        return TINY, random_state(TINY, seed=0)
    from gpt2cpu.weights import load_state

    cfg = GPT2Config.from_hf_json(weights / "config.json")
    return cfg, load_state(weights, cfg)


def _worker(args: argparse.Namespace) -> None:
    """Entry point for the per-variant subprocess."""
    torch.set_num_threads(args.threads)
    baseline_mb = memory_mb()  # Python + PyTorch, before any weights are read
    cfg, state = _load(args.tiny, Path(args.weights))
    settings = json.loads(args.settings)
    row = run_variant(args.variant, cfg, state, **settings, baseline_mb=baseline_mb)
    Path(args.out).write_text(json.dumps(row, default=float))


def run_all(
    variants: list[str],
    tiny: bool = False,
    weights: Path = WEIGHTS_DIR,
    threads: int | None = None,
    out_dir: Path = RESULTS_DIR,
    **overrides,
) -> Path:
    """Run each variant in a fresh process, then write the combined results JSON."""
    settings = DEFAULTS | overrides
    if tiny:  # keep within the tiny model's 64-token context and finish in seconds
        settings |= {"prefill_lens": [8, 32], "decode_prompt_len": 8, "new_tokens": 16}
        settings |= {"warmup": 1, "runs": 3} | overrides
    threads = threads or torch.get_num_threads()

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in variants:
            print(f"[bench] {VARIANTS[name].label} ...", flush=True)
            out = Path(tmp) / f"{name}.json"
            cmd = [sys.executable, "-m", "gpt2cpu.bench", "--variant", name, "--out", str(out),
                   "--threads", str(threads), "--weights", str(weights),
                   "--settings", json.dumps(settings)]  # fmt: skip
            if tiny:
                cmd.append("--tiny")
            subprocess.run(cmd, check=True)
            rows.append(json.loads(out.read_text()))
            r = rows[-1]
            print(f"[bench]   {r['decode_tok_s']:.1f} tok/s, {r['model_mb']:.0f} MB weights,"
                  f" {r['memory_mb']:.0f} MB RAM", flush=True)  # fmt: skip

    env = environment() | {"torch_threads": threads, "settings": settings, "tiny": tiny}
    name = "benchmark-tiny.json" if tiny else "benchmark.json"
    return write_results(out_dir / name, rows, env)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="worker process for one variant (use `gpt2cpu bench`)")
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--weights", default=str(WEIGHTS_DIR))
    p.add_argument("--settings", required=True)
    p.add_argument("--tiny", action="store_true")
    _worker(p.parse_args(argv))


if __name__ == "__main__":
    main()
