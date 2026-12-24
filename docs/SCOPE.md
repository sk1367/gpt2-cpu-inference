# Scope and plan

## The question

How much faster and smaller does GPT-2 (124M) text generation get on an ordinary laptop CPU with two standard techniques, a KV-cache and int8 weights, and what does each one cost in output quality?

## Who cares

- Anyone running a language model locally (privacy, no API bill, offline use): latency and memory decide whether it is usable.
- The same trade-offs (speed versus memory versus accuracy) sit behind every production inference system, so the method transfers to larger models.

## The decision it informs

For a given prompt length, output length and memory budget, which configuration should you run, and when is an optimisation not worth it?

## What gets compared

Every row uses the same model written from scratch in PyTorch, loaded with the official GPT-2 weights, with greedy decoding.

| Variant | What changes |
|---|---|
| A. Naive | Recomputes attention over the whole sequence for every new token (fp32) |
| B. KV-cache | Stores each layer's keys and values so each new token only computes its own row (fp32) |
| C. KV-cache + int8 (own) | Weights stored as int8 with one scale per output channel, dequantised during the matmul |
| D. KV-cache + int8 (PyTorch) | PyTorch's built-in dynamic int8 Linear, which uses integer matmul kernels; shows what optimised kernels add on top of C |
| Reference | Hugging Face `transformers` generate, used to check correctness, not as a competitor |

## Metrics

- Prefill latency (ms) at prompt lengths 16, 128 and 512.
- Decode speed (tokens per second) generating 128 tokens, plus per-token latency against position (the main chart: naive slows down as the sequence grows, the cache does not).
- Memory: weight size (MB) and peak process memory (MB).
- Quality: perplexity on the WikiText-2 test set, and greedy-token agreement with variant A over a fixed set of prompts.
- Correctness: fp32 logits match the Hugging Face reference to within 1e-4.

## Measurement rules

- Fixed thread count, laptop on mains power, other apps closed.
- 3 warm-up runs, then 10 timed runs; report the median and the interquartile range.
- The benchmark writes the CPU model, OS, PyTorch version and thread count into the results file automatically.
- Negative results are kept. If own int8 is slower than fp32 (likely, because dequantising costs time), the table says so and the README explains why.

## What done looks like

1. `python -m gpt2cpu.bench` on a fresh clone reproduces the results table and chart.
2. Tests pass locally and in CI (CI uses a tiny random model, so it needs no download).
3. README meets the standard: proof at the top, honest results with limitations, decisions and failures.

## Out of scope

Training or fine-tuning, GPUs, batching, larger GPT-2 sizes (possible stretch: gpt2-medium), speculative decoding, C or Rust rewrites.

## Data and licences

- GPT-2 weights: OpenAI, MIT licence, downloaded from Hugging Face (`openai-community/gpt2`) by `python -m gpt2cpu download`, never committed.
- WikiText-2: Salesforce, CC BY-SA 3.0, downloaded by script, never committed.

## Plan

| Session | Stage | Output |
|---|---|---|
| 1 | Scope | This plan, repo skeleton, CI |
| 2 | Data | Weight download and loader, tokenizer, Hugging Face reference running on the laptop |
| 3 | Baseline | From-scratch forward pass matching Hugging Face logits; naive generation; first timings |
| 4 | Iterate | KV-cache, with tests that it gives identical tokens to naive |
| 5 | Iterate | Own int8, PyTorch int8, perplexity |
| 6 | Ship | Benchmark command, chart, README results, pinned (done 2026-12-23) |
| 7 | Write-up | Results section, LinkedIn post |
