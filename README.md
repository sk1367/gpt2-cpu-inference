# gpt2-cpu-inference

GPT-2 (124M) written from scratch in PyTorch and made faster on an ordinary laptop CPU with a KV-cache and int8 weights, with every change measured against a naive baseline and checked against Hugging Face.

[![CI](https://github.com/sk1367/gpt2-cpu-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/sk1367/gpt2-cpu-inference/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)

> **Status:** work in progress. The loader, reference model, tests and tooling are done; the from-scratch model, KV-cache and int8 variants are being written now. The latency chart and results table will sit here once the benchmarks run. See [Roadmap](#roadmap).

<!-- When the benchmark runs: replace the status note above with
![Per-token latency by position](docs/img/latency_by_position.png)
and one sentence on what it shows. -->

## The problem

Running a language model locally avoids API costs and keeps data on your own machine, but on a CPU it is often too slow or too large to be useful. Two standard fixes are caching attention keys and values (so each new token does a fixed amount of work) and storing weights as 8-bit integers (so the model takes a quarter of the memory). This project measures how much each one helps on a normal laptop, and what each costs in output quality.

The decision it informs: for a given prompt length, output length and memory budget, which configuration should you run, and when is an optimisation not worth it?

## Quickstart

Requires Python 3.11+ and about 1 GB of free disk.

```bash
git clone https://github.com/sk1367/gpt2-cpu-inference.git
cd gpt2-cpu-inference
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip                     # older pip rejects some package names
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

pytest -m "not weights"           # offline tests on a tiny random model, a few seconds
python -m gpt2cpu download        # GPT-2 weights (~550 MB) and WikiText-2 into git-ignored folders
pytest -m weights                 # checks against the real checkpoint
python -m gpt2cpu generate "The capital of France is" --max-new-tokens 20
python -m gpt2cpu env             # the machine details recorded with every result
```

No API keys or accounts are needed.

## How it works

```mermaid
flowchart LR
    W[weights/gpt2<br/>safetensors] --> L[weights.load_state<br/>checks names and shapes]
    L --> A[A. naive]
    L --> B[B. KV-cache]
    L --> C[C. KV-cache + own int8]
    L --> D[D. KV-cache + PyTorch int8]
    W --> R[Hugging Face reference]
    A & B & C & D --> T[timing + perplexity]
    R -. correctness tests .-> A
    T --> J[results/*.json] --> P[chart + table]
```

| Variant | What changes |
|---|---|
| A. Naive | Recomputes attention over the whole sequence for every new token (fp32) |
| B. KV-cache | Stores each layer's keys and values, so each new token only computes its own row (fp32) |
| C. KV-cache + int8 (own) | Weights stored as int8 with one scale per output channel, dequantised during the matmul |
| D. KV-cache + int8 (PyTorch) | PyTorch's built-in dynamic int8 Linear, which uses integer matmul kernels |
| Reference | Hugging Face `transformers`, used only to check correctness |

Every variant uses greedy decoding, so any two that are correct must produce exactly the same tokens. The tests enforce that.

```
src/gpt2cpu/
  config.py      model shape (GPT-2 small, plus a tiny config for tests)
  weights.py     safetensors loader with name and shape checks
  reference.py   Hugging Face model used as ground truth
  tokenizer.py   GPT-2 BPE via tiktoken
  stats.py       median and IQR, machine details, results JSON
  plot.py        latency-by-position chart
  download.py    weights and WikiText-2 download
  __main__.py    command line (download, generate, env, plot)
tests/           offline tests on a tiny random model; `-m weights` for the real one
docs/SCOPE.md    question, metrics, measurement rules and plan
```

## Results

Pending: the benchmark has not been run yet. Each variant will report:

| Metric | How it is measured |
|---|---|
| Prefill latency (ms) | prompt lengths 16, 128 and 512 |
| Decode speed (tokens/s) | 128 new tokens; also per-token latency against position |
| Memory (MB) | weight size and peak process memory |
| Quality | WikiText-2 test perplexity; greedy-token agreement with variant A |
| Correctness | fp32 logits within 1e-4 of Hugging Face |

Measurement rules: fixed thread count, laptop on mains power, 3 warm-up runs then 10 timed runs, median and interquartile range reported. Each results file records the CPU, OS, PyTorch version and thread count. Negative results stay in the table.

**Limitations (known in advance):** one machine, batch size 1, greedy decoding only, GPT-2 small only. Speed-ups on a different CPU (especially Apple silicon versus x86) may differ.

## Decisions

- **Write the model from scratch instead of patching Hugging Face**, so each optimisation is a from-scratch implementation that can be isolated and tested.
- **Hugging Face as a test oracle, not a competitor**, because matching its logits to 1e-4 is the cheapest proof the from-scratch model is right.
- **A from-scratch int8 scheme and PyTorch's built-in int8 side by side**, to separate the effect of smaller weights (C) from the effect of integer matmul kernels (D).
- **Per-output-channel scales for int8**, because one scale per tensor lets a single large weight crush the precision of all the others.
- **Median and IQR, not mean and standard deviation**, because one slow run caused by the operating system should not move the headline number.
- **CI on a tiny random model**, so tests run in seconds without downloading 550 MB; real-weight tests are marked and run locally.
- **Weights loaded with shape checks**, so a bad download fails at load time rather than as wrong text later.

## What failed

Nothing yet. Failed approaches will be listed here with the reason, as they are in [DEVLOG.md](DEVLOG.md).

## Roadmap

- [x] Scope, metrics and measurement rules ([docs/SCOPE.md](docs/SCOPE.md))
- [x] Weight loader, tokenizer, Hugging Face reference, CLI, CI
- [ ] From-scratch forward pass matching Hugging Face logits (variant A)
- [ ] KV-cache with identical tokens to naive (variant B)
- [ ] Own int8 and PyTorch int8 (variants C and D)
- [ ] Timing harness and perplexity on WikiText-2
- [ ] Results table, latency chart, write-up
- [ ] Stretch: GPT-2 medium (355M)

## Data, licences and credits

- GPT-2 weights: OpenAI, MIT licence, from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2). Downloaded by script, never committed.
- WikiText-2: Salesforce, CC BY-SA 3.0. Downloaded by script, never committed. Details in [data/README.md](data/README.md).
- Code: MIT, see [LICENSE](LICENSE).
- The architecture follows Radford et al., *Language Models are Unsupervised Multitask Learners* (2019).
