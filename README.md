# gpt2-cpu-inference

GPT-2 written from scratch in PyTorch, then made faster on a laptop CPU with a KV-cache and int8 weights, with every change measured against a naive baseline.

> Status: in progress. The plan is in [docs/SCOPE.md](docs/SCOPE.md); results will appear here once the benchmarks run.

## The problem

Running a language model locally avoids API costs and keeps data private, but on a CPU the model is often too slow or too large to be useful. This project measures how much two standard techniques help on ordinary hardware, and what each costs in output quality.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -m "not weights"
```

## Results

To come: prefill latency, decode tokens per second, memory and perplexity for each variant.

## Decisions

- Write the model from scratch instead of patching Hugging Face, so each optimisation is isolated and testable.
- Compare a hand-written int8 scheme with PyTorch's built-in one, to separate the effect of smaller weights from the effect of integer kernels.

## Data and licence

GPT-2 weights (OpenAI, MIT) and WikiText-2 (CC BY-SA 3.0) are downloaded by script and never committed. Code is MIT licensed.
