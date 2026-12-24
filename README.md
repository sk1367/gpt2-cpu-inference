# gpt2-cpu-inference

GPT-2 (124M) implemented from scratch in PyTorch and benchmarked on an ordinary laptop CPU: a KV-cache makes text generation **9.2x faster with identical output**, and int8 weights halve the model's size, at a cost that depends entirely on how the rounding is done.

[![CI](https://github.com/sk1367/gpt2-cpu-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/sk1367/gpt2-cpu-inference/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)

![Time per generated token against sequence length](docs/img/latency_by_position.png)

Without a cache (A), every new token re-reads the whole sequence, so each one is slower than the last. With a cache (B to E), each token costs about the same however long the text gets.

## The problem

Running a language model locally avoids API costs and keeps data on your own machine, but on a CPU it is often too slow or too large to be useful. Two standard fixes are caching attention keys and values (so each new token does a fixed amount of work) and storing weights as 8-bit integers (so the weights take a quarter of the space). This project measures how much each one helps on a normal laptop, and what each costs in output quality.

The decision it informs: for a given memory budget, which configuration should you run, and when is an optimisation not worth it?

## Results

Surface Pro 7: Intel Core i7-1065G7 (4 cores, 8 threads), 16 GB RAM, Windows 11, PyTorch 2.16 (CPU), 4 threads. Speed is the median of 10 runs after 3 warm-ups, generating 128 tokens after a 16-token prompt. Perplexity is on the full WikiText-2 test set (283,286 tokens, 1,024-token windows, stride 512).

| Variant | Decode (tokens/s) | vs naive | Prefill 512 tokens (ms) | Weights (MB) | RAM used (MB) | WikiText-2 perplexity | Same greedy output as A |
|---|---|---|---|---|---|---|---|
| A. Naive, fp32 | 3.0 | 1.0x | 1,932 | 475 | 570 | 24.85 | 10/10 prompts |
| **B. KV-cache, fp32** | **27.9** | **9.2x** | 1,910 | 475 | 566 | **24.85** | **10/10 prompts** |
| C. KV-cache + int8 (per-channel, dequantised) | 10.2 | 3.4x | 2,063 | 232 | 385 | 24.86 | 7/10 prompts (89% of tokens) |
| D. KV-cache + PyTorch int8 (default) | 34.1 | 11.2x | 1,203 | 232 | 321 | 56.06 | 0/10 prompts (6% of tokens) |
| E. KV-cache + PyTorch int8 (per-channel) | 33.3 | 11.0x | 1,338 | 233 | 322 | 37.38 | 0/10 prompts (8% of tokens) |
| Hugging Face `transformers` | | | | | | 24.85 | |

![Decode speed and model size by variant](docs/img/speed_and_size.png)

**What this says**

1. **The KV-cache is a free 9x.** Same weights, same tokens, same perplexity; only the wasted work goes. It changes decode cost per token from growing with the sequence to roughly constant.
2. **int8 with per-channel scales keeps quality** (24.86 against 24.85) **but this version is slower**, because it converts the int8 weights back to float for every matmul. It saves memory, not time.
3. **PyTorch's stock int8 is the fastest but more than doubles perplexity.** Its default uses one scale per weight matrix; GPT-2's weights have outliers (the worst layer, `h.3.mlp.c_proj`, rounds with 42% error per-tensor against 2% per-channel). Switching to per-channel scales (E) recovers part of the loss (56.1 to 37.4). Since C and E share the same weight scheme, the remaining gap most likely comes from PyTorch also rounding each layer's *inputs* to int8, where some GPT-2 layers see inputs over 600x their median size. This last step is an inference from the per-layer statistics (`python -m gpt2cpu diagnose`), not yet tested in isolation.
4. **Recommendation for this laptop:** run B. If memory is the constraint, C halves the weights with no measurable quality loss; D and E are not worth their quality cost for GPT-2.

**Correctness:** the from-scratch fp32 model matches Hugging Face to within 5.8e-4 on logits of magnitude up to about 150 (relative error under 1e-6), gives the same top token at every position tested, and the same perplexity to four significant figures.

**Limitations:** one machine; batch size 1; greedy decoding only; GPT-2 small only. Some background apps (Notion, Wispr Flow, OneDrive; CPU 17 to 22% busy) were open during the final speed run; the middle half of runs varied by under 2% of the median for A to D and 4.8% for E. A first, noisier run gave the same ranking. Short-prompt prefill timings (16 tokens) were inconsistent between runs, so they are kept in [results/RESULTS.md](results/RESULTS.md) but left out of the table above. RAM used excludes the Python and PyTorch runtime itself. Raw numbers: [results/](results/).

## Quickstart

Requires Python 3.11+ and about 1 GB of free disk. No API keys or accounts.

```bash
git clone https://github.com/sk1367/gpt2-cpu-inference.git
cd gpt2-cpu-inference
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip                     # older pip rejects some package names
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

pytest -m "not weights"           # offline tests on a tiny random model, under a minute
python -m gpt2cpu download        # GPT-2 weights (~550 MB) and WikiText-2, git-ignored
pytest -m weights                 # checks against the real checkpoint and Hugging Face
python -m gpt2cpu generate "The capital of France is" --variant kv-cache
```

Reproduce the results (about 30 minutes for speed and 4 hours for perplexity on the laptop above):

```bash
python -m gpt2cpu bench           # every variant in its own process -> results/benchmark.json
python -m gpt2cpu quality         # perplexity and agreement      -> results/quality.json
python -m gpt2cpu diagnose        # per-layer int8 error          -> results/diagnose.json
python -m gpt2cpu report          # results/RESULTS.md and the charts in docs/img/
python -m gpt2cpu bench --tiny    # seconds, random tiny model, no download (used in CI)
```

## How it works

```mermaid
flowchart LR
    W[weights/gpt2<br/>safetensors] --> L[weights.load_state<br/>checks names and shapes]
    L --> M[model.GPT2<br/>from scratch]
    M --> A[A. naive]
    M --> B[B. KV-cache]
    M --> C[C. own int8]
    M --> D[D/E. PyTorch int8]
    W --> R[Hugging Face reference]
    R -. tests: logits, tokens, perplexity .-> M
    A & B & C & D --> T[bench + quality]
    T --> J[results/*.json] --> P[table + charts]
```

- **Model** (`model.py`): token and position embeddings, 12 pre-norm transformer blocks (masked multi-head attention and a GELU MLP, each with a residual connection), a final layer norm, and an output layer that reuses the token embedding matrix. Written out explicitly, including the causal mask, rather than calling a fused attention kernel.
- **KV-cache** (`model.py`): keys and values for every layer are kept in buffers allocated once at full length, so adding a token is a slice write rather than a copy. The causal mask is offset by the number of cached tokens, so a 1-token decode step and a full-prompt pass use the same code.
- **int8, from scratch** (`quant.py`): each weight row gets its own scale, `max|w| / 127`; weights are rounded to int8 and stored. At run time the matmul is done in float on the int8 values and the output is multiplied by the scales, which is equivalent to dequantising the weights but cheaper.
- **int8, PyTorch** (`quant.py`): `torch.ao.quantization.quantize_dynamic` on the block layers, with the default per-tensor scheme (D) or per-channel (E). It also quantises activations on the fly and uses integer matmul kernels.
- **Benchmark** (`bench.py`): each variant runs in a fresh process so memory figures and caches are not shared; the timed loop is checked to produce exactly the same tokens as the plain generate function. Machine details are written into every results file.
- **Perplexity** (`quality.py`): sliding 1,024-token windows with stride 512, scoring each token once with at least 512 tokens of context.

The embeddings (38.6M of the 124M parameters) stay fp32 in every variant because they double as the output layer. That is why int8 shrinks the weights from 475 MB to 232 MB rather than to a quarter.

## Decisions

- **Implement the model from scratch instead of patching Hugging Face**, so each optimisation is isolated and testable on its own.
- **Hugging Face as a test oracle, not a competitor**: matching its logits and perplexity is the cheapest strong proof that the implementation is right.
- **Preallocate the KV-cache** instead of growing it with `torch.cat`, which would copy the whole cache on every token.
- **Per-output-channel int8 scales** for the own scheme, because one scale per matrix lets a single large weight wreck the precision of all the others (confirmed: 42% against 2% error in the worst layer).
- **Keep the embeddings in fp32**, because they are also the output layer, where rounding errors land directly on the logits.
- **Add variant E after seeing D's perplexity**, to separate the effect of weight scales from the effect of activation rounding.
- **One process per variant** in the benchmark, so one variant's memory and warm caches never affect another's numbers.
- **Median and interquartile range**, so one slow run caused by the operating system does not move the headline number.
- **Random token ids for timing, real text for quality**: greedy decoding does the same arithmetic whatever the tokens are, while quality needs real language.
- **CI on a tiny random model** so tests run in seconds without downloading 550 MB; real-weight tests are marked and run locally.

## What failed

- **The first speed run was too noisy to publish.** Background apps slowed the naive variant most, which inflated the KV-cache speed-up to 13.6x. The rerun with fewer apps open gives 9.2x; only the rerun is reported.
- **Three real-weight tests were wrong, not the model.** An absolute 1e-4 logit tolerance was too strict for fp32 (both implementations are about 1e-4 from a float64 run), GPT-2 small does not say "Paris" after "The capital of France is", and one test mixed inference-mode tensors with autograd. Each was fixed to test the right thing.
- **PyTorch's default int8 was the fastest result and the worst one.** Its perplexity led to the per-layer diagnosis and variant E.
- **The from-scratch int8 does not speed anything up**, as expected: without integer kernels, converting weights back to float costs more than reading smaller weights saves.

## Next steps

- Test the activation-rounding explanation directly: quantise only the inputs of the outlier layers, or keep those layers in fp32 (the LLM.int8() approach).
- Use an integer matmul for the own int8 scheme to see how much of D's speed it can match without its quality loss.
- Investigate the inconsistent 16-token prefill timings (likely CPU clock ramp-up; a longer process-level warm-up should settle it).
- Repeat on GPT-2 medium (355M), where memory pressure is higher and int8 should matter more.

## Data, licences and credits

- GPT-2 weights: OpenAI, MIT licence, from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2). Downloaded by script, never committed.
- WikiText-2: Salesforce, CC BY-SA 3.0. Downloaded by script, never committed. Details in [data/README.md](data/README.md).
- Code: MIT, see [LICENSE](LICENSE).
- Architecture: Radford et al., *Language Models are Unsupervised Multitask Learners* (2019). Outlier analysis background: Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022).
