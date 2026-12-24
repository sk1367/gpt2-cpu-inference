# gpt2-cpu-inference

This project implements GPT-2 (124M) from scratch in PyTorch and benchmarks it on an ordinary laptop CPU. A KV-cache makes text generation **9.2x faster with identical output**. Storing the weights as int8 halves the model's size. However, the cost in output quality depends on how the rounding is done.

[![CI](https://github.com/sk1367/gpt2-cpu-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/sk1367/gpt2-cpu-inference/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)

![Time per generated token against sequence length](docs/img/latency_by_position.png)

Without a cache (A), the model re-reads the whole sequence for every new token, so each token is slower than the last. With a cache (B to E), each token takes about the same time however long the text gets.

## The problem

Running a language model locally avoids API costs and keeps data on your own machine. However, on a CPU it is often too slow or too large to be useful. There are two standard fixes. The first is to cache the attention keys and values, so that each new token needs a roughly fixed amount of work. The second is to store the weights as 8-bit integers, so that they take a quarter of the space. This project measures how much each one helps on a normal laptop, and what each one costs in output quality.

The results help with one decision. For a given memory budget, which configuration should you run, and when is an optimisation not worth it?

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

### What the results show

1. **The KV-cache is 9.2x faster with no loss in quality.** The weights, the tokens and the perplexity are all the same, as the cache only removes repeated work. Without it, the time per token grows with the sequence. With it, the time per token is roughly constant.
2. **int8 with per-channel scales keeps the quality** (24.86 against 24.85), **but this version is slower than fp32.** This is because it converts the int8 weights back to float for every matmul. Therefore it saves memory but does not save time.
3. **PyTorch's stock int8 is the fastest but more than doubles the perplexity.** Its default uses one scale per weight matrix, and GPT-2's weights have outliers. The worst layer, `h.3.mlp.c_proj`, rounds with 42% error per-tensor against 2% per-channel. Switching to per-channel scales (E) recovers part of the loss (56.1 to 37.4). C and E share the same weight scheme. This means the remaining gap most likely comes from PyTorch also rounding each layer's *inputs* to int8, as some GPT-2 layers have inputs over 600x their median size. This last step is an inference from the per-layer statistics (`python -m gpt2cpu diagnose`). It has not been tested in isolation yet.
4. **The recommendation for this laptop is B.** If memory is the constraint, C halves the weights with almost no change in perplexity. D and E are not worth their quality cost for GPT-2.

### Correctness

The from-scratch fp32 model matches Hugging Face to within 5.8e-4 on logits of magnitude up to about 150. It gives the same top token at every position tested. It also gives the same perplexity to four significant figures.

### Limitations

The benchmark covers one machine, a batch size of 1, greedy decoding and GPT-2 small only. Some background apps (Notion, Wispr Flow and OneDrive) were open during the final speed run, and the CPU was 17 to 22% busy. The middle half of the runs varied by under 2% of the median for A to D and by 4.8% for E. A first, noisier run gave the same ranking.

The prefill timings for short prompts (16 tokens) were inconsistent between runs. Therefore they are kept in [results/RESULTS.md](results/RESULTS.md) but left out of the table above. The RAM figures exclude the Python and PyTorch runtime itself. The raw numbers are in [results/](results/).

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

- **Model** (`model.py`): this has token and position embeddings, 12 pre-norm transformer blocks, a final layer norm, and an output layer that reuses the token embedding matrix. Each block has masked multi-head attention and a GELU MLP, each with a residual connection. All of it is written out explicitly, including the causal mask, and it does not call a fused attention kernel.
- **KV-cache** (`model.py`): the keys and values for every layer are kept in buffers that are allocated once at full length. This means adding a token is a slice write and nothing is copied. The causal mask is offset by the number of cached tokens, so a 1-token decode step and a full-prompt pass use the same code.
- **int8, from scratch** (`quant.py`): each weight row has its own scale, `max|w| / 127`. The weights are rounded to int8 and stored. At run time the matmul is done in float on the int8 values, and the output is multiplied by the scales. This is equivalent to dequantising the weights but cheaper.
- **int8, PyTorch** (`quant.py`): `torch.ao.quantization.quantize_dynamic` on the block layers, with the default per-tensor scheme (D) or per-channel (E). It also quantises activations on the fly and uses integer matmul kernels.
- **Benchmark** (`bench.py`): each variant runs in a fresh process, so memory figures and caches are not shared. The timed loop is checked to produce exactly the same tokens as the plain generate function. Machine details are written into every results file.
- **Perplexity** (`quality.py`): this uses sliding 1,024-token windows with a stride of 512. Each token is scored once, and every token after the first window has at least 512 tokens of context.

The embeddings (39.4M of the 124M parameters) stay fp32 in every variant, because the token embeddings are also the output layer. This means int8 reduces the weights from 475 MB to 232 MB, which is about half and not a quarter.

## Decisions

- **The model is implemented from scratch instead of patching Hugging Face.** This means each optimisation can be tested on its own.
- **Hugging Face is used to check correctness.** Matching its logits and perplexity is the cheapest strong evidence that the implementation is right.
- **The KV-cache is allocated in advance.** Growing it with `torch.cat` would copy the whole cache on every token.
- **The from-scratch int8 uses one scale per output channel.** With one scale per matrix, a single large weight reduces the precision of all the others. The results confirmed this, as the error in the worst layer was 42% against 2%.
- **The embeddings stay in fp32.** They are also the output layer, so rounding errors there would directly affect the logits.
- **Variant E was added after seeing D's perplexity.** It separates the effect of the weight scales from the effect of activation rounding.
- **The benchmark uses one process per variant.** This means one variant's memory and warm caches never affect another's numbers.
- **The results use the median and interquartile range.** One slow run caused by the operating system does not change the main number.
- **The timing uses random token ids and the quality check uses real text.** Greedy decoding does the same arithmetic whatever the tokens are. However, quality needs real language.
- **CI uses a tiny random model.** The tests then run without downloading 550 MB. The real-weight tests are marked and run locally.

## What failed

- **The first speed run was too noisy to publish.** Background apps slowed the naive variant most, which inflated the KV-cache speed-up to 13.6x. The rerun with fewer apps open gave 9.2x. Only the rerun is reported.
- **Three real-weight tests were wrong.** The first used an absolute logit tolerance of 1e-4, which was too strict for fp32, as both implementations are about 1e-4 from a float64 run. The second expected GPT-2 small to say "Paris" after "The capital of France is", which it does not. The third mixed inference-mode tensors with autograd. Each test was fixed to check the right thing, and the model did not need to change.
- **PyTorch's default int8 was the fastest variant but had the worst perplexity.** This led to the per-layer diagnosis and variant E.
- **The from-scratch int8 is not faster than fp32.** This was expected. Without integer kernels, converting the weights back to float costs more time than reading smaller weights saves.

## Next steps

- Test the activation-rounding explanation directly. This means quantising only the inputs of the outlier layers, or keeping those layers in fp32.
- Use an integer matmul for the own int8 scheme to see how much of D's speed it can match without its quality loss.
- Investigate the inconsistent 16-token prefill timings (likely CPU clock ramp-up; a longer process-level warm-up should settle it).
- Repeat on GPT-2 medium (355M), where memory pressure is higher and int8 should matter more.

## Data, licences and credits

- GPT-2 weights: OpenAI, MIT licence, from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2). Downloaded by script, never committed.
- WikiText-2: Salesforce, CC BY-SA 3.0. Downloaded by script, never committed. Details in [data/README.md](data/README.md).
- Code: MIT, see [LICENSE](LICENSE).
- Architecture: Radford et al., *Language Models are Unsupervised Multitask Learners* (2019). Outlier analysis background: Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (2022).
