# Devlog

## 2026-12-07: scope

- Done: wrote the scope and plan (docs/SCOPE.md); set up the package layout, licence and a CI workflow (lint and tests on a tiny config).
- Decisions: write GPT-2 from scratch instead of patching Hugging Face, so that the cache and quantisation can be measured in isolation. Implement int8 from scratch and also compare it with PyTorch's built-in int8. This separates the effect of smaller weights from the effect of faster integer kernels.
- Failed: nothing yet.
- Next: download script and weight loader; get the Hugging Face reference generating text on the laptop.

## 2026-12-15: data and tooling

- Done: download command for the GPT-2 weights and WikiText-2; safetensors loader that checks every tensor name and shape; tiktoken wrapper; Hugging Face reference (logits and greedy generation); results JSON with machine details; median and IQR summary; latency-by-position chart; `python -m gpt2cpu` command line. Tests run offline against a tiny random Hugging Face model saved to a temp folder. CI now runs on Python 3.11, 3.12 and 3.13 with lint, format check and coverage.
- Decisions: keep Hugging Face's Conv1D weight layout (in, out) in the loader and let the model decide whether to transpose. Drop `lm_head.weight` because GPT-2 ties it to the token embedding. Write the correctness spec for the from-scratch model now (`tests/test_model_spec.py`); it skips until `model.py` exists.
- Failed: nothing.
- Next: the forward pass (variant A) until `test_logits_match_reference` passes.

## 2026-12-23: model, cache, int8 and results

- Done: from-scratch forward pass (matches Hugging Face logits to 5.8e-4 and perplexity exactly); preallocated KV-cache (identical tokens to naive); per-channel int8 with on-the-fly dequantisation; PyTorch dynamic int8, per-tensor and per-channel; per-variant subprocess benchmark; sliding-window perplexity; per-layer int8 diagnosis; report and charts. Ran everything on the Surface Pro 7.
- Results: KV-cache 9.2x faster than naive with identical output. Own int8 halves weights with perplexity 24.86 against 24.85, but runs at 10.2 tok/s against 27.9. PyTorch int8 reaches 34 tok/s but perplexity 56.1 (per-tensor) or 37.4 (per-channel).
- Decisions: added variant E after D's perplexity came in, to separate weight scales from activation rounding. Left the 16-token prefill column out of the README table because it was inconsistent between runs.
- Failed: the first speed run was noisy because of background apps, and it overstated the speed-up at 13.6x. The rerun is reported instead. Three real-weight tests were too strict or tested the wrong thing, and these were fixed.
- Next: test the activation-outlier explanation directly; try an integer matmul for the own int8.
