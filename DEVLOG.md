# Devlog

## 2026-12-07: scope

- Done: wrote the scope and plan (docs/SCOPE.md); set up the package layout, licence and a CI workflow (lint and tests on a tiny config).
- Decisions: write GPT-2 from scratch rather than patching Hugging Face, so the cache and quantisation are a from-scratch implementation that can be measured in isolation. Implement int8 by hand and also compare against PyTorch's built-in int8, to separate "smaller weights" from "faster integer kernels".
- Failed: nothing yet.
- Next: download script and weight loader; get the Hugging Face reference generating text on the laptop.

## 2026-12-15: data and tooling

- Done: download command for the GPT-2 weights and WikiText-2; safetensors loader that checks every tensor name and shape; tiktoken wrapper; Hugging Face reference (logits and greedy generation); results JSON with machine details; median and IQR summary; latency-by-position chart; `python -m gpt2cpu` command line. Tests run offline against a tiny random Hugging Face model saved to a temp folder. CI now runs on Python 3.11, 3.12 and 3.13 with lint, format check and coverage.
- Decisions: keep Hugging Face's Conv1D weight layout (in, out) in the loader and let the model decide whether to transpose. Drop `lm_head.weight` because GPT-2 ties it to the token embedding. Write the correctness spec for the from-scratch model now (`tests/test_model_spec.py`); it skips until `model.py` exists.
- Failed: nothing.
- Next: the forward pass (variant A) until `test_logits_match_reference` passes.
