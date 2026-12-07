# Devlog

## 2026-12-07: scope

- Done: wrote the scope and plan (docs/SCOPE.md); set up the package layout, licence and a CI workflow (lint and tests on a tiny config).
- Decisions: write GPT-2 from scratch rather than patching Hugging Face, so the cache and quantisation are my own code and can be measured in isolation. Implement int8 by hand and also compare against PyTorch's built-in int8, to separate "smaller weights" from "faster integer kernels".
- Failed: nothing yet.
- Next: download script and weight loader; get the Hugging Face reference generating text on my laptop.
