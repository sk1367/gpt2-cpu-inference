# Results

Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 8 logical cores, Windows 11 (build 26300), PyTorch 2.16.0+cpu, 4 threads. Median of 10 runs after 3 warm-ups; decode = 128 new tokens after a 16-token prompt.

| Variant | Decode tok/s | Speed-up | Prefill 16 (ms) | Prefill 128 (ms) | Prefill 512 (ms) | Weights (MB) | RAM used (MB) | WikiText-2 ppl | Same tokens as A |
|---|---|---|---|---|---|---|---|---|---|
| A. naive fp32 | 3.0 | 1.0x | 79 | 468 | 1932 | 475 | 570 | 24.85 | 10/10 prompts (100% of tokens) |
| B. KV-cache fp32 | 27.9 | 9.2x | 186 | 505 | 1910 | 475 | 566 | 24.85 | 10/10 prompts (100% of tokens) |
| C. KV-cache + own int8 | 10.2 | 3.4x | 231 | 494 | 2063 | 232 | 385 | 24.86 | 7/10 prompts (89% of tokens) |
| D. KV-cache + PyTorch int8 | 34.1 | 11.2x | 66 | 245 | 1203 | 232 | 321 | 56.06 | 0/10 prompts (6% of tokens) |
| E. KV-cache + PyTorch int8, per-channel | 33.3 | 11.0x | 67 | 260 | 1338 | 233 | 322 | 37.38 | 0/10 prompts (8% of tokens) |
| Hugging Face reference | | |  |  |  | | | 24.85 | |

fp32 logits differ from Hugging Face by at most 5.80e-04.
