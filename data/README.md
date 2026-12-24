# Data

Nothing in this folder is committed apart from this file. `python -m gpt2cpu download` fetches everything into `data/raw/` and `weights/` (both git-ignored).

| What | Source | Licence | Used for |
|---|---|---|---|
| GPT-2 small weights (124M, `config.json` + `model.safetensors`, about 550 MB) | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | MIT | Every model variant |
| WikiText-2 raw, test split (about 1.3 MB of text) | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-2-raw-v1` | CC BY-SA 3.0 | Perplexity |
| GPT-2 BPE vocabulary | downloaded by `tiktoken` on first use | MIT | Tokenising prompts and text |

## Notes

- WikiText-2 is saved as one plain-text file (`data/raw/wikitext-2-raw-test.txt`), joined exactly as published, so perplexity is computed on the same text other GPT-2 papers use.
- The weights are checked on load. Every tensor's name and shape must match the config. If not, loading stops with a list of the problems.
- Set `GPT2CPU_HOME` to keep downloads on another disk.
