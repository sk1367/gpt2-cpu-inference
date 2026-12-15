"""Fetch the GPT-2 weights and the WikiText-2 test split. Nothing downloaded is ever committed."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from gpt2cpu.paths import DATA_DIR, WEIGHTS_DIR

GPT2_REPO = "openai-community/gpt2"
GPT2_FILES = ("config.json", "model.safetensors")

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_TEST = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


def download_weights(dest: Path = WEIGHTS_DIR) -> Path:
    """Download GPT-2 small (about 550 MB) into dest and return the folder."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in GPT2_FILES:
        hf_hub_download(GPT2_REPO, name, local_dir=dest)
    return dest


def download_wikitext(dest: Path = DATA_DIR) -> Path:
    """Download the WikiText-2 (raw) test split and save it as one plain-text file."""
    import pyarrow.parquet as pq

    dest.mkdir(parents=True, exist_ok=True)
    parquet = hf_hub_download(WIKITEXT_REPO, WIKITEXT_TEST, repo_type="dataset", local_dir=dest)
    lines = pq.read_table(parquet).column("text").to_pylist()
    out = dest / "wikitext-2-raw-test.txt"
    # Each row already ends with its own newline, so join with nothing.
    out.write_text("".join(lines), encoding="utf-8")
    return out
