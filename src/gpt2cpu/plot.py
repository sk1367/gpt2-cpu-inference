"""Charts for the README, drawn from a results JSON file."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, so it works on servers and in CI
import matplotlib.pyplot as plt  # noqa: E402

from gpt2cpu.stats import read_results  # noqa: E402


def plot_latency_by_position(results_path: str | Path, out_path: str | Path) -> Path:
    """Time per generated token against sequence length, one line per variant.

    Expects rows shaped like {"variant": "naive", "per_token_ms": [..]}; rows without
    per_token_ms are ignored. The first generated token is left out for every variant:
    with a cache it reuses the prompt pass and costs almost nothing, without one it is
    the prompt pass, so neither is a decode step. Naive generation should climb with
    sequence length and the KV-cache variants should stay roughly flat.
    """
    data = read_results(results_path)
    rows = [r for r in data["rows"] if "per_token_ms" in r]
    if not rows:
        raise ValueError("no rows with per_token_ms in the results file")
    prompt_len = data.get("environment", {}).get("settings", {}).get("decode_prompt_len", 0)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for row in rows:
        ms = row["per_token_ms"][1:]
        # Token k (from 0) is predicted from a sequence of prompt_len + k tokens.
        x = range(prompt_len + 1, prompt_len + 1 + len(ms))
        ax.plot(x, ms, label=row.get("label", row["variant"]), linewidth=1.5)
    ax.set_xlabel("Sequence length when the token is generated")
    ax.set_ylabel("Time per new token (ms)")
    ax.set_title("Time per generated token as the sequence grows")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
