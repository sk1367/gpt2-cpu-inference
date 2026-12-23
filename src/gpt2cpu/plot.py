"""Charts for the README, drawn from a results JSON file."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, so it works on servers and in CI
import matplotlib.pyplot as plt  # noqa: E402

from gpt2cpu.stats import read_results  # noqa: E402


def plot_latency_by_position(results_path: str | Path, out_path: str | Path) -> Path:
    """Per-token decode latency against position, one line per variant.

    Expects rows shaped like {"variant": "naive", "per_token_ms": [..]}; rows without
    per_token_ms are ignored. Naive generation should climb with position and the
    KV-cache should stay roughly flat, which is the point of the chart.
    """
    rows = [r for r in read_results(results_path)["rows"] if "per_token_ms" in r]
    if not rows:
        raise ValueError("no rows with per_token_ms in the results file")

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for row in rows:
        ax.plot(range(1, len(row["per_token_ms"]) + 1), row["per_token_ms"], label=row["variant"])
    ax.set_xlabel("Generated token position")
    ax.set_ylabel("Latency per token (ms)")
    ax.set_title("Time per generated token as the sequence grows")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
