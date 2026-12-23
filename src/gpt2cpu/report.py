"""Turn results/benchmark.json and results/quality.json into a Markdown table and charts."""

from pathlib import Path

from gpt2cpu.paths import RESULTS_DIR
from gpt2cpu.stats import read_results


def _fmt(x, spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


def results_table(bench: dict, quality: dict | None = None) -> str:
    q = {r["variant"]: r for r in quality["rows"]} if quality else {}
    rows = bench["rows"]
    lens = list(rows[0]["prefill_ms"])
    base = next((r for r in rows if r["variant"] == "naive"), rows[0])

    head = ["Variant", "Decode tok/s", "Speed-up", *[f"Prefill {n} (ms)" for n in lens],
            "Weights (MB)", "RAM used (MB)", "WikiText-2 ppl", "Same tokens as A"]  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        qr = q.get(r["variant"], {})
        same = (
            f"{qr['prompts_identical_to_naive']}/{qr['n_prompts']} prompts"
            f" ({qr['match_rate_vs_naive']:.0%} of tokens)"
            if "n_prompts" in qr
            else "n/a"
        )
        cells = [
            r["label"],
            f"{r['decode_tok_s']:.1f}",
            f"{r['decode_tok_s'] / base['decode_tok_s']:.1f}x",
            *[f"{r['prefill_ms'][n]['median']:.0f}" for n in lens],
            f"{r['model_mb']:.0f}",
            _fmt(r.get("memory_mb"), ".0f"),
            _fmt(qr.get("perplexity"), ".2f"),
            same,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if "reference" in q:
        lines.append(
            f"| Hugging Face reference | | | {' | ' * len(lens)}| | "
            f"{q['reference']['perplexity']:.2f} | |"
        )
    return "\n".join(lines)


def machine_line(env: dict) -> str:
    s = env.get("settings", {})
    return (
        f"{env['cpu']}, {env.get('cpu_count')} logical cores, {env['os']}, "
        f"PyTorch {env['torch']}, {env['torch_threads']} threads. "
        f"Median of {s.get('runs')} runs after {s.get('warmup')} warm-ups; decode = "
        f"{s.get('new_tokens')} new tokens after a {s.get('decode_prompt_len')}-token prompt."
    )


def plot_summary(bench: dict, out_path: Path) -> Path:
    """Bar chart: decode tokens per second and weight size, side by side, per variant."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = bench["rows"]
    labels = [r["label"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    for ax, key, title in [
        (axes[0], "decode_tok_s", "Decode speed (tokens/s, higher is better)"),
        (axes[1], "model_mb", "Model size (MB, lower is better)"),
    ]:
        vals = [r[key] for r in rows]
        bars = ax.barh(labels, vals, color="#4C72B0")
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_yticklabels([])
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def write_report(results_dir: Path = RESULTS_DIR, img_dir: Path = Path("docs/img")) -> Path:
    from gpt2cpu.plot import plot_latency_by_position

    bench_path = results_dir / "benchmark.json"
    bench = read_results(bench_path)
    qpath = results_dir / "quality.json"
    quality = read_results(qpath) if qpath.exists() else None

    plot_latency_by_position(bench_path, img_dir / "latency_by_position.png")
    plot_summary(bench, img_dir / "speed_and_size.png")

    text = "# Results\n\n" + machine_line(bench["environment"]) + "\n\n"
    text += results_table(bench, quality) + "\n"
    fp32 = [r for r in (quality or {}).get("rows", []) if "max_logit_diff_vs_hf" in r]
    if fp32:
        text += (
            "\nfp32 logits differ from Hugging Face by at most "
            f"{fp32[0]['max_logit_diff_vs_hf']:.2e}.\n"
        )
    out = results_dir / "RESULTS.md"
    out.write_text(text)
    return out
