"""Command line: python -m gpt2cpu <command>."""

import argparse
import json
from pathlib import Path

from gpt2cpu.paths import DATA_DIR, RESULTS_DIR, WEIGHTS_DIR

VARIANT_NAMES = ["naive", "kv-cache", "int8-own", "int8-torch", "int8-torch-pc"]


def _cmd_download(args: argparse.Namespace) -> None:
    from gpt2cpu.download import download_weights, download_wikitext

    if args.what in ("weights", "all"):
        print(f"weights -> {download_weights()}")
    if args.what in ("wikitext", "all"):
        print(f"wikitext -> {download_wikitext()}")


def _cmd_env(args: argparse.Namespace) -> None:
    from gpt2cpu.stats import environment

    print(json.dumps(environment(), indent=2))


def _cmd_generate(args: argparse.Namespace) -> None:
    from gpt2cpu import tokenizer

    ids = tokenizer.encode(args.prompt)
    if args.variant == "reference":
        from gpt2cpu.reference import load_reference, reference_greedy

        out = reference_greedy(load_reference(args.weights), ids, args.max_new_tokens)
    else:
        from gpt2cpu.config import GPT2Config
        from gpt2cpu.variants import build
        from gpt2cpu.weights import load_state

        cfg = GPT2Config.from_hf_json(Path(args.weights) / "config.json")
        variant, model = build(args.variant, cfg, load_state(args.weights, cfg))
        out = variant.generate(model, ids, args.max_new_tokens)
    print(tokenizer.decode(out))


def _cmd_bench(args: argparse.Namespace) -> None:
    from gpt2cpu.bench import run_all

    overrides = {k: v for k, v in [("runs", args.runs), ("warmup", args.warmup),
                                    ("new_tokens", args.new_tokens)] if v is not None}  # fmt: skip
    out = run_all(args.variants, tiny=args.tiny, weights=Path(args.weights),
                  threads=args.threads, out_dir=Path(args.out_dir), **overrides)  # fmt: skip
    print(f"results -> {out}")


def _cmd_quality(args: argparse.Namespace) -> None:
    from gpt2cpu import tokenizer
    from gpt2cpu.config import GPT2Config
    from gpt2cpu.quality import AGREEMENT_PROMPTS, run_quality, wikitext_ids
    from gpt2cpu.stats import environment, write_results
    from gpt2cpu.weights import load_state

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    cfg = GPT2Config.from_hf_json(Path(args.weights) / "config.json")
    state = load_state(args.weights, cfg)
    try:
        from gpt2cpu.reference import load_reference

        reference = load_reference(args.weights)
    except ImportError:
        reference = None  # transformers is a dev extra
    rows = run_quality(
        cfg,
        state,
        wikitext_ids(args.wikitext),
        [tokenizer.encode(p) for p in AGREEMENT_PROMPTS],
        max_tokens=args.max_tokens,
        reference=reference if args.reference else None,
        progress=True,
        variants=args.variants,
    )
    out = Path(args.out_dir) / "quality.json"
    env = environment() | {"max_tokens": args.max_tokens, "window": 1024, "stride": 512}
    if args.merge and out.exists():
        from gpt2cpu.stats import read_results

        old = read_results(out)
        new = {r["variant"]: r for r in rows}
        kept = [r for r in old["rows"] if r["variant"] not in new]
        order = [*VARIANT_NAMES, "reference"]
        rows = sorted(kept + rows, key=lambda r: order.index(r["variant"]))
        env = old["environment"] | {"merged_" + v: env["timestamp"] for v in new}
    print(f"results -> {write_results(out, rows, env)}")


def _cmd_diagnose(args: argparse.Namespace) -> None:
    from gpt2cpu.config import GPT2Config
    from gpt2cpu.diagnose import layer_stats, summary
    from gpt2cpu.model import GPT2
    from gpt2cpu.quality import wikitext_ids
    from gpt2cpu.stats import environment, write_results
    from gpt2cpu.weights import load_state

    cfg = GPT2Config.from_hf_json(Path(args.weights) / "config.json")
    model = GPT2(cfg, load_state(args.weights, cfg))
    ids = wikitext_ids(args.wikitext)[: args.tokens]
    rows = layer_stats(model, ids)
    print(summary(rows))
    out = write_results(Path(args.out_dir) / "diagnose.json", rows, environment())
    print(f"results -> {out}")


def _cmd_report(args: argparse.Namespace) -> None:
    from gpt2cpu.report import write_report

    print(write_report(Path(args.out_dir), Path(args.img_dir)))


def _cmd_plot(args: argparse.Namespace) -> None:
    from gpt2cpu.plot import plot_latency_by_position

    print(plot_latency_by_position(args.results, args.out))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpt2cpu", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="fetch GPT-2 weights and/or WikiText-2")
    p.add_argument("what", choices=["weights", "wikitext", "all"], nargs="?", default="all")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("env", help="print the machine details recorded with every benchmark")
    p.set_defaults(func=_cmd_env)

    p = sub.add_parser("generate", help="greedy text generation")
    p.add_argument("prompt")
    p.add_argument("--variant", default="kv-cache", choices=[*VARIANT_NAMES, "reference"])
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--weights", default=str(WEIGHTS_DIR))
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("bench", help="time every variant, each in its own process")
    p.add_argument("--variants", nargs="+", default=VARIANT_NAMES, choices=VARIANT_NAMES)
    p.add_argument("--tiny", action="store_true", help="random tiny model: no download, seconds")
    p.add_argument("--threads", type=int, help="torch threads (default: PyTorch's choice)")
    p.add_argument("--runs", type=int)
    p.add_argument("--warmup", type=int)
    p.add_argument("--new-tokens", type=int)
    p.add_argument("--weights", default=str(WEIGHTS_DIR))
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    p.set_defaults(func=_cmd_bench)

    p = sub.add_parser("quality", help="perplexity, agreement with naive and logit error")
    p.add_argument("--wikitext", default=str(DATA_DIR / "wikitext-2-raw-test.txt"))
    p.add_argument("--max-tokens", type=int, help="score only the first N tokens (quick check)")
    p.add_argument("--variants", nargs="+", default=VARIANT_NAMES, choices=VARIANT_NAMES)
    p.add_argument("--no-reference", dest="reference", action="store_false",
                   help="skip the Hugging Face perplexity run")  # fmt: skip
    p.add_argument("--merge", action="store_true",
                   help="update these variants' rows in an existing quality.json")  # fmt: skip
    p.add_argument("--threads", type=int)
    p.add_argument("--weights", default=str(WEIGHTS_DIR))
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    p.set_defaults(func=_cmd_quality)

    p = sub.add_parser("diagnose", help="per-layer weight and activation outlier statistics")
    p.add_argument("--wikitext", default=str(DATA_DIR / "wikitext-2-raw-test.txt"))
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--weights", default=str(WEIGHTS_DIR))
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    p.set_defaults(func=_cmd_diagnose)

    p = sub.add_parser("report", help="results table and charts from the results files")
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    p.add_argument("--img-dir", default="docs/img")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("plot", help="draw the latency-by-position chart from a results file")
    p.add_argument("results")
    p.add_argument("--out", default="docs/img/latency_by_position.png")
    p.set_defaults(func=_cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
