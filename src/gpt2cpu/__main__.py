"""Command line: python -m gpt2cpu <command>."""

import argparse
import json
import sys

from gpt2cpu.paths import WEIGHTS_DIR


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
    from gpt2cpu.reference import load_reference, reference_greedy

    if args.variant != "reference":
        sys.exit(f"variant {args.variant!r} is not implemented yet")
    model = load_reference(args.weights)
    out = reference_greedy(model, tokenizer.encode(args.prompt), args.max_new_tokens)
    print(tokenizer.decode(out))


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
    p.add_argument("--variant", default="reference", choices=["reference"])
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--weights", default=str(WEIGHTS_DIR))
    p.set_defaults(func=_cmd_generate)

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
