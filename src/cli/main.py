from __future__ import annotations

import argparse
from collections.abc import Sequence

from .analysis import register_fit_length_control, register_summarize_results
from .data_commands import (
    register_merge_judgments,
    register_prepare_dataset,
    register_pull_alpacaeval,
)
from .judge import register_run_judge


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM judge bias audit CLI")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    register_pull_alpacaeval(subparsers)
    register_prepare_dataset(subparsers)
    register_merge_judgments(subparsers)
    register_run_judge(subparsers)
    register_fit_length_control(subparsers)
    register_summarize_results(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
