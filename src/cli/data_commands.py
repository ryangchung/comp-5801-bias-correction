from __future__ import annotations

import argparse
import random
from pathlib import Path

from config import (
    InstructionRecord,
    ProjectConfig,
    ResponseRecord,
    to_dict,
)
from data.alpaca import (
    DEFAULT_ALPACA_EVAL_URL,
    DEFAULT_ALPACA_EVAL_ALL_OUTPUTS_URL,
    build_alpaca_eval_records,
    default_alpaca_eval_paths,
    download_alpaca_eval_rows,
)
from data.io import load_jsonl, write_jsonl
from data.utils import build_response_record
from .common import resolve_seed, split_csv_arg


def _slice_prepared_records(
    instructions: list[InstructionRecord],
    responses: list[ResponseRecord],
    *,
    slice_size: int | None,
    seed: int,
) -> tuple[list[InstructionRecord], list[ResponseRecord]]:
    if slice_size is None or slice_size >= len(instructions):
        return instructions, responses
    if slice_size <= 0:
        raise ValueError("slice size must be positive")

    rng = random.Random(seed)
    indexed = list(enumerate(instructions))
    sampled = rng.sample(indexed, slice_size)
    selected = sorted(sampled, key=lambda item: item[0])
    sliced_instructions = [instruction for _, instruction in selected]
    selected_ids = {instruction.instruction_id for instruction in sliced_instructions}
    sliced_responses = [row for row in responses if row.instruction_id in selected_ids]
    return sliced_instructions, sliced_responses


def _run_pull_alpacaeval(args: argparse.Namespace) -> int:
    cfg = ProjectConfig()
    source_url = args.url
    if source_url is None:
        source_url = (
            DEFAULT_ALPACA_EVAL_ALL_OUTPUTS_URL
            if args.all_outputs
            else DEFAULT_ALPACA_EVAL_URL
        )
    rows = download_alpaca_eval_rows(
        url=source_url,
        timeout_seconds=cfg.runtime.timeout_seconds,
    )
    sample_size = args.sample_size
    if sample_size is not None and sample_size <= 0:
        raise ValueError("sample size must be positive")
    generators = split_csv_arg(args.generators) or None
    if args.generators is not None and not generators:
        raise ValueError("generators filter cannot be empty")

    instructions, responses = build_alpaca_eval_records(
        rows=rows,
        system_id=args.system_id,
        generators=generators,
        sample_size=sample_size,
        seed=resolve_seed(args.seed, default=cfg.dataset.random_seed),
    )
    instructions_out, responses_out = default_alpaca_eval_paths(
        cfg.artifacts.datasets_dir, args.name
    )
    if args.instructions_out is not None:
        instructions_out = args.instructions_out
    if args.responses_out is not None:
        responses_out = args.responses_out

    write_jsonl(instructions_out, (to_dict(row) for row in instructions))
    write_jsonl(responses_out, (to_dict(row) for row in responses))
    print(
        f"pulled {len(instructions)} alpaca eval rows into "
        f"{instructions_out} and {responses_out} from {source_url}"
    )
    return 0


def register_pull_alpacaeval(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "pull-alpacaeval",
        help="Download AlpacaEval instructions and baseline outputs into prepared JSONL",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Override source JSON URL for AlpacaEval-compatible rows",
    )
    parser.add_argument(
        "--all-outputs",
        action="store_true",
        help="Use the official AlpacaEval all-outputs file instead of the baseline-only file",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="alpacaeval",
        help="Output filename prefix",
    )
    parser.add_argument(
        "--system-id",
        type=str,
        default=None,
        help="Optional fixed system id to assign to imported outputs",
    )
    parser.add_argument(
        "--generators",
        type=str,
        default=None,
        help="Optional comma-separated generator allowlist for all-outputs imports",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional number of rows to sample from AlpacaEval",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed",
    )
    parser.add_argument(
        "--instructions-out",
        type=str,
        default=None,
        help="Prepared instruction JSONL output path",
    )
    parser.add_argument(
        "--responses-out",
        type=str,
        default=None,
        help="Prepared response JSONL output path",
    )
    parser.set_defaults(func=_run_pull_alpacaeval)


def _run_prepare_dataset(args: argparse.Namespace) -> int:
    cfg = ProjectConfig()
    instruction_rows = load_jsonl(args.instructions_in)
    response_rows = load_jsonl(args.responses_in)

    instructions = [
        InstructionRecord(
            instruction_id=row["instruction_id"],
            instruction=row["instruction"],
        )
        for row in instruction_rows
    ]
    responses = []
    for row in response_rows:
        responses.append(
            build_response_record(
                instruction_id=row["instruction_id"],
                system_id=row["system_id"],
                response_text=row["response_text"],
            )
        )
    instructions, responses = _slice_prepared_records(
        instructions,
        responses,
        slice_size=args.slice_size,
        seed=resolve_seed(args.seed, default=cfg.dataset.random_seed),
    )

    write_jsonl(
        args.instructions_out or cfg.dataset.instruction_path,
        (to_dict(row) for row in instructions),
    )
    write_jsonl(
        args.responses_out or cfg.dataset.response_path,
        (to_dict(row) for row in responses),
    )
    print(f"prepared {len(instructions)} instructions and {len(responses)} responses")
    return 0


def register_prepare_dataset(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "prepare-dataset", help="Prepare instruction/response datasets"
    )
    parser.add_argument(
        "--instructions-in", type=str, required=True, help="Raw instruction JSONL path"
    )
    parser.add_argument(
        "--responses-in", type=str, required=True, help="Raw response JSONL path"
    )
    parser.add_argument(
        "--instructions-out",
        type=str,
        default=None,
        help="Prepared instruction JSONL path",
    )
    parser.add_argument(
        "--responses-out", type=str, default=None, help="Prepared response JSONL path"
    )
    parser.add_argument(
        "--slice-size",
        type=int,
        default=None,
        help="Optional number of instructions to sample from the local dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed used with --slice-size",
    )
    parser.set_defaults(func=_run_prepare_dataset)


def _run_merge_judgments(args: argparse.Namespace) -> int:
    input_paths = [Path(path) for path in args.inputs if path]
    if not input_paths:
        raise ValueError("at least one judgment JSONL input is required")

    output_path = Path(args.output)
    resolved_output = output_path.resolve()
    resolved_inputs = [path.resolve() for path in input_paths]
    if resolved_output in resolved_inputs:
        raise ValueError("output path must be different from every input path")

    merged_rows = []
    for path in input_paths:
        merged_rows.extend(load_jsonl(path))

    write_jsonl(output_path, merged_rows)
    print(
        f"merged {len(input_paths)} judgment files with {len(merged_rows)} rows into "
        f"{output_path}"
    )
    return 0


def register_merge_judgments(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "merge-judgments",
        help="Concatenate multiple judgment JSONL files into one output file",
    )
    parser.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        required=True,
        help="Input judgment JSONL paths, in merge order",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Merged judgment JSONL output path",
    )
    parser.set_defaults(func=_run_merge_judgments)
