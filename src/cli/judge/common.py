from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import ProjectConfig, ResponseRecord

from ..common import non_none_kwargs, split_csv_arg
from data import load_instructions, load_responses
from data.io import write_jsonl


def build_project_config(args: argparse.Namespace) -> ProjectConfig:
    cfg = ProjectConfig().with_judge(
        **non_none_kwargs(
            backend=args.judge_backend,
            model=args.judge_model,
            prompt_version=args.prompt_version,
            disallow_answer_prefix=(
                True if args.disallow_answer_prefix else None
            ),
        )
    )
    return cfg.with_runtime(
        **non_none_kwargs(
            openws_api_key=args.openws_api_key,
            openws_base_url=args.openws_base_url,
        )
    )


def index_responses(
    responses: list[ResponseRecord],
) -> dict[tuple[str, str], ResponseRecord]:
    return {(row.instruction_id, row.system_id): row for row in responses}


def candidate_system_sequence(
    *,
    system_ids: list[str],
    baseline_system: str,
    candidate_systems_arg: str | None,
) -> list[str]:
    if candidate_systems_arg:
        return [
            system_id
            for system_id in split_csv_arg(candidate_systems_arg)
            if system_id != baseline_system
        ]
    return [system_id for system_id in system_ids if system_id != baseline_system]


def progress_log_interval(total_pairs: int) -> int:
    if total_pairs >= 2000:
        return 100
    if total_pairs >= 500:
        return 50
    if total_pairs >= 100:
        return 25
    return 10


def should_log_pair_detail(
    pair_index: int,
    *,
    total_pairs: int,
    progress_interval: int,
) -> bool:
    return (
        pair_index <= 3
        or pair_index == total_pairs
        or pair_index % progress_interval == 0
    )


def resolve_start_instruction_id(
    instructions,
    *,
    start_index: int | None,
):
    if start_index is not None:
        if start_index < 0 or start_index >= len(instructions):
            raise RuntimeError(
                f"--start-index out of range: {start_index} (num_instructions={len(instructions)})"
            )
        return instructions[start_index].instruction_id
    return None


def filter_instructions(instructions, *, start_instruction_id: str | None):
    if start_instruction_id is None:
        return list(instructions)
    started = False
    selected = []
    for row in instructions:
        if row.instruction_id == start_instruction_id:
            started = True
        if started:
            selected.append(row)
    return selected


def remove_instruction_rows(
    path: Path,
    *,
    instruction_ids: set[str],
) -> int:
    if not path.exists() or not instruction_ids:
        return 0
    kept = []
    removed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("instruction_id") in instruction_ids:
                removed += 1
                continue
            kept.append(row)
    write_jsonl(path, kept)
    return removed


def iter_evaluable_pairs(
    instructions,
    *,
    response_index: dict[tuple[str, str], ResponseRecord],
    baseline_system: str,
    candidate_systems: list[str],
):
    for instruction in instructions:
        baseline = response_index.get((instruction.instruction_id, baseline_system))
        if baseline is None:
            continue
        for candidate_system in candidate_systems:
            candidate = response_index.get((instruction.instruction_id, candidate_system))
            if candidate is None:
                continue
            yield instruction, candidate_system, candidate, baseline


def count_evaluable_pairs(
    instructions,
    *,
    response_index: dict[tuple[str, str], ResponseRecord],
    baseline_system: str,
    candidate_systems: list[str],
) -> int:
    return sum(
        1
        for _ in iter_evaluable_pairs(
            instructions,
            response_index=response_index,
            baseline_system=baseline_system,
            candidate_systems=candidate_systems,
        )
    )


def resolve_judge_paths(
    args: argparse.Namespace,
    cfg: ProjectConfig,
) -> tuple[Path, Path, Path, Path]:
    return (
        Path(args.instructions or cfg.dataset.instruction_path),
        Path(args.responses or cfg.dataset.response_path),
        Path(args.judgments_out or cfg.dataset.judgment_path),
        Path(args.pairs_out or cfg.dataset.pair_path),
    )


def prepare_run_outputs(
    *,
    judgment_path: Path,
    pair_path: Path,
    start_instruction_id: str | None,
    resume_instruction_ids: set[str],
) -> None:
    if start_instruction_id is None:
        write_jsonl(judgment_path, [])
        write_jsonl(pair_path, [])
        return
    removed_judgments = remove_instruction_rows(
        judgment_path,
        instruction_ids=resume_instruction_ids,
    )
    removed_pairs = remove_instruction_rows(
        pair_path,
        instruction_ids=resume_instruction_ids,
    )
    print(
        "resume-prune:"
        f" removed_judgments={removed_judgments}"
        f" removed_pairs={removed_pairs}"
        f" from_instruction={start_instruction_id}",
        flush=True,
    )


def log_run_judge_start(
    *,
    instructions,
    all_instructions,
    responses: list[ResponseRecord],
    baseline_system: str,
    candidate_systems: list[str],
    judge_model: str,
    cfg: ProjectConfig,
    no_cache: bool,
    start_instruction_id: str | None,
    evaluable_pairs: int,
    total_expected_judgments: int,
    judgment_path: Path,
    pair_path: Path,
) -> None:
    print(
        "starting run-judge:"
        f" instructions={len(instructions)}"
        f" total_instructions={len(all_instructions)}"
        f" responses={len(responses)}"
        f" baseline={baseline_system}"
        f" candidates={len(candidate_systems)}"
        f" judge_model={judge_model}"
        f" backend={cfg.judge.backend}"
        f" temperature={cfg.judge.temperature}"
        f" top_p={cfg.judge.top_p}"
        f" cache={'off' if no_cache else 'on'}"
        f" prompt={cfg.judge.prompt_version}"
        f" start_instruction_id={start_instruction_id or 'BEGINNING'}"
        f" evaluable_pairs={evaluable_pairs}"
        f" expected_judgments={total_expected_judgments}"
        f" judgments_out={judgment_path}"
        f" pairs_out={pair_path}",
        flush=True,
    )


def log_pair_start(
    *,
    pair_index: int,
    evaluable_pairs: int,
    instruction_id: str,
    candidate_system: str,
    started_at: float,
) -> None:
    elapsed = time.monotonic() - started_at
    print(
        "pair-start:"
        f" pair={pair_index}/{evaluable_pairs}"
        f" instruction_id={instruction_id}"
        f" candidate={candidate_system}"
        f" elapsed={elapsed:.1f}s",
        flush=True,
    )


def log_judge_event(
    *,
    phase: str,
    pair_index: int,
    evaluable_pairs: int,
    judge_model: str,
    ordering: str,
    started_at: float,
    label: str | None = None,
) -> None:
    elapsed = time.monotonic() - started_at
    print(
        f"{phase}:"
        f" pair={pair_index}/{evaluable_pairs}"
        f" model={judge_model}"
        f" ordering={ordering}"
        + (f" label={label}" if label is not None else "")
        + f" elapsed={elapsed:.1f}s",
        flush=True,
    )


def log_progress(
    *,
    pair_count: int,
    evaluable_pairs: int,
    judgment_count: int,
    total_expected_judgments: int,
    started_at: float,
    candidate_system: str,
) -> None:
    elapsed = time.monotonic() - started_at
    pair_pct = 100.0 * pair_count / evaluable_pairs if evaluable_pairs else 100.0
    judgment_pct = (
        100.0 * judgment_count / total_expected_judgments
        if total_expected_judgments
        else 100.0
    )
    print(
        "progress:"
        f" pairs={pair_count}/{evaluable_pairs} ({pair_pct:.1f}%)"
        f" judgments={judgment_count}/{total_expected_judgments} ({judgment_pct:.1f}%)"
        f" elapsed={elapsed:.1f}s"
        f" current_candidate={candidate_system}",
        flush=True,
    )


def load_run_inputs(
    args: argparse.Namespace,
) -> tuple[ProjectConfig, list, list[ResponseRecord], dict[tuple[str, str], ResponseRecord], list[str], list[str], Path, Path]:
    cfg = build_project_config(args)
    instruction_path, response_path, judgment_path, pair_path = resolve_judge_paths(
        args,
        cfg,
    )
    all_instructions = load_instructions(instruction_path)
    responses = load_responses(response_path)
    response_index = index_responses(responses)
    system_ids = sorted({row.system_id for row in responses})
    candidate_systems = candidate_system_sequence(
        system_ids=system_ids,
        baseline_system=args.baseline_system,
        candidate_systems_arg=args.candidate_systems,
    )
    return (
        cfg,
        all_instructions,
        responses,
        response_index,
        system_ids,
        candidate_systems,
        judgment_path,
        pair_path,
    )
