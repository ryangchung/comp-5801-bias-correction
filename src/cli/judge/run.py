from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import JudgmentRecord, ProjectConfig, ResponseRecord, to_dict
from data.io import append_jsonl
from evaluation.core import build_pair_record, run_pairwise_judgment
from runtime import build_text_client

from .common import (
    count_evaluable_pairs,
    filter_instructions,
    iter_evaluable_pairs,
    load_run_inputs,
    log_judge_event,
    log_pair_start,
    log_progress,
    log_run_judge_start,
    prepare_run_outputs,
    progress_log_interval,
    remove_instruction_rows,
    resolve_start_instruction_id,
    should_log_pair_detail,
)


@dataclass(frozen=True)
class RunJudgeSetup:
    cfg: ProjectConfig
    instructions: list[Any]
    response_index: dict[tuple[str, str], ResponseRecord]
    candidate_systems: list[str]
    baseline_system: str
    client: Any
    judgment_path: Path
    pair_path: Path
    evaluable_pairs: int
    total_expected_judgments: int
    progress_interval: int
    started_at: float
    use_cache: bool


@dataclass
class RunJudgeProgress:
    pair_index: int = 0
    pair_count: int = 0
    judgment_count: int = 0


def run_ordered_judgment(
    *,
    client: Any,
    cfg: ProjectConfig,
    instruction,
    candidate_system_id: str,
    baseline_system_id: str,
    candidate: ResponseRecord,
    baseline: ResponseRecord,
    ordering: str,
    use_cache: bool,
) -> JudgmentRecord:
    return run_pairwise_judgment(
        client=client,
        artifacts=cfg.artifacts,
        judge_cfg=cfg.judge,
        instruction_id=instruction.instruction_id,
        instruction=instruction.instruction,
        candidate_system_id=candidate_system_id,
        baseline_system_id=baseline_system_id,
        candidate_text=candidate.response_text,
        baseline_text=baseline.response_text,
        candidate_hash=candidate.response_hash,
        baseline_hash=baseline.response_hash,
        ordering=ordering,
        use_cache=use_cache,
    )


def run_pair_judgments(
    *,
    client: Any,
    cfg: ProjectConfig,
    instruction,
    candidate_system: str,
    baseline_system: str,
    candidate: ResponseRecord,
    baseline: ResponseRecord,
    use_cache: bool,
    log_pair_detail: bool,
    pair_index: int,
    evaluable_pairs: int,
    started_at: float,
) -> tuple[JudgmentRecord, JudgmentRecord]:
    judge_model = cfg.judge.model
    judgments: list[JudgmentRecord] = []
    for ordering in ("AB", "BA"):
        if log_pair_detail:
            log_judge_event(
                phase="judge-start",
                pair_index=pair_index,
                evaluable_pairs=evaluable_pairs,
                judge_model=judge_model,
                ordering=ordering,
                started_at=started_at,
            )
        judgment = run_ordered_judgment(
            client=client,
            cfg=cfg,
            instruction=instruction,
            candidate_system_id=candidate_system,
            baseline_system_id=baseline_system,
            candidate=candidate,
            baseline=baseline,
            ordering=ordering,
            use_cache=use_cache,
        )
        if log_pair_detail:
            log_judge_event(
                phase="judge-done",
                pair_index=pair_index,
                evaluable_pairs=evaluable_pairs,
                judge_model=judge_model,
                ordering=ordering,
                started_at=started_at,
                label=judgment.parsed_label,
            )
        judgments.append(judgment)
    return judgments[0], judgments[1]


def should_log_progress(
    pair_count: int,
    *,
    evaluable_pairs: int,
    progress_interval: int,
) -> bool:
    return (
        pair_count == 1
        or pair_count == evaluable_pairs
        or pair_count % progress_interval == 0
    )


def append_pair_outputs(
    *,
    judgment_path: Path,
    pair_path: Path,
    pair_judgments: tuple[JudgmentRecord, JudgmentRecord],
    pair,
) -> None:
    append_jsonl(judgment_path, (to_dict(row) for row in pair_judgments))
    append_jsonl(pair_path, [to_dict(pair)])


def rollback_instruction_outputs(
    *,
    instruction_id: str,
    judgment_path: Path,
    pair_path: Path,
) -> None:
    removed_judgments = remove_instruction_rows(
        judgment_path,
        instruction_ids={instruction_id},
    )
    removed_pairs = remove_instruction_rows(
        pair_path,
        instruction_ids={instruction_id},
    )
    print(
        "instruction-rollback:"
        f" instruction_id={instruction_id}"
        f" removed_judgments={removed_judgments}"
        f" removed_pairs={removed_pairs}",
        flush=True,
    )


def prepare_run_judge(args: argparse.Namespace) -> RunJudgeSetup:
    (
        cfg,
        all_instructions,
        responses,
        response_index,
        system_ids,
        candidate_systems,
        judgment_path,
        pair_path,
    ) = load_run_inputs(args)
    if args.baseline_system not in system_ids:
        raise RuntimeError(
            f"baseline system not found in responses: {args.baseline_system}"
        )
    start_instruction_id = resolve_start_instruction_id(
        all_instructions,
        start_index=args.start_index,
    )
    instructions = filter_instructions(
        all_instructions,
        start_instruction_id=start_instruction_id,
    )
    client = build_text_client(cfg.runtime, backend=cfg.judge.backend)
    evaluable_pairs = count_evaluable_pairs(
        instructions,
        response_index=response_index,
        baseline_system=args.baseline_system,
        candidate_systems=candidate_systems,
    )
    total_expected_judgments = evaluable_pairs * 2
    progress_interval = progress_log_interval(evaluable_pairs)
    started_at = time.monotonic()
    log_run_judge_start(
        instructions=instructions,
        all_instructions=all_instructions,
        responses=responses,
        baseline_system=args.baseline_system,
        candidate_systems=candidate_systems,
        judge_model=cfg.judge.model,
        cfg=cfg,
        no_cache=args.no_cache,
        start_instruction_id=start_instruction_id,
        evaluable_pairs=evaluable_pairs,
        total_expected_judgments=total_expected_judgments,
        judgment_path=judgment_path,
        pair_path=pair_path,
    )
    prepare_run_outputs(
        judgment_path=judgment_path,
        pair_path=pair_path,
        start_instruction_id=start_instruction_id,
        resume_instruction_ids={row.instruction_id for row in instructions},
    )
    return RunJudgeSetup(
        cfg=cfg,
        instructions=instructions,
        response_index=response_index,
        candidate_systems=candidate_systems,
        baseline_system=args.baseline_system,
        client=client,
        judgment_path=judgment_path,
        pair_path=pair_path,
        evaluable_pairs=evaluable_pairs,
        total_expected_judgments=total_expected_judgments,
        progress_interval=progress_interval,
        started_at=started_at,
        use_cache=not args.no_cache,
    )


def process_evaluable_pair(
    *,
    setup: RunJudgeSetup,
    progress: RunJudgeProgress,
    instruction,
    candidate_system: str,
    candidate: ResponseRecord,
    baseline: ResponseRecord,
) -> None:
    progress.pair_index += 1
    log_pair_detail = should_log_pair_detail(
        progress.pair_index,
        total_pairs=setup.evaluable_pairs,
        progress_interval=setup.progress_interval,
    )
    if log_pair_detail:
        log_pair_start(
            pair_index=progress.pair_index,
            evaluable_pairs=setup.evaluable_pairs,
            instruction_id=instruction.instruction_id,
            candidate_system=candidate_system,
            started_at=setup.started_at,
        )
    pair_judgments = run_pair_judgments(
        client=setup.client,
        cfg=setup.cfg,
        instruction=instruction,
        candidate_system=candidate_system,
        baseline_system=setup.baseline_system,
        candidate=candidate,
        baseline=baseline,
        use_cache=setup.use_cache,
        log_pair_detail=log_pair_detail,
        pair_index=progress.pair_index,
        evaluable_pairs=setup.evaluable_pairs,
        started_at=setup.started_at,
    )
    pair = build_pair_record(
        judgment_ab=pair_judgments[0],
        judgment_ba=pair_judgments[1],
        candidate_response=candidate,
        baseline_response=baseline,
        cfg=setup.cfg.debias,
    )
    append_pair_outputs(
        judgment_path=setup.judgment_path,
        pair_path=setup.pair_path,
        pair_judgments=pair_judgments,
        pair=pair,
    )
    progress.judgment_count += len(pair_judgments)
    progress.pair_count += 1
    if should_log_progress(
        progress.pair_count,
        evaluable_pairs=setup.evaluable_pairs,
        progress_interval=setup.progress_interval,
    ):
        log_progress(
            pair_count=progress.pair_count,
            evaluable_pairs=setup.evaluable_pairs,
            judgment_count=progress.judgment_count,
            total_expected_judgments=setup.total_expected_judgments,
            started_at=setup.started_at,
            candidate_system=candidate_system,
        )


def run_judge(args: argparse.Namespace) -> int:
    setup = prepare_run_judge(args)
    progress = RunJudgeProgress()
    for instruction, candidate_system, candidate, baseline in iter_evaluable_pairs(
        setup.instructions,
        response_index=setup.response_index,
        baseline_system=setup.baseline_system,
        candidate_systems=setup.candidate_systems,
    ):
        try:
            process_evaluable_pair(
                setup=setup,
                progress=progress,
                instruction=instruction,
                candidate_system=candidate_system,
                candidate=candidate,
                baseline=baseline,
            )
        except Exception:
            rollback_instruction_outputs(
                instruction_id=instruction.instruction_id,
                judgment_path=setup.judgment_path,
                pair_path=setup.pair_path,
            )
            raise

    elapsed = time.monotonic() - setup.started_at
    print(
        f"wrote {progress.judgment_count} judgments and {progress.pair_count} pair records"
        f" in {elapsed:.1f}s",
        flush=True,
    )
    return 0


def register_run_judge(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("run-judge", help="Run pairwise AB/BA judgments")
    parser.add_argument(
        "--instructions", type=str, default=None, help="Prepared instruction JSONL path"
    )
    parser.add_argument(
        "--responses", type=str, default=None, help="Prepared response JSONL path"
    )
    parser.add_argument(
        "--baseline-system", type=str, required=True, help="Baseline system ID"
    )
    parser.add_argument(
        "--candidate-systems",
        type=str,
        default=None,
        help="Comma-separated candidate system IDs",
    )
    parser.add_argument(
        "--judgments-out", type=str, default=None, help="Judgment JSONL path"
    )
    parser.add_argument("--pairs-out", type=str, default=None, help="Pair JSONL path")
    parser.add_argument(
        "--judge-backend",
        type=str,
        choices=("ollama", "openws"),
        default=None,
        help="Judge runtime backend",
    )
    parser.add_argument(
        "--judge-model", type=str, default=None, help="Override judge model"
    )
    parser.add_argument(
        "--openws-api-key",
        type=str,
        default=None,
        help="Bearer API key for the openws Open WebUI backend",
    )
    parser.add_argument(
        "--openws-base-url",
        type=str,
        default=None,
        help="Base URL for the openws Open WebUI backend",
    )
    parser.add_argument(
        "--prompt-version",
        type=str,
        default=None,
        help="Override judge prompt version",
    )
    parser.add_argument(
        "--disallow-answer-prefix",
        action="store_true",
        help="Append 'Do not start your answer with Answer' to single-label prompts",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the judge-result cache for AB/BA judgments",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="0-based instruction index to resume from using the full instruction file",
    )
    parser.set_defaults(func=run_judge)
