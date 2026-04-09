from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import ProjectConfig, to_dict
from data import load_judgments, load_pairs, load_predictions
from data.io import write_jsonl
from debias import (
    ComparisonModelBundle,
    fit_bradley_terry,
    fit_length_control,
    predict_all,
    save_model,
)

from ..common import resolve_seed
from .bootstrap import leaderboard_bootstrap
from .methods import (
    build_method_comparison_rows,
    summary_leaderboards,
    summary_method_rows,
    summary_payload,
)
from .writers import (
    write_leaderboard_csv,
    write_method_cost_csv,
    write_method_csvs,
    write_metrics_csv,
)
from evaluation.stats import bootstrap_interval, conflict_rate


def build_summary_outputs(
    *,
    judgments,
    pairs,
    predictions,
    cfg: ProjectConfig,
    bootstrap_seed: int,
    bootstrap_resamples: int,
) -> tuple[dict[str, object], list[str], list[dict[str, object]], list[dict[str, object]]]:
    boards, ensemble_available, rubric_available, systems = summary_leaderboards(
        judgments=judgments,
        pairs=pairs,
        predictions=predictions,
        seed=bootstrap_seed,
    )
    leaderboard_bootstrap_by_system = leaderboard_bootstrap(
        pairs=pairs,
        predictions=predictions,
        systems=systems,
        boards=boards,
        resamples=bootstrap_resamples,
        confidence_level=cfg.evaluation.confidence_level,
        seed=bootstrap_seed,
    )
    conflict_ci = bootstrap_interval(
        pairs,
        conflict_rate,
        resamples=bootstrap_resamples,
        confidence_level=cfg.evaluation.confidence_level,
        seed=bootstrap_seed,
    )
    summary = summary_payload(
        judgments=judgments,
        pairs=pairs,
        predictions=predictions,
        boards=boards,
        ensemble_available=ensemble_available,
        rubric_available=rubric_available,
        leaderboard_bootstrap_by_system=leaderboard_bootstrap_by_system,
        conflict_ci=conflict_ci,
    )
    method_rows = summary_method_rows(
        boards=boards,
        ensemble_available=ensemble_available,
        rubric_available=rubric_available,
        predictions_available=bool(predictions),
    )
    method_comparison_rows = build_method_comparison_rows(
        method_rows,
        balanced_board=boards["balanced_leaderboard"],
        balanced_board_conf=boards["balanced_leaderboard_conf"],
    )
    summary["method_comparison"] = method_comparison_rows
    return summary, systems, method_rows, method_comparison_rows


def run_summarize_results(args: argparse.Namespace) -> int:
    cfg = ProjectConfig()
    judgment_path = Path(args.judgments or cfg.dataset.judgment_path)
    pair_path = Path(args.pairs or cfg.dataset.pair_path)
    prediction_path = Path(args.predictions or cfg.dataset.prediction_path)
    summary_path = Path(args.summary_out or cfg.dataset.summary_path)

    judgments = load_judgments(judgment_path)
    pairs = load_pairs(pair_path)
    predictions = load_predictions(prediction_path)
    bootstrap_seed = resolve_seed(args.seed, default=cfg.dataset.random_seed)
    bootstrap_resamples = args.bootstrap_resamples or cfg.evaluation.bootstrap_resamples
    summary, systems, method_rows, method_comparison_rows = build_summary_outputs(
        judgments=judgments,
        pairs=pairs,
        predictions=predictions,
        cfg=cfg,
        bootstrap_seed=bootstrap_seed,
        bootstrap_resamples=bootstrap_resamples,
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_leaderboard_csv(summary_path.parent, systems=systems, summary=summary)
    write_metrics_csv(
        summary_path.parent,
        summary=summary,
        predictions_available=bool(predictions),
    )
    write_method_csvs(
        summary_path.parent,
        systems=systems,
        method_rows=method_rows,
        method_comparison_rows=method_comparison_rows,
        boards={
            "balanced_leaderboard": summary["balanced_leaderboard"],
            "balanced_leaderboard_conf": summary["balanced_leaderboard_conf"],
        },
    )
    write_method_cost_csv(
        summary_path.parent,
        method_cost=summary["method_cost"],
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def run_fit_length_control(args: argparse.Namespace) -> int:
    cfg = ProjectConfig()
    pair_path = Path(args.pairs or cfg.dataset.pair_path)
    model_path = Path(args.model_out or cfg.artifacts.model_path)
    prediction_path = Path(args.predictions_out or cfg.dataset.prediction_path)
    pairs = load_pairs(pair_path)
    if not pairs:
        raise RuntimeError(f"no pair records found at {pair_path}")

    raw_model = fit_bradley_terry(pairs, cfg.debias)
    model = fit_length_control(pairs, cfg.debias)
    predictions = predict_all(raw_model, model, pairs)
    save_model(
        model_path,
        ComparisonModelBundle(raw_model=raw_model, length_control_model=model),
    )
    write_jsonl(prediction_path, (to_dict(row) for row in predictions))
    print(
        f"wrote Bradley-Terry plus length-control models to {model_path} "
        f"and {len(predictions)} predictions to {prediction_path}"
    )
    return 0


def register_fit_length_control(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "fit-length-control",
        help="Fit a post-hoc length-control comparison model",
    )
    parser.add_argument("--pairs", type=str, default=None, help="Pair JSONL path")
    parser.add_argument("--model-out", type=str, default=None, help="Model JSON path")
    parser.add_argument(
        "--predictions-out", type=str, default=None, help="Prediction JSONL path"
    )
    parser.set_defaults(func=run_fit_length_control)


def register_summarize_results(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "summarize-results",
        help="Summarize experiment outputs",
    )
    parser.add_argument(
        "--judgments", type=str, default=None, help="Judgment JSONL path"
    )
    parser.add_argument("--pairs", type=str, default=None, help="Pair JSONL path")
    parser.add_argument(
        "--predictions", type=str, default=None, help="Prediction JSONL path"
    )
    parser.add_argument(
        "--summary-out", type=str, default=None, help="Summary JSON path"
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=None,
        help="Bootstrap resample count",
    )
    parser.add_argument("--seed", type=int, default=None, help="Bootstrap seed")
    parser.set_defaults(func=run_summarize_results)
