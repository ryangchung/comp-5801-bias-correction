from __future__ import annotations

import csv
from pathlib import Path

from .methods import LEADERBOARD_CSV_COLUMNS


def write_leaderboard_csv(
    summary_dir: Path,
    *,
    systems: list[str],
    summary: dict[str, object],
) -> None:
    with (summary_dir / "leaderboards.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["system_id"]
            + [column.column_name for column in LEADERBOARD_CSV_COLUMNS],
        )
        writer.writeheader()
        for system_id in systems:
            row = {"system_id": system_id}
            for column in LEADERBOARD_CSV_COLUMNS:
                row[column.column_name] = summary[column.summary_key].get(
                    system_id,
                    0.0,
                )
            writer.writerow(row)


def write_metrics_csv(
    summary_dir: Path,
    *,
    summary: dict[str, object],
    predictions_available: bool,
) -> None:
    metric_names = [
        "prefers_first_rate",
        "preference_fairness_gap",
        "preference_fairness_score",
        "conflict_rate",
        "position_bias",
        "position_consistency",
        "mean_agreement_confidence",
        "mean_final_confidence",
        "repeated_judgment_disagreement_rate",
        "spearman_randomized_vs_balanced",
        "pairwise_rank_flips_randomized_vs_balanced",
        "spearman_ab_vs_balanced",
        "pairwise_rank_flips_ab_vs_balanced",
        "spearman_ba_vs_balanced",
        "pairwise_rank_flips_ba_vs_balanced",
        "spearman_consensus_vs_balanced_conf",
        "pairwise_rank_flips_consensus_vs_balanced_conf",
        "spearman_ensemble_vs_balanced",
        "pairwise_rank_flips_ensemble_vs_balanced",
    ]
    if predictions_available:
        metric_names.extend(
            [
                "spearman_raw_vs_lc",
                "spearman_raw_conf_vs_lc_conf",
                "pairwise_rank_flips_raw_vs_lc",
                "pairwise_rank_flips_raw_conf_vs_lc_conf",
            ]
        )
    with (summary_dir / "summary_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value"])
        writer.writeheader()
        for key in metric_names:
            writer.writerow({"metric": key, "value": summary.get(key)})


def write_method_cost_csv(
    summary_dir: Path,
    *,
    method_cost: list[dict[str, object]],
) -> None:
    with (summary_dir / "method_costs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "judge_calls_per_pair",
                "total_judge_calls",
                "cost_basis",
            ],
        )
        writer.writeheader()
        for row in method_cost:
            writer.writerow(row)


def write_method_csvs(
    summary_dir: Path,
    *,
    systems: list[str],
    method_rows: list[dict[str, object]],
    method_comparison_rows: list[dict[str, object]],
    boards: dict[str, dict[str, float]],
) -> None:
    balanced_board = boards["balanced_leaderboard"]
    balanced_board_conf = boards["balanced_leaderboard_conf"]
    baseline_rank_conf = {
        system_id: idx
        for idx, (system_id, _) in enumerate(
            sorted(balanced_board_conf.items(), key=lambda item: (-item[1], item[0]))
        )
    }
    baseline_rank = {
        system_id: idx
        for idx, (system_id, _) in enumerate(
            sorted(balanced_board.items(), key=lambda item: (-item[1], item[0]))
        )
    }
    with (summary_dir / "evaluation_methods.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "family",
                "weighted",
                "system_id",
                "win_rate",
                "delta_vs_balanced",
                "rank_flip_vs_balanced",
            ],
        )
        writer.writeheader()
        for row in method_rows:
            scores = row["scores"]
            weighted = bool(row["weighted"])
            rank = {
                system_id: idx
                for idx, (system_id, _) in enumerate(
                    sorted(scores.items(), key=lambda item: (-item[1], item[0]))
                )
            }
            balanced_reference = balanced_board_conf if weighted else balanced_board
            reference_rank = baseline_rank_conf if weighted else baseline_rank
            for system_id in systems:
                writer.writerow(
                    {
                        "method": row["method"],
                        "family": row["family"],
                        "weighted": weighted,
                        "system_id": system_id,
                        "win_rate": scores.get(system_id, 0.0),
                        "delta_vs_balanced": scores.get(system_id, 0.0)
                        - balanced_reference.get(system_id, 0.0),
                        "rank_flip_vs_balanced": int(
                            rank.get(system_id, 0)
                            != reference_rank.get(system_id, 0)
                        ),
                    }
                )

    with (summary_dir / "method_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "family",
                "weighted",
                "reference_method",
                "num_systems",
                "mean_abs_delta_vs_reference",
                "max_abs_delta_vs_reference",
                "spearman_vs_reference",
                "pairwise_rank_flips_vs_reference",
            ],
        )
        writer.writeheader()
        for row in method_comparison_rows:
            writer.writerow(row)
