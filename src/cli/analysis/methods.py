from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from debias import (
    balanced_confidence_leaderboard,
    balanced_leaderboard as balanced_method_leaderboard,
    consensus_vote_leaderboard,
    fixed_ab_leaderboard,
    fixed_ba_leaderboard,
    length_controlled_leaderboard as length_controlled_method_leaderboard,
    multi_judge_ensemble_leaderboard,
    randomized_order_leaderboard,
    raw_model_leaderboard,
    rubric_based_leaderboard,
    single_pass_leaderboard,
)
from debias.common import aggregate_scores, pair_key, prediction_weight
from evaluation.stats import (
    agreement_consistency_matrix,
    conflict_rate,
    mean_agreement_confidence,
    mean_final_confidence,
    pairwise_rank_flips,
    position_bias,
    position_consistency,
    preference_fairness_gap,
    preference_fairness_score,
    prefers_first_rate,
    repeated_judgment_disagreement_rate,
    spearman_rank_correlation,
)


def prediction_leaderboard(
    predictions, *, field: str, weighted: bool
) -> dict[str, float]:
    return aggregate_scores(
        predictions,
        system_id_fn=lambda prediction: prediction.candidate_system_id,
        score_fn=lambda prediction: getattr(prediction, field),
        weight_fn=lambda prediction: prediction_weight(
            prediction, weighted=weighted
        ),
    )


def confidence_mass_by_system(predictions) -> dict[str, float]:
    totals = defaultdict(float)
    for prediction in predictions:
        totals[prediction.candidate_system_id] += prediction.judge_weight
    return dict(sorted(totals.items()))


def rubric_summary(judgments) -> dict[str, object]:
    rubric_rows = [row for row in judgments if row.parsed_rubric]
    if not rubric_rows:
        return {}
    dimensions = [
        "correctness",
        "instruction_following",
        "relevance",
        "clarity",
        "final",
    ]
    summary: dict[str, object] = {
        "num_rubric_judgments": len(rubric_rows),
        "criteria": {},
    }
    for dimension in dimensions:
        counts = {"A": 0, "B": 0, "T": 0}
        for row in rubric_rows:
            if row.parsed_rubric is None:
                continue
            label = row.parsed_rubric.get(dimension)
            if label in counts:
                counts[label] += 1
        total = sum(counts.values())
        summary["criteria"][dimension] = {
            "prefer_a_rate": (counts["A"] / total if total else 0.0),
            "prefer_b_rate": (counts["B"] / total if total else 0.0),
            "tie_rate": (counts["T"] / total if total else 0.0),
        }
    return summary


def pair_row_key(row) -> tuple[str, str, str]:
    return pair_key(
        row.instruction_id,
        row.candidate_system_id,
        row.baseline_system_id,
    )


def rubric_pair_coverage(judgments, pairs) -> bool:
    pair_keys = {pair_row_key(pair) for pair in pairs}
    rubric_pair_keys = {
        pair_row_key(row) for row in judgments if row.parsed_rubric is not None
    }
    return bool(pair_keys) and pair_keys <= rubric_pair_keys


def rubric_judgment_count(judgments) -> int:
    return sum(1 for row in judgments if row.parsed_rubric is not None)


def primary_judgment_counts(pairs, judgments) -> dict[tuple[str, str, str], int]:
    primary_models = {pair_row_key(pair): pair.judge_model for pair in pairs}
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for row in judgments:
        key = pair_row_key(row)
        if primary_models.get(key) == row.judge_model:
            counts[key] += 1
    return counts


def method_cost_rows(
    *,
    judgments,
    pairs,
    ensemble_available: bool,
    rubric_available: bool,
    predictions_available: bool,
) -> list[dict[str, object]]:
    num_pairs = len(pairs)
    if num_pairs == 0:
        return []

    primary_counts = primary_judgment_counts(pairs, judgments)
    total_primary_calls = sum(primary_counts.values())
    total_all_calls = len(judgments)

    rows = [
        {
            "method": "single_pass",
            "judge_calls_per_pair": 1.0,
            "total_judge_calls": num_pairs,
            "cost_basis": "theoretical_minimum",
        },
        {
            "method": "fixed_ab",
            "judge_calls_per_pair": 1.0,
            "total_judge_calls": num_pairs,
            "cost_basis": "theoretical_minimum",
        },
        {
            "method": "fixed_ba",
            "judge_calls_per_pair": 1.0,
            "total_judge_calls": num_pairs,
            "cost_basis": "theoretical_minimum",
        },
        {
            "method": "randomized_order",
            "judge_calls_per_pair": 1.0,
            "total_judge_calls": num_pairs,
            "cost_basis": "theoretical_minimum",
        },
        {
            "method": "balanced_swap_average",
            "judge_calls_per_pair": 2.0,
            "total_judge_calls": 2 * num_pairs,
            "cost_basis": "theoretical_minimum",
        },
        {
            "method": "balanced_confidence_weighted",
            "judge_calls_per_pair": total_primary_calls / num_pairs,
            "total_judge_calls": total_primary_calls,
            "cost_basis": "observed_primary_judge_calls",
        },
        {
            "method": "consensus_vote",
            "judge_calls_per_pair": total_all_calls / num_pairs,
            "total_judge_calls": total_all_calls,
            "cost_basis": "observed_all_judge_calls",
        },
    ]
    if rubric_available:
        rubric_calls = rubric_judgment_count(judgments)
        rows.append(
            {
                "method": "rubric_based",
                "judge_calls_per_pair": rubric_calls / num_pairs,
                "total_judge_calls": rubric_calls,
                "cost_basis": "observed_rubric_judge_calls",
            }
        )
    if ensemble_available:
        rows.append(
            {
                "method": "multi_judge_ensemble",
                "judge_calls_per_pair": total_all_calls / num_pairs,
                "total_judge_calls": total_all_calls,
                "cost_basis": "observed_all_judge_calls",
            }
        )
    if predictions_available:
        rows.extend(
            [
                {
                    "method": "raw_fitted_model",
                    "judge_calls_per_pair": total_primary_calls / num_pairs,
                    "total_judge_calls": total_primary_calls,
                    "cost_basis": "observed_primary_judge_calls",
                },
                {
                    "method": "length_controlled_model",
                    "judge_calls_per_pair": total_primary_calls / num_pairs,
                    "total_judge_calls": total_primary_calls,
                    "cost_basis": "observed_primary_judge_calls",
                },
            ]
        )
    return rows


def build_method_comparison_rows(
    method_rows: list[dict],
    *,
    balanced_board: dict[str, float],
    balanced_board_conf: dict[str, float],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in method_rows:
        reference_scores = balanced_board_conf if row["weighted"] else balanced_board
        scores = row["scores"]
        deltas = [
            abs(scores.get(system_id, 0.0) - reference_scores.get(system_id, 0.0))
            for system_id in reference_scores
        ]
        rows.append(
            {
                "method": row["method"],
                "family": row["family"],
                "weighted": row["weighted"],
                "reference_method": (
                    "balanced_confidence_weighted"
                    if row["weighted"]
                    else "balanced_swap_average"
                ),
                "num_systems": len(reference_scores),
                "mean_abs_delta_vs_reference": (
                    sum(deltas) / len(deltas) if deltas else 0.0
                ),
                "max_abs_delta_vs_reference": max(deltas) if deltas else 0.0,
                "spearman_vs_reference": spearman_rank_correlation(
                    scores, reference_scores
                ),
                "pairwise_rank_flips_vs_reference": pairwise_rank_flips(
                    scores, reference_scores
                ),
            }
        )
    return rows


@dataclass(frozen=True)
class BoardSpec:
    key: str
    build: Callable[..., dict[str, float]]
    availability_flag: str | None = None


@dataclass(frozen=True)
class MethodSpec:
    method: str
    family: str
    cluster: str
    source: str
    weighted: bool
    summary_key: str
    availability_flag: str | None = None


@dataclass(frozen=True)
class LeaderboardCsvColumn:
    column_name: str
    summary_key: str


BOARD_SPECS = (
    BoardSpec(
        key="single_pass_leaderboard",
        build=lambda *, pairs, **_: single_pass_leaderboard(pairs),
    ),
    BoardSpec(
        key="ab_leaderboard",
        build=lambda *, pairs, **_: fixed_ab_leaderboard(pairs, weighted=False),
    ),
    BoardSpec(
        key="ba_leaderboard",
        build=lambda *, pairs, **_: fixed_ba_leaderboard(pairs, weighted=False),
    ),
    BoardSpec(
        key="randomized_leaderboard",
        build=lambda *, pairs, seed, **_: randomized_order_leaderboard(
            pairs, weighted=False, seed=seed
        ),
    ),
    BoardSpec(
        key="balanced_leaderboard",
        build=lambda *, pairs, **_: balanced_method_leaderboard(pairs, weighted=False),
    ),
    BoardSpec(
        key="ab_leaderboard_conf",
        build=lambda *, pairs, **_: fixed_ab_leaderboard(pairs, weighted=True),
    ),
    BoardSpec(
        key="ba_leaderboard_conf",
        build=lambda *, pairs, **_: fixed_ba_leaderboard(pairs, weighted=True),
    ),
    BoardSpec(
        key="randomized_leaderboard_conf",
        build=lambda *, pairs, seed, **_: randomized_order_leaderboard(
            pairs, weighted=True, seed=seed
        ),
    ),
    BoardSpec(
        key="balanced_leaderboard_conf",
        build=lambda *, pairs, **_: balanced_confidence_leaderboard(pairs),
    ),
    BoardSpec(
        key="consensus_leaderboard",
        build=lambda *, pairs, judgments, **_: consensus_vote_leaderboard(
            pairs, judgments, weighted=False
        ),
    ),
    BoardSpec(
        key="consensus_leaderboard_conf",
        build=lambda *, pairs, judgments, **_: consensus_vote_leaderboard(
            pairs, judgments, weighted=True
        ),
    ),
    BoardSpec(
        key="rubric_based_leaderboard",
        availability_flag="rubric",
        build=lambda *, pairs, judgments, **_: rubric_based_leaderboard(
            pairs, judgments, weighted=False
        ),
    ),
    BoardSpec(
        key="rubric_based_leaderboard_conf",
        availability_flag="rubric",
        build=lambda *, pairs, judgments, **_: rubric_based_leaderboard(
            pairs, judgments, weighted=True
        ),
    ),
    BoardSpec(
        key="multi_judge_ensemble_leaderboard",
        availability_flag="ensemble",
        build=lambda *, pairs, judgments, **_: multi_judge_ensemble_leaderboard(
            pairs, judgments, weighted=False
        ),
    ),
    BoardSpec(
        key="multi_judge_ensemble_leaderboard_conf",
        availability_flag="ensemble",
        build=lambda *, pairs, judgments, **_: multi_judge_ensemble_leaderboard(
            pairs, judgments, weighted=True
        ),
    ),
    BoardSpec(
        key="raw_leaderboard",
        availability_flag="predictions",
        build=lambda *, predictions, **_: raw_model_leaderboard(
            predictions, weighted=False
        ),
    ),
    BoardSpec(
        key="raw_leaderboard_conf",
        availability_flag="predictions",
        build=lambda *, predictions, **_: raw_model_leaderboard(
            predictions, weighted=True
        ),
    ),
    BoardSpec(
        key="length_controlled_leaderboard",
        availability_flag="predictions",
        build=lambda *, predictions, **_: length_controlled_method_leaderboard(
            predictions, weighted=False
        ),
    ),
    BoardSpec(
        key="length_controlled_leaderboard_conf",
        availability_flag="predictions",
        build=lambda *, predictions, **_: length_controlled_method_leaderboard(
            predictions, weighted=True
        ),
    ),
)

METHOD_SPECS = (
    MethodSpec(
        method="single_pass",
        family="anchor",
        cluster="stability_anchor",
        source="single initial AB judge call without repetition",
        weighted=False,
        summary_key="single_pass_leaderboard",
    ),
    MethodSpec(
        method="fixed_ab",
        family="anchor",
        cluster="position_anchor",
        source="single-order judge outcome",
        weighted=False,
        summary_key="ab_leaderboard",
    ),
    MethodSpec(
        method="fixed_ba",
        family="anchor",
        cluster="position_anchor",
        source="reversed single-order judge outcome",
        weighted=False,
        summary_key="ba_leaderboard",
    ),
    MethodSpec(
        method="randomized_order",
        family="position_debias",
        cluster="position_debias",
        source="seeded random pick of AB or BA per pair",
        weighted=False,
        summary_key="randomized_leaderboard",
    ),
    MethodSpec(
        method="balanced_swap_average",
        family="position_debias",
        cluster="position_debias",
        source="average of AB and BA",
        weighted=False,
        summary_key="balanced_leaderboard",
    ),
    MethodSpec(
        method="balanced_confidence_weighted",
        family="position_stability_debias",
        cluster="position_stability_debias",
        source="balanced scores weighted by agreement confidence",
        weighted=True,
        summary_key="balanced_leaderboard_conf",
    ),
    MethodSpec(
        method="consensus_vote",
        family="stability_debias",
        cluster="stability_debias",
        source="modal outcome across all available judgments for a pair",
        weighted=True,
        summary_key="consensus_leaderboard_conf",
    ),
    MethodSpec(
        method="rubric_based",
        family="elicitation_debias",
        cluster="elicitation_debias",
        source="criterion-level aggregation over correctness, instruction-following, relevance, and clarity rubric labels",
        weighted=False,
        summary_key="rubric_based_leaderboard",
        availability_flag="rubric",
    ),
    MethodSpec(
        method="multi_judge_ensemble",
        family="stability_debias",
        cluster="stability_debias",
        source="average of per-judge aggregate scores across distinct judges",
        weighted=False,
        summary_key="multi_judge_ensemble_leaderboard",
        availability_flag="ensemble",
    ),
    MethodSpec(
        method="raw_fitted_model",
        family="model_based_correction",
        cluster="model_based_correction",
        source="Bradley-Terry fit on observed pair outcomes",
        weighted=True,
        summary_key="raw_leaderboard_conf",
        availability_flag="predictions",
    ),
    MethodSpec(
        method="length_controlled_model",
        family="verbosity_debias",
        cluster="verbosity_debias",
        source="counterfactual prediction with the length feature zeroed out",
        weighted=True,
        summary_key="length_controlled_leaderboard_conf",
        availability_flag="predictions",
    ),
)

LEADERBOARD_CSV_COLUMNS = (
    LeaderboardCsvColumn("single_pass_win_rate", "single_pass_leaderboard"),
    LeaderboardCsvColumn("ab_win_rate", "ab_leaderboard"),
    LeaderboardCsvColumn("ba_win_rate", "ba_leaderboard"),
    LeaderboardCsvColumn("randomized_win_rate", "randomized_leaderboard"),
    LeaderboardCsvColumn("balanced_win_rate", "balanced_leaderboard"),
    LeaderboardCsvColumn("ab_win_rate_conf", "ab_leaderboard_conf"),
    LeaderboardCsvColumn("ba_win_rate_conf", "ba_leaderboard_conf"),
    LeaderboardCsvColumn("randomized_win_rate_conf", "randomized_leaderboard_conf"),
    LeaderboardCsvColumn("balanced_win_rate_conf", "balanced_leaderboard_conf"),
    LeaderboardCsvColumn("consensus_vote_win_rate", "consensus_leaderboard"),
    LeaderboardCsvColumn(
        "consensus_vote_win_rate_conf", "consensus_leaderboard_conf"
    ),
    LeaderboardCsvColumn("rubric_based_win_rate", "rubric_based_leaderboard"),
    LeaderboardCsvColumn(
        "rubric_based_win_rate_conf", "rubric_based_leaderboard_conf"
    ),
    LeaderboardCsvColumn(
        "multi_judge_ensemble_win_rate", "multi_judge_ensemble_leaderboard"
    ),
    LeaderboardCsvColumn(
        "multi_judge_ensemble_win_rate_conf",
        "multi_judge_ensemble_leaderboard_conf",
    ),
    LeaderboardCsvColumn("raw_win_rate", "raw_leaderboard"),
    LeaderboardCsvColumn("raw_win_rate_conf", "raw_leaderboard_conf"),
    LeaderboardCsvColumn(
        "length_controlled_win_rate", "length_controlled_leaderboard"
    ),
    LeaderboardCsvColumn(
        "length_controlled_win_rate_conf", "length_controlled_leaderboard_conf"
    ),
    LeaderboardCsvColumn("confidence_mass", "confidence_mass_by_system"),
)


def is_available(
    availability_flag: str | None,
    *,
    ensemble_available: bool,
    rubric_available: bool,
    predictions_available: bool,
) -> bool:
    if availability_flag is None:
        return True
    availability = {
        "ensemble": ensemble_available,
        "rubric": rubric_available,
        "predictions": predictions_available,
    }
    return availability[availability_flag]


def available_method_specs(
    *,
    ensemble_available: bool,
    rubric_available: bool,
    predictions_available: bool,
) -> list[MethodSpec]:
    return [
        spec
        for spec in METHOD_SPECS
        if is_available(
            spec.availability_flag,
            ensemble_available=ensemble_available,
            rubric_available=rubric_available,
            predictions_available=predictions_available,
        )
    ]


def summary_leaderboards(
    *,
    judgments,
    pairs,
    predictions,
    seed: int,
) -> tuple[dict[str, dict[str, float]], bool, bool, list[str]]:
    ensemble_available = (
        len({(row.judge_model, row.judge_prompt_version) for row in judgments}) > 1
    )
    rubric_available = rubric_pair_coverage(judgments, pairs)
    predictions_available = bool(predictions)
    boards: dict[str, dict[str, float]] = {}
    for spec in BOARD_SPECS:
        if is_available(
            spec.availability_flag,
            ensemble_available=ensemble_available,
            rubric_available=rubric_available,
            predictions_available=predictions_available,
        ):
            boards[spec.key] = spec.build(
                judgments=judgments,
                pairs=pairs,
                predictions=predictions,
                seed=seed,
            )
        else:
            boards[spec.key] = {}
    systems = sorted({pair.candidate_system_id for pair in pairs})
    return boards, ensemble_available, rubric_available, systems


def option_a_method_matrix(
    *,
    ensemble_available: bool,
    rubric_available: bool,
    predictions_available: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in METHOD_SPECS:
        row: dict[str, object] = {
            "method": spec.method,
            "cluster": spec.cluster,
            "source": spec.source,
        }
        if spec.availability_flag is not None:
            row["available"] = is_available(
                spec.availability_flag,
                ensemble_available=ensemble_available,
                rubric_available=rubric_available,
                predictions_available=predictions_available,
            )
        rows.append(row)
    return rows


def summary_method_rows(
    *,
    boards: dict[str, dict[str, float]],
    ensemble_available: bool,
    rubric_available: bool,
    predictions_available: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in available_method_specs(
        ensemble_available=ensemble_available,
        rubric_available=rubric_available,
        predictions_available=predictions_available,
    ):
        rows.append(
            {
                "method": spec.method,
                "family": spec.family,
                "weighted": spec.weighted,
                "scores": boards[spec.summary_key],
            }
        )
    return rows


def summary_payload(
    *,
    judgments,
    pairs,
    predictions,
    boards: dict[str, dict[str, float]],
    ensemble_available: bool,
    rubric_available: bool,
    leaderboard_bootstrap_by_system: dict[str, object],
    conflict_ci: tuple[float, float],
) -> dict[str, object]:
    predictions_available = bool(predictions)
    summary = {
        "num_judgments": len(judgments),
        "num_pairs": len(pairs),
        "num_predictions": len(predictions),
        "prefers_first_rate": prefers_first_rate(judgments),
        "preference_fairness_gap": preference_fairness_gap(judgments),
        "preference_fairness_score": preference_fairness_score(judgments),
        "conflict_rate": conflict_rate(pairs),
        "position_bias": position_bias(pairs),
        "position_consistency": position_consistency(pairs),
        "agreement_consistency_matrix": agreement_consistency_matrix(pairs),
        "mean_agreement_confidence": mean_agreement_confidence(pairs),
        "mean_final_confidence": mean_final_confidence(pairs),
        "repeated_judgment_disagreement_rate": repeated_judgment_disagreement_rate(
            judgments
        ),
        "confidence_mass_by_system": (
            confidence_mass_by_system(predictions) if predictions_available else {}
        ),
        "spearman_randomized_vs_balanced": spearman_rank_correlation(
            boards["randomized_leaderboard"], boards["balanced_leaderboard"]
        ),
        "pairwise_rank_flips_randomized_vs_balanced": pairwise_rank_flips(
            boards["randomized_leaderboard"], boards["balanced_leaderboard"]
        ),
        "spearman_ab_vs_balanced": spearman_rank_correlation(
            boards["ab_leaderboard"], boards["balanced_leaderboard"]
        ),
        "pairwise_rank_flips_ab_vs_balanced": pairwise_rank_flips(
            boards["ab_leaderboard"], boards["balanced_leaderboard"]
        ),
        "spearman_ba_vs_balanced": spearman_rank_correlation(
            boards["ba_leaderboard"], boards["balanced_leaderboard"]
        ),
        "pairwise_rank_flips_ba_vs_balanced": pairwise_rank_flips(
            boards["ba_leaderboard"], boards["balanced_leaderboard"]
        ),
        "spearman_consensus_vs_balanced_conf": spearman_rank_correlation(
            boards["consensus_leaderboard_conf"],
            boards["balanced_leaderboard_conf"],
        ),
        "pairwise_rank_flips_consensus_vs_balanced_conf": pairwise_rank_flips(
            boards["consensus_leaderboard_conf"],
            boards["balanced_leaderboard_conf"],
        ),
        "spearman_ensemble_vs_balanced": (
            spearman_rank_correlation(
                boards["multi_judge_ensemble_leaderboard"],
                boards["balanced_leaderboard"],
            )
            if ensemble_available
            else None
        ),
        "pairwise_rank_flips_ensemble_vs_balanced": (
            pairwise_rank_flips(
                boards["multi_judge_ensemble_leaderboard"],
                boards["balanced_leaderboard"],
            )
            if ensemble_available
            else None
        ),
        "option_a_method_matrix": option_a_method_matrix(
            ensemble_available=ensemble_available,
            rubric_available=rubric_available,
            predictions_available=predictions_available,
        ),
        "method_cost": method_cost_rows(
            judgments=judgments,
            pairs=pairs,
            ensemble_available=ensemble_available,
            rubric_available=rubric_available,
            predictions_available=predictions_available,
        ),
        "rubric_summary": rubric_summary(judgments),
        "bootstrap": {
            "conflict_rate": {"estimate": conflict_rate(pairs), "ci": conflict_ci},
            "leaderboards_by_system": leaderboard_bootstrap_by_system,
        },
    }
    summary.update(boards)
    if predictions_available:
        summary.update(
            {
                "spearman_raw_vs_lc": spearman_rank_correlation(
                    boards["raw_leaderboard"],
                    boards["length_controlled_leaderboard"],
                ),
                "pairwise_rank_flips_raw_vs_lc": pairwise_rank_flips(
                    boards["raw_leaderboard"],
                    boards["length_controlled_leaderboard"],
                ),
                "spearman_raw_conf_vs_lc_conf": spearman_rank_correlation(
                    boards["raw_leaderboard_conf"],
                    boards["length_controlled_leaderboard_conf"],
                ),
                "pairwise_rank_flips_raw_conf_vs_lc_conf": pairwise_rank_flips(
                    boards["raw_leaderboard_conf"],
                    boards["length_controlled_leaderboard_conf"],
                ),
            }
        )
    return summary
