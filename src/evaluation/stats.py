from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable
from typing import TypeVar

import numpy as np
from scipy.stats import spearmanr

from config import JudgmentRecord, PairRecord

T = TypeVar("T")
_OUTCOME_LABELS = ("win", "tie", "loss")
_RepeatedJudgmentKey = tuple[str, str, str, str, str, str, str, str]


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def bootstrap_interval(
    items: list[T],
    statistic: Callable[[list[T]], float],
    *,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    if not items:
        return (0.0, 0.0)
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        draw = [rng.choice(items) for _ in range(len(items))]
        samples.append(statistic(draw))
    alpha = 1.0 - confidence_level
    low = float(np.quantile(samples, alpha / 2))
    high = float(np.quantile(samples, 1 - alpha / 2))
    return low, high


def conflict_rate(pairs: list[PairRecord]) -> float:
    if not pairs:
        return 0.0
    conflicts = sum(1 for pair in pairs if pair.agreement_state == "direct_conflict")
    return conflicts / len(pairs)


def _outcome_bucket(value: float) -> str:
    if value == 1.0:
        return "win"
    if value == 0.5:
        return "tie"
    if value == 0.0:
        return "loss"
    raise ValueError(f"unsupported canonical outcome value: {value}")


def agreement_consistency_matrix(pairs: list[PairRecord]) -> dict[str, object]:
    counts = {
        ab_label: {ba_label: 0 for ba_label in _OUTCOME_LABELS}
        for ab_label in _OUTCOME_LABELS
    }
    if not pairs:
        return {
            "labels": list(_OUTCOME_LABELS),
            "counts": counts,
            "row_rates": {
                ab_label: {ba_label: 0.0 for ba_label in _OUTCOME_LABELS}
                for ab_label in _OUTCOME_LABELS
            },
            "exact_match_rate": 0.0,
        }

    exact_matches = 0
    for pair in pairs:
        ab_label = _outcome_bucket(pair.y_ab)
        ba_label = _outcome_bucket(pair.y_ba)
        counts[ab_label][ba_label] += 1
        if ab_label == ba_label:
            exact_matches += 1

    row_rates = {}
    for ab_label in _OUTCOME_LABELS:
        row_total = sum(counts[ab_label].values())
        row_rates[ab_label] = {
            ba_label: (
                counts[ab_label][ba_label] / row_total if row_total else 0.0
            )
            for ba_label in _OUTCOME_LABELS
        }

    return {
        "labels": list(_OUTCOME_LABELS),
        "counts": counts,
        "row_rates": row_rates,
        "exact_match_rate": exact_matches / len(pairs),
    }


def position_bias(pairs: list[PairRecord]) -> float:
    if not pairs:
        return 0.0
    winrate_ab = _mean([pair.y_ab for pair in pairs])
    winrate_ba = _mean([pair.y_ba for pair in pairs])
    return abs(winrate_ab - winrate_ba)


def position_consistency(pairs: list[PairRecord]) -> float:
    return 1.0 - conflict_rate(pairs)


def prefers_first_rate(judgments: list[JudgmentRecord]) -> float:
    if not judgments:
        return 0.0
    first_wins = sum(1 for row in judgments if row.parsed_label == "A")
    return first_wins / len(judgments)


def preference_fairness_gap(judgments: list[JudgmentRecord]) -> float:
    return prefers_first_rate(judgments) - 0.5


def preference_fairness_score(judgments: list[JudgmentRecord]) -> float:
    return max(0.0, 1.0 - 2.0 * abs(preference_fairness_gap(judgments)))


def mean_agreement_confidence(pairs: list[PairRecord]) -> float:
    return _mean([pair.agreement_confidence for pair in pairs])


def mean_final_confidence(pairs: list[PairRecord]) -> float:
    return _mean([pair.agreement_confidence_final for pair in pairs])


def _repeat_group_key(row: JudgmentRecord) -> _RepeatedJudgmentKey:
    return (
        row.instruction_id,
        row.candidate_system_id,
        row.baseline_system_id,
        row.ordering,
        row.judge_model,
        row.judge_prompt_version,
        row.response_a_hash,
        row.response_b_hash,
    )


def repeated_judgment_disagreement_rate(
    judgments: list[JudgmentRecord],
) -> float | None:
    grouped: dict[_RepeatedJudgmentKey, list[JudgmentRecord]] = defaultdict(list)
    for row in judgments:
        grouped[_repeat_group_key(row)].append(row)

    disagreements = []
    for rows in grouped.values():
        if len(rows) <= 1:
            continue
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[row.parsed_label] += 1
        modal_count = max(counts.values())
        disagreements.append(1.0 - (modal_count / len(rows)))

    if not disagreements:
        return None
    return sum(disagreements) / len(disagreements)


def rank_order(scores: dict[str, float]) -> list[str]:
    return [
        system_id
        for system_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]


def pairwise_rank_flips(before: dict[str, float], after: dict[str, float]) -> int:
    systems = sorted(set(before) & set(after))
    flips = 0
    for idx, a in enumerate(systems):
        for b in systems[idx + 1 :]:
            before_sign = before[a] >= before[b]
            after_sign = after[a] >= after[b]
            if before_sign != after_sign:
                flips += 1
    return flips


def spearman_rank_correlation(
    before: dict[str, float], after: dict[str, float]
) -> float:
    systems = sorted(set(before) & set(after))
    if len(systems) < 2:
        return 1.0
    before_vals = [before[system] for system in systems]
    after_vals = [after[system] for system in systems]
    return float(spearmanr(before_vals, after_vals).statistic)
