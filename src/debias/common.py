from __future__ import annotations

from collections import defaultdict

from config import JudgmentRecord, PairRecord, PredictionRecord
from evaluation.core import judgment_score


def aggregate_scores(
    rows,
    *,
    system_id_fn,
    score_fn,
    weight_fn,
) -> dict[str, float]:
    sums = defaultdict(float)
    weights = defaultdict(float)
    for row in rows:
        system_id = system_id_fn(row)
        weight = weight_fn(row)
        sums[system_id] += weight * score_fn(row)
        weights[system_id] += weight
    return {
        system_id: (sums[system_id] / weights[system_id] if weights[system_id] else 0.0)
        for system_id in sorted(sums)
    }


def pair_weight(pair: PairRecord, *, weighted: bool) -> float:
    return pair.judge_weight if weighted else 1.0


def prediction_weight(prediction: PredictionRecord, *, weighted: bool) -> float:
    return prediction.judge_weight if weighted else 1.0


def pair_key(
    instruction_id: str,
    candidate_system_id: str,
    baseline_system_id: str,
) -> tuple[str, str, str]:
    return (instruction_id, candidate_system_id, baseline_system_id)


def judge_key(row: JudgmentRecord) -> tuple[str, str]:
    return (row.judge_model, row.judge_prompt_version)


def canonical_judgment_score(row: JudgmentRecord) -> float:
    return judgment_score(row)
