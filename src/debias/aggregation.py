from __future__ import annotations

from collections import defaultdict

from config import JudgmentRecord, PairRecord

from .common import (
    aggregate_scores,
    canonical_judgment_score,
    judge_key,
    pair_key,
    pair_weight,
)
from evaluation.core import canonicalize_label


RUBRIC_DIMENSIONS = (
    "correctness",
    "instruction_following",
    "relevance",
    "clarity",
)


def _consensus_score(judgments: list[JudgmentRecord]) -> float:
    counts: dict[float, int] = defaultdict(int)
    for row in judgments:
        counts[canonical_judgment_score(row)] += 1
    best = max(counts.values())
    modal_values = sorted(value for value, count in counts.items() if count == best)
    return sum(modal_values) / len(modal_values)


def _rubric_judgment_score(row: JudgmentRecord) -> float:
    if row.parsed_rubric is None:
        raise ValueError("rubric judgment score requires parsed rubric labels")
    scores = [
        canonicalize_label(
            parsed_label=row.parsed_rubric[dimension],
            candidate_slot=row.candidate_slot,
        )
        for dimension in RUBRIC_DIMENSIONS
    ]
    return sum(scores) / len(scores)


def consensus_vote_leaderboard(
    pairs: list[PairRecord],
    judgments: list[JudgmentRecord],
    *,
    weighted: bool = True,
) -> dict[str, float]:
    grouped: dict[tuple[str, str, str], list[JudgmentRecord]] = defaultdict(list)
    for row in judgments:
        grouped[
            pair_key(
                row.instruction_id,
                row.candidate_system_id,
                row.baseline_system_id,
            )
        ].append(row)

    def _score_pair(pair: PairRecord) -> float:
        key = pair_key(
            pair.instruction_id,
            pair.candidate_system_id,
            pair.baseline_system_id,
        )
        pair_judgments = grouped.get(key)
        if pair_judgments:
            return _consensus_score(pair_judgments)
        return pair.y_pos_balanced

    return aggregate_scores(
        pairs,
        system_id_fn=lambda pair: pair.candidate_system_id,
        score_fn=_score_pair,
        weight_fn=lambda pair: pair_weight(pair, weighted=weighted),
    )


def multi_judge_ensemble_leaderboard(
    pairs: list[PairRecord],
    judgments: list[JudgmentRecord],
    *,
    weighted: bool = False,
) -> dict[str, float]:
    grouped: dict[tuple[str, str, str], dict[tuple[str, str], list[JudgmentRecord]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for row in judgments:
        grouped[
            pair_key(
                row.instruction_id,
                row.candidate_system_id,
                row.baseline_system_id,
            )
        ][judge_key(row)].append(row)

    pair_index = {
        pair_key(
            pair.instruction_id,
            pair.candidate_system_id,
            pair.baseline_system_id,
        ): pair
        for pair in pairs
    }

    ensemble_pairs = []
    for key, judge_groups in grouped.items():
        if not judge_groups:
            continue
        pair = pair_index.get(key)
        candidate_system_id = key[1]
        judge_scores = []
        for rows in judge_groups.values():
            scores = [canonical_judgment_score(row) for row in rows]
            judge_scores.append(sum(scores) / len(scores))
        score = sum(judge_scores) / len(judge_scores)
        ensemble_pairs.append(
            {
                "candidate_system_id": candidate_system_id,
                "score": score,
                "weight": (
                    pair_weight(pair, weighted=weighted) if pair is not None else 1.0
                ),
            }
        )

    return aggregate_scores(
        ensemble_pairs,
        system_id_fn=lambda row: row["candidate_system_id"],
        score_fn=lambda row: row["score"],
        weight_fn=lambda row: row["weight"],
    )


def rubric_based_leaderboard(
    pairs: list[PairRecord],
    judgments: list[JudgmentRecord],
    *,
    weighted: bool = False,
) -> dict[str, float]:
    grouped: dict[tuple[str, str, str], list[JudgmentRecord]] = defaultdict(list)
    for row in judgments:
        if row.parsed_rubric is None:
            continue
        grouped[
            pair_key(
                row.instruction_id,
                row.candidate_system_id,
                row.baseline_system_id,
            )
        ].append(row)

    rubric_pairs = []
    for pair in pairs:
        key = pair_key(
            pair.instruction_id,
            pair.candidate_system_id,
            pair.baseline_system_id,
        )
        pair_judgments = grouped.get(key)
        if not pair_judgments:
            continue
        score = sum(_rubric_judgment_score(row) for row in pair_judgments) / len(
            pair_judgments
        )
        rubric_pairs.append(
            {
                "candidate_system_id": pair.candidate_system_id,
                "score": score,
                "weight": pair_weight(pair, weighted=weighted),
            }
        )

    return aggregate_scores(
        rubric_pairs,
        system_id_fn=lambda row: row["candidate_system_id"],
        score_fn=lambda row: row["score"],
        weight_fn=lambda row: row["weight"],
    )
