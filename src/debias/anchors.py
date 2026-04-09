from __future__ import annotations

import random

from config import PairRecord

from .common import aggregate_scores, pair_weight


def fixed_ab_leaderboard(
    pairs: list[PairRecord],
    *,
    weighted: bool = False,
) -> dict[str, float]:
    return aggregate_scores(
        pairs,
        system_id_fn=lambda pair: pair.candidate_system_id,
        score_fn=lambda pair: pair.y_ab,
        weight_fn=lambda pair: pair_weight(pair, weighted=weighted),
    )


def single_pass_leaderboard(
    pairs: list[PairRecord],
) -> dict[str, float]:
    return aggregate_scores(
        pairs,
        system_id_fn=lambda pair: pair.candidate_system_id,
        score_fn=lambda pair: pair.y_ab,
        weight_fn=lambda pair: 1.0,
    )


def fixed_ba_leaderboard(
    pairs: list[PairRecord],
    *,
    weighted: bool = False,
) -> dict[str, float]:
    return aggregate_scores(
        pairs,
        system_id_fn=lambda pair: pair.candidate_system_id,
        score_fn=lambda pair: pair.y_ba,
        weight_fn=lambda pair: pair_weight(pair, weighted=weighted),
    )


def balanced_leaderboard(
    pairs: list[PairRecord],
    *,
    weighted: bool = False,
) -> dict[str, float]:
    return aggregate_scores(
        pairs,
        system_id_fn=lambda pair: pair.candidate_system_id,
        score_fn=lambda pair: pair.y_pos_balanced,
        weight_fn=lambda pair: pair_weight(pair, weighted=weighted),
    )


def balanced_confidence_leaderboard(pairs: list[PairRecord]) -> dict[str, float]:
    return balanced_leaderboard(pairs, weighted=True)


def randomized_order_leaderboard(
    pairs: list[PairRecord],
    *,
    weighted: bool = False,
    seed: int = 42,
) -> dict[str, float]:
    rng = random.Random(seed)
    return aggregate_scores(
        pairs,
        system_id_fn=lambda pair: pair.candidate_system_id,
        score_fn=lambda pair: pair.y_ab if rng.random() < 0.5 else pair.y_ba,
        weight_fn=lambda pair: pair_weight(pair, weighted=weighted),
    )
