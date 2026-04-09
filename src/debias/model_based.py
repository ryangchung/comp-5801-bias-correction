from __future__ import annotations

from config import PredictionRecord

from .common import aggregate_scores, prediction_weight


def raw_model_leaderboard(
    predictions: list[PredictionRecord],
    *,
    weighted: bool = True,
) -> dict[str, float]:
    return aggregate_scores(
        predictions,
        system_id_fn=lambda prediction: prediction.candidate_system_id,
        score_fn=lambda prediction: prediction.p_raw,
        weight_fn=lambda prediction: prediction_weight(
            prediction, weighted=weighted
        ),
    )


def length_controlled_leaderboard(
    predictions: list[PredictionRecord],
    *,
    weighted: bool = True,
) -> dict[str, float]:
    return aggregate_scores(
        predictions,
        system_id_fn=lambda prediction: prediction.candidate_system_id,
        score_fn=lambda prediction: prediction.p_lc,
        weight_fn=lambda prediction: prediction_weight(
            prediction, weighted=weighted
        ),
    )
