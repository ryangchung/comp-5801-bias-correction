from __future__ import annotations

from debias import (
    balanced_confidence_leaderboard,
    balanced_leaderboard as balanced_method_leaderboard,
    fixed_ab_leaderboard,
    fixed_ba_leaderboard,
)
from evaluation.stats import bootstrap_interval

from .methods import prediction_leaderboard


def system_bootstrap(
    *,
    predictions,
    field: str,
    weighted: bool,
    system_id: str,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    return bootstrap_system_score(
        [pred for pred in predictions if pred.candidate_system_id == system_id],
        system_id=system_id,
        scorer=lambda draw: prediction_leaderboard(
            draw,
            field=field,
            weighted=weighted,
        ),
        resamples=resamples,
        confidence_level=confidence_level,
        seed=seed,
    )


def balanced_bootstrap(
    *,
    pairs,
    weighted: bool,
    system_id: str,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    return bootstrap_system_score(
        [pair for pair in pairs if pair.candidate_system_id == system_id],
        system_id=system_id,
        scorer=lambda draw: (
            balanced_confidence_leaderboard(draw)
            if weighted
            else balanced_method_leaderboard(draw, weighted=False)
        ),
        resamples=resamples,
        confidence_level=confidence_level,
        seed=seed,
    )


def pair_bootstrap(
    *,
    pairs,
    scorer,
    system_id: str,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    return bootstrap_system_score(
        [pair for pair in pairs if pair.candidate_system_id == system_id],
        system_id=system_id,
        scorer=scorer,
        resamples=resamples,
        confidence_level=confidence_level,
        seed=seed,
    )


def bootstrap_system_score(
    items,
    *,
    system_id: str,
    scorer,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    return bootstrap_interval(
        items,
        lambda draw: scorer(draw).get(system_id, 0.0),
        resamples=resamples,
        confidence_level=confidence_level,
        seed=seed,
    )


def leaderboard_bootstrap(
    *,
    pairs,
    predictions,
    systems: list[str],
    boards: dict[str, dict[str, float]],
    resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    by_system: dict[str, object] = {}
    for system_id in systems:
        ab_ci = pair_bootstrap(
            pairs=pairs,
            scorer=lambda draw: fixed_ab_leaderboard(draw, weighted=False),
            system_id=system_id,
            resamples=resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        ba_ci = pair_bootstrap(
            pairs=pairs,
            scorer=lambda draw: fixed_ba_leaderboard(draw, weighted=False),
            system_id=system_id,
            resamples=resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        balanced_ci = balanced_bootstrap(
            pairs=pairs,
            weighted=True,
            system_id=system_id,
            resamples=resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        balanced_unweighted_ci = balanced_bootstrap(
            pairs=pairs,
            weighted=False,
            system_id=system_id,
            resamples=resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        by_system[system_id] = {
            "single_pass_win_rate": {
                "estimate": boards["single_pass_leaderboard"].get(system_id, 0.0),
                "ci": ab_ci,
            },
            "ab_win_rate": {
                "estimate": boards["ab_leaderboard"].get(system_id, 0.0),
                "ci": ab_ci,
            },
            "ba_win_rate": {
                "estimate": boards["ba_leaderboard"].get(system_id, 0.0),
                "ci": ba_ci,
            },
            "balanced_win_rate": {
                "estimate": boards["balanced_leaderboard"].get(system_id, 0.0),
                "ci": balanced_unweighted_ci,
            },
            "balanced_win_rate_conf": {
                "estimate": boards["balanced_leaderboard_conf"].get(system_id, 0.0),
                "ci": balanced_ci,
            },
        }
        if (
            predictions
            and system_id in boards["raw_leaderboard"]
            and system_id in boards["length_controlled_leaderboard"]
        ):
            raw_ci = system_bootstrap(
                predictions=predictions,
                field="p_raw",
                weighted=False,
                system_id=system_id,
                resamples=resamples,
                confidence_level=confidence_level,
                seed=seed,
            )
            raw_conf_ci = system_bootstrap(
                predictions=predictions,
                field="p_raw",
                weighted=True,
                system_id=system_id,
                resamples=resamples,
                confidence_level=confidence_level,
                seed=seed,
            )
            lc_ci = system_bootstrap(
                predictions=predictions,
                field="p_lc",
                weighted=False,
                system_id=system_id,
                resamples=resamples,
                confidence_level=confidence_level,
                seed=seed,
            )
            lc_conf_ci = system_bootstrap(
                predictions=predictions,
                field="p_lc",
                weighted=True,
                system_id=system_id,
                resamples=resamples,
                confidence_level=confidence_level,
                seed=seed,
            )
            by_system[system_id].update(
                {
                    "raw_win_rate": {
                        "estimate": boards["raw_leaderboard"][system_id],
                        "ci": raw_ci,
                    },
                    "raw_win_rate_conf": {
                        "estimate": boards["raw_leaderboard_conf"][system_id],
                        "ci": raw_conf_ci,
                    },
                    "length_controlled_win_rate": {
                        "estimate": boards["length_controlled_leaderboard"][system_id],
                        "ci": lc_ci,
                    },
                    "length_controlled_win_rate_conf": {
                        "estimate": boards["length_controlled_leaderboard_conf"][
                            system_id
                        ],
                        "ci": lc_conf_ci,
                    },
                }
            )
    return by_system
