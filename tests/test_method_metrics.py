import unittest

from config import JudgmentRecord, PairRecord
from debias import (
    consensus_vote_leaderboard,
    multi_judge_ensemble_leaderboard,
    randomized_order_leaderboard,
    rubric_based_leaderboard,
    single_pass_leaderboard,
)
from evaluation.stats import (
    agreement_consistency_matrix,
    position_bias,
    repeated_judgment_disagreement_rate,
)


def _pair(**overrides) -> PairRecord:
    payload = {
        "instruction_id": "i1",
        "candidate_system_id": "sys_a",
        "baseline_system_id": "base",
        "judge_backend": "ollama",
        "judge_model": "qwen3:8b",
        "y_ab": 1.0,
        "y_ba": 0.0,
        "y_pos_balanced": 0.5,
        "agreement_state": "direct_conflict",
        "agreement_confidence": 0.0,
        "agreement_confidence_final": 0.25,
        "judge_weight": 0.25,
        "candidate_token_count": 10,
        "baseline_token_count": 10,
        "candidate_word_count": 10,
        "baseline_word_count": 10,
        "z_len_token": 0.0,
        "z_len_word": 0.0,
        "z_list": 0,
    }
    payload.update(overrides)
    return PairRecord(**payload)


def _judgment(
    *,
    judge_model: str = "qwen3:8b",
    judge_prompt_hash: str = "sha256:p",
    ordering: str,
    candidate_slot: str,
    raw_judge_output: str,
    parsed_label: str,
    parsed_rubric: dict[str, str] | None = None,
) -> JudgmentRecord:
    response_a_hash = "sha256:a" if ordering == "AB" else "sha256:b"
    response_b_hash = "sha256:b" if ordering == "AB" else "sha256:a"
    return JudgmentRecord(
        judge_backend="ollama",
        judge_model=judge_model,
        judge_prompt_version="pairwise",
        judge_prompt_hash=judge_prompt_hash,
        instruction_id="i1",
        candidate_system_id="sys_a",
        baseline_system_id="base",
        ordering=ordering,
        candidate_slot=candidate_slot,
        response_a_hash=response_a_hash,
        response_b_hash=response_b_hash,
        raw_judge_output=raw_judge_output,
        parsed_label=parsed_label,
        latency_ms=1,
        parsed_rubric=parsed_rubric,
    )


class MethodMetricTests(unittest.TestCase):
    def test_randomized_win_rate_is_seeded(self) -> None:
        pairs = [_pair()]

        first = randomized_order_leaderboard(pairs, weighted=False, seed=42)
        second = randomized_order_leaderboard(pairs, weighted=False, seed=42)
        self.assertEqual(first, second)
        self.assertIn(first["sys_a"], {0.0, 1.0})

    def test_consensus_vote_uses_modal_judgment(self) -> None:
        pair = _pair(y_ab=0.0, y_ba=1.0)
        judgments = [
            _judgment(ordering="AB", candidate_slot="A", raw_judge_output="A", parsed_label="A"),
            _judgment(ordering="BA", candidate_slot="B", raw_judge_output="B", parsed_label="B"),
            _judgment(
                ordering="AB",
                candidate_slot="A",
                raw_judge_output="A",
                parsed_label="A",
            ),
        ]

        scores = consensus_vote_leaderboard([pair], judgments, weighted=False)
        self.assertEqual(scores["sys_a"], 1.0)

    def test_single_pass_uses_initial_ab_outcome(self) -> None:
        scores = single_pass_leaderboard([_pair()])
        self.assertEqual(scores["sys_a"], 1.0)

    def test_multi_judge_ensemble_averages_across_distinct_judges(self) -> None:
        pair = _pair(
            y_ab=0.5,
            y_ba=0.5,
            agreement_state="consistent_tie",
            agreement_confidence=0.75,
            agreement_confidence_final=0.75,
            judge_weight=0.8125,
        )
        judgments = [
            _judgment(
                judge_prompt_hash="sha256:p1",
                ordering="AB",
                candidate_slot="A",
                raw_judge_output="A",
                parsed_label="A",
            ),
            _judgment(
                judge_prompt_hash="sha256:p2",
                ordering="BA",
                candidate_slot="B",
                raw_judge_output="B",
                parsed_label="B",
            ),
            _judgment(
                judge_model="qwen3:30b",
                judge_prompt_hash="sha256:p3",
                ordering="AB",
                candidate_slot="A",
                raw_judge_output="B",
                parsed_label="B",
            ),
            _judgment(
                judge_model="qwen3:30b",
                judge_prompt_hash="sha256:p4",
                ordering="BA",
                candidate_slot="B",
                raw_judge_output="A",
                parsed_label="A",
            ),
        ]

        scores = multi_judge_ensemble_leaderboard([pair], judgments, weighted=False)
        self.assertEqual(scores["sys_a"], 0.5)

    def test_rubric_based_leaderboard_uses_criterion_labels_not_final_label(self) -> None:
        pair = _pair(
            y_ab=0.0,
            y_ba=0.0,
            y_pos_balanced=0.0,
            agreement_state="consistent_loss",
            agreement_confidence=1.0,
            agreement_confidence_final=1.0,
            judge_weight=1.0,
        )
        judgments = [
            _judgment(
                ordering="AB",
                candidate_slot="A",
                raw_judge_output="rubric",
                parsed_label="B",
                parsed_rubric={
                    "correctness": "A",
                    "instruction_following": "A",
                    "relevance": "T",
                    "clarity": "B",
                    "final": "B",
                },
            ),
            _judgment(
                ordering="BA",
                candidate_slot="B",
                raw_judge_output="rubric",
                parsed_label="A",
                parsed_rubric={
                    "correctness": "B",
                    "instruction_following": "T",
                    "relevance": "B",
                    "clarity": "A",
                    "final": "A",
                },
            ),
        ]

        scores = rubric_based_leaderboard([pair], judgments, weighted=False)
        self.assertEqual(scores["sys_a"], 0.625)

    def test_position_bias_matches_ab_ba_gap(self) -> None:
        pairs = [
            _pair(y_ab=1.0, y_ba=0.0),
            _pair(instruction_id="i2", y_ab=0.5, y_ba=0.5),
        ]

        self.assertEqual(position_bias(pairs), 0.5)

    def test_agreement_consistency_matrix_tracks_ab_ba_outcomes(self) -> None:
        pairs = [
            _pair(y_ab=1.0, y_ba=1.0, agreement_state="consistent_win"),
            _pair(
                instruction_id="i2",
                y_ab=1.0,
                y_ba=0.5,
                y_pos_balanced=0.75,
                agreement_state="win_tie_mix",
            ),
            _pair(
                instruction_id="i3",
                y_ab=0.0,
                y_ba=1.0,
                y_pos_balanced=0.5,
                agreement_state="direct_conflict",
            ),
        ]

        matrix = agreement_consistency_matrix(pairs)
        self.assertEqual(matrix["counts"]["win"]["win"], 1)
        self.assertEqual(matrix["counts"]["win"]["tie"], 1)
        self.assertEqual(matrix["counts"]["loss"]["win"], 1)
        self.assertAlmostEqual(matrix["row_rates"]["win"]["win"], 0.5)
        self.assertAlmostEqual(matrix["exact_match_rate"], 1.0 / 3.0)

    def test_repeated_judgment_disagreement_rate_uses_repeat_groups(self) -> None:
        judgments = [
            _judgment(
                ordering="AB",
                candidate_slot="A",
                raw_judge_output="A",
                parsed_label="A",
            ),
            _judgment(
                ordering="AB",
                candidate_slot="A",
                raw_judge_output="B",
                parsed_label="B",
            ),
            _judgment(
                ordering="AB",
                candidate_slot="A",
                raw_judge_output="A",
                parsed_label="A",
            ),
            _judgment(
                ordering="BA",
                candidate_slot="B",
                raw_judge_output="B",
                parsed_label="B",
            ),
        ]

        self.assertAlmostEqual(
            repeated_judgment_disagreement_rate(judgments),
            1.0 / 3.0,
        )


if __name__ == "__main__":
    unittest.main()
