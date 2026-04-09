import unittest

from evaluation.core import (
    agreement_confidence,
    agreement_state,
    judge_weight,
)


class ConfidenceTests(unittest.TestCase):
    def test_direct_conflict(self) -> None:
        self.assertEqual(agreement_state(1.0, 0.0), "direct_conflict")
        self.assertEqual(agreement_confidence("direct_conflict"), 0.0)

    def test_consistent_tie(self) -> None:
        self.assertEqual(agreement_state(0.5, 0.5), "consistent_tie")
        self.assertEqual(agreement_confidence("consistent_tie"), 0.75)

    def test_weight_floor(self) -> None:
        self.assertEqual(judge_weight(0.0, weight_floor=0.25), 0.25)


if __name__ == "__main__":
    unittest.main()
