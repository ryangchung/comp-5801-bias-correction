import unittest

from evaluation.core import canonicalize_label


class CanonicalizeTests(unittest.TestCase):
    def test_ab_candidate_a_win(self) -> None:
        self.assertEqual(canonicalize_label(parsed_label="A", candidate_slot="A"), 1.0)

    def test_ba_candidate_b_win(self) -> None:
        self.assertEqual(canonicalize_label(parsed_label="B", candidate_slot="B"), 1.0)

    def test_tie_maps_to_half(self) -> None:
        self.assertEqual(canonicalize_label(parsed_label="T", candidate_slot="A"), 0.5)


if __name__ == "__main__":
    unittest.main()
