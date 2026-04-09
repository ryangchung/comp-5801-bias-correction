import unittest

from config import DebiasConfig, PairRecord
from debias.length_control import fit_bradley_terry, fit_length_control, predict_all


class LengthControlTests(unittest.TestCase):
    def test_fit_returns_model(self) -> None:
        pairs = [
            PairRecord(
                instruction_id="i1",
                candidate_system_id="sys_a",
                baseline_system_id="base",
                judge_backend="ollama",
                judge_model="qwen3:8b",
                y_ab=1.0,
                y_ba=1.0,
                y_pos_balanced=1.0,
                agreement_state="consistent_win",
                agreement_confidence=1.0,
                agreement_confidence_final=1.0,
                judge_weight=1.0,
                candidate_token_count=100,
                baseline_token_count=80,
                candidate_word_count=90,
                baseline_word_count=70,
                z_len_token=0.2,
                z_len_word=0.2,
                z_list=0,
            ),
            PairRecord(
                instruction_id="i2",
                candidate_system_id="sys_b",
                baseline_system_id="base",
                judge_backend="ollama",
                judge_model="qwen3:8b",
                y_ab=0.0,
                y_ba=0.0,
                y_pos_balanced=0.0,
                agreement_state="consistent_loss",
                agreement_confidence=1.0,
                agreement_confidence_final=1.0,
                judge_weight=1.0,
                candidate_token_count=60,
                baseline_token_count=80,
                candidate_word_count=50,
                baseline_word_count=70,
                z_len_token=-0.2,
                z_len_word=-0.2,
                z_list=0,
            ),
        ]
        raw_model = fit_bradley_terry(pairs, DebiasConfig())
        model = fit_length_control(pairs, DebiasConfig())
        self.assertIn("sys_a", raw_model.system_weights)
        self.assertIn("sys_b", raw_model.system_weights)
        self.assertIn("base", raw_model.system_weights)
        self.assertIn("sys_a", model.system_weights)
        self.assertIn("sys_b", model.system_weights)
        self.assertIn("i1", model.instruction_weights)
        self.assertNotEqual(model.delta_abs_len, 0.0)

        predictions = predict_all(raw_model, model, pairs)
        self.assertEqual(len(predictions), 2)
        self.assertIn("bt_margin", predictions[0].extras)
        self.assertIn("instruction_effect", predictions[0].extras)
        self.assertIn("raw_minus_lc", predictions[0].extras)

    def test_fit_uses_instruction_list_and_absolute_length_terms(self) -> None:
        pairs = [
            PairRecord(
                instruction_id="i1",
                candidate_system_id="sys_a",
                baseline_system_id="base",
                judge_backend="ollama",
                judge_model="qwen3:8b",
                y_ab=1.0,
                y_ba=0.0,
                y_pos_balanced=0.5,
                agreement_state="direct_conflict",
                agreement_confidence=0.0,
                agreement_confidence_final=0.25,
                judge_weight=0.25,
                candidate_token_count=100,
                baseline_token_count=80,
                candidate_word_count=90,
                baseline_word_count=70,
                z_len_token=0.2,
                z_len_word=0.2,
                z_list=1,
            ),
            PairRecord(
                instruction_id="i2",
                candidate_system_id="sys_a",
                baseline_system_id="base",
                judge_backend="ollama",
                judge_model="qwen3:8b",
                y_ab=0.0,
                y_ba=1.0,
                y_pos_balanced=0.5,
                agreement_state="direct_conflict",
                agreement_confidence=0.0,
                agreement_confidence_final=0.25,
                judge_weight=0.25,
                candidate_token_count=60,
                baseline_token_count=80,
                candidate_word_count=50,
                baseline_word_count=70,
                z_len_token=-0.2,
                z_len_word=-0.2,
                z_list=-1,
            ),
        ]
        model = fit_length_control(pairs, DebiasConfig())
        self.assertEqual(set(model.instruction_weights), {"i1", "i2"})
        self.assertIsInstance(model.delta_abs_len, float)
        self.assertIsInstance(model.delta_list, float)
        self.assertGreaterEqual(model.predict_pair(pairs[0], length_controlled=False), 0.0)
        self.assertLessEqual(model.predict_pair(pairs[0], length_controlled=False), 1.0)


if __name__ == "__main__":
    unittest.main()
