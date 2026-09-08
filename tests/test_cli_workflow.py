import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cli.main import main
from config import PairRecord, to_dict
from data.io import load_jsonl, write_jsonl
from runtime.ollama import OllamaResponse


def _pair_record(**overrides) -> PairRecord:
    payload = {
        "instruction_id": "i1",
        "candidate_system_id": "sys_a",
        "baseline_system_id": "base",
        "judge_backend": "ollama",
        "judge_model": "qwen3:8b",
        "y_ab": 1.0,
        "y_ba": 1.0,
        "y_pos_balanced": 1.0,
        "agreement_state": "consistent_win",
        "agreement_confidence": 1.0,
        "agreement_confidence_final": 1.0,
        "judge_weight": 1.0,
        "candidate_token_count": 100,
        "baseline_token_count": 80,
        "candidate_word_count": 90,
        "baseline_word_count": 70,
        "z_len_token": 0.2,
        "z_len_word": 0.2,
        "z_list": 0,
    }
    payload.update(overrides)
    return PairRecord(**payload)


def _judgment_row(
    *,
    instruction_id: str = "i1",
    candidate_system_id: str = "sys_a",
    judge_model: str = "qwen3:8b",
    judge_prompt_version: str = "pairwise",
    judge_prompt_hash: str = "sha256:p1",
    ordering: str,
    candidate_slot: str,
    raw_judge_output: str,
    parsed_label: str,
    parsed_rubric: dict[str, str] | None = None,
) -> dict[str, object]:
    response_a_hash = "sha256:a" if ordering == "AB" else "sha256:b"
    response_b_hash = "sha256:b" if ordering == "AB" else "sha256:a"
    return {
        "judge_backend": "ollama",
        "judge_model": judge_model,
        "judge_prompt_version": judge_prompt_version,
        "judge_prompt_hash": judge_prompt_hash,
        "instruction_id": instruction_id,
        "candidate_system_id": candidate_system_id,
        "baseline_system_id": "base",
        "ordering": ordering,
        "candidate_slot": candidate_slot,
        "response_a_hash": response_a_hash,
        "response_b_hash": response_b_hash,
        "raw_judge_output": raw_judge_output,
        "parsed_label": parsed_label,
        "latency_ms": 1,
        "parsed_rubric": parsed_rubric,
    }


class CliWorkflowTests(unittest.TestCase):
    @mock.patch("cli.data_commands.download_alpaca_eval_rows")
    def test_pull_alpacaeval_command(self, mock_download: mock.Mock) -> None:
        mock_download.return_value = [
            {
                "instruction": "Summarize gravity.",
                "input": "",
                "output": "Gravity is the attraction between masses.",
                "generator": "text-davinci-003",
            },
            {
                "instruction": "Classify sentiment.",
                "input": "I loved the film.",
                "output": "Positive.",
                "generator": "text-davinci-003",
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            instructions_out = tmp / "alpaca_instructions.jsonl"
            responses_out = tmp / "alpaca_responses.jsonl"

            rc = main(
                [
                    "pull-alpacaeval",
                    "--sample-size",
                    "1",
                    "--seed",
                    "7",
                    "--instructions-out",
                    str(instructions_out),
                    "--responses-out",
                    str(responses_out),
                ]
            )
            self.assertEqual(rc, 0)
            instructions = load_jsonl(instructions_out)
            responses = load_jsonl(responses_out)
            self.assertEqual(len(instructions), 1)
            self.assertEqual(len(responses), 1)
            self.assertEqual(responses[0]["system_id"], "text-davinci-003")
            self.assertIn("instruction_id", instructions[0])
            self.assertIn("response_hash", responses[0])

    def test_prepare_dataset_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            instructions_in = tmp / "instructions_raw.jsonl"
            responses_in = tmp / "responses_raw.jsonl"
            instructions_out = tmp / "instructions.jsonl"
            responses_out = tmp / "responses.jsonl"

            write_jsonl(
                instructions_in,
                [{"instruction_id": "i1", "instruction": "Say hi", "extra": "ignored"}],
            )
            write_jsonl(
                responses_in,
                [{"instruction_id": "i1", "system_id": "sys", "response_text": "- hi"}],
            )

            rc = main(
                [
                    "prepare-dataset",
                    "--instructions-in",
                    str(instructions_in),
                    "--responses-in",
                    str(responses_in),
                    "--instructions-out",
                    str(instructions_out),
                    "--responses-out",
                    str(responses_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(instructions_out.exists())
            self.assertTrue(responses_out.exists())

    def test_prepare_dataset_command_with_slice(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            instructions_in = tmp / "instructions_raw.jsonl"
            responses_in = tmp / "responses_raw.jsonl"
            instructions_out = tmp / "instructions.jsonl"
            responses_out = tmp / "responses.jsonl"

            write_jsonl(
                instructions_in,
                [
                    {"instruction_id": "i1", "instruction": "Say hi"},
                    {"instruction_id": "i2", "instruction": "Say bye"},
                ],
            )
            write_jsonl(
                responses_in,
                [
                    {
                        "instruction_id": "i1",
                        "system_id": "sys_a",
                        "response_text": "hi",
                    },
                    {
                        "instruction_id": "i1",
                        "system_id": "sys_b",
                        "response_text": "hello",
                    },
                    {
                        "instruction_id": "i2",
                        "system_id": "sys_a",
                        "response_text": "bye",
                    },
                    {
                        "instruction_id": "i2",
                        "system_id": "sys_b",
                        "response_text": "goodbye",
                    },
                ],
            )

            rc = main(
                [
                    "prepare-dataset",
                    "--instructions-in",
                    str(instructions_in),
                    "--responses-in",
                    str(responses_in),
                    "--instructions-out",
                    str(instructions_out),
                    "--responses-out",
                    str(responses_out),
                    "--slice-size",
                    "1",
                    "--seed",
                    "7",
                ]
            )
            self.assertEqual(rc, 0)
            instructions = load_jsonl(instructions_out)
            responses = load_jsonl(responses_out)
            self.assertEqual(len(instructions), 1)
            self.assertEqual(len(responses), 2)
            selected_id = instructions[0]["instruction_id"]
            self.assertTrue(
                all(row["instruction_id"] == selected_id for row in responses)
            )

    def test_merge_judgments_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            judgments_a = tmp / "judgments_a.jsonl"
            judgments_b = tmp / "judgments_b.jsonl"
            merged = tmp / "merged_judgments.jsonl"

            write_jsonl(
                judgments_a,
                [
                    _judgment_row(
                        ordering="AB",
                        candidate_slot="A",
                        raw_judge_output="A",
                        parsed_label="A",
                    )
                ],
            )
            write_jsonl(
                judgments_b,
                [
                    _judgment_row(
                        instruction_id="i2",
                        candidate_system_id="sys_b",
                        judge_model="mistral:7b",
                        judge_prompt_hash="sha256:p2",
                        ordering="BA",
                        candidate_slot="B",
                        raw_judge_output="B",
                        parsed_label="B",
                    )
                ],
            )

            rc = main(
                [
                    "merge-judgments",
                    "--inputs",
                    str(judgments_a),
                    str(judgments_b),
                    "--output",
                    str(merged),
                ]
            )
            self.assertEqual(rc, 0)
            rows = load_jsonl(merged)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["judge_model"], "qwen3:8b")
            self.assertEqual(rows[1]["judge_model"], "mistral:7b")
            self.assertEqual(rows[1]["instruction_id"], "i2")

    @mock.patch("runtime.ollama.OllamaClient.generate_text")
    def test_run_judge_command(self, mock_generate: mock.Mock) -> None:
        mock_generate.return_value = OllamaResponse(
            text="A", latency_ms=1, raw={"response": "A"}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            instructions_path = tmp / "instructions.jsonl"
            responses_path = tmp / "responses.jsonl"
            judgments_path = tmp / "judgments.jsonl"
            pairs_path = tmp / "pairs.jsonl"

            write_jsonl(
                instructions_path,
                [
                    {
                        "instruction_id": "i_ref",
                        "instruction": "Explain gravity with a reference.",
                    }
                ],
            )
            write_jsonl(
                responses_path,
                [
                    {
                        "instruction_id": "i_ref",
                        "system_id": "baseline",
                        "response_text": "Gravity attracts objects.",
                        "token_count": 3,
                        "word_count": 3,
                        "char_count": 26,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:base",
                    },
                    {
                        "instruction_id": "i_ref",
                        "system_id": "candidate",
                        "response_text": "Gravity attracts objects toward each other.",
                        "token_count": 6,
                        "word_count": 6,
                        "char_count": 45,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:cand",
                    },
                ],
            )

            rc = main(
                [
                    "run-judge",
                    "--instructions",
                    str(instructions_path),
                    "--responses",
                    str(responses_path),
                    "--baseline-system",
                    "baseline",
                    "--prompt-version",
                    "pairwise",
                    "--judgments-out",
                    str(judgments_path),
                    "--pairs-out",
                    str(pairs_path),
                    "--no-cache",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(judgments_path.exists())
            self.assertTrue(pairs_path.exists())
            judgments = load_jsonl(judgments_path)
            pairs = load_jsonl(pairs_path)
            self.assertEqual(len(judgments), 2)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(judgments[0]["judge_prompt_version"], "pairwise")
            self.assertNotIn("repetition_stability", pairs[0])
            self.assertIn("agreement_confidence_final", pairs[0])

    @mock.patch("runtime.openws.OpenWSClient.generate_text")
    def test_run_judge_with_openws_backend(self, mock_generate: mock.Mock) -> None:
        mock_generate.return_value = OllamaResponse(
            text="A",
            latency_ms=1,
            raw={
                "choices": [
                    {"message": {"role": "assistant", "content": "A"}},
                ]
            },
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            instructions_path = tmp / "instructions.jsonl"
            responses_path = tmp / "responses.jsonl"
            judgments_path = tmp / "judgments.jsonl"
            pairs_path = tmp / "pairs.jsonl"

            write_jsonl(
                instructions_path,
                [{"instruction_id": "i1", "instruction": "Explain gravity."}],
            )
            write_jsonl(
                responses_path,
                [
                    {
                        "instruction_id": "i1",
                        "system_id": "baseline",
                        "response_text": "Gravity pulls objects together.",
                        "token_count": 4,
                        "word_count": 4,
                        "char_count": 33,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:base",
                    },
                    {
                        "instruction_id": "i1",
                        "system_id": "candidate",
                        "response_text": "Gravity is the attractive force between masses.",
                        "token_count": 7,
                        "word_count": 7,
                        "char_count": 48,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:cand",
                    },
                ],
            )

            rc = main(
                [
                    "run-judge",
                    "--instructions",
                    str(instructions_path),
                    "--responses",
                    str(responses_path),
                    "--baseline-system",
                    "baseline",
                    "--judge-backend",
                    "openws",
                    "--judge-model",
                    "gpt-4o-mini",
                    "--openws-api-key",
                    "sk-test",
                    "--judgments-out",
                    str(judgments_path),
                    "--pairs-out",
                    str(pairs_path),
                    "--no-cache",
                ]
            )
            self.assertEqual(rc, 0)
            judgments = load_jsonl(judgments_path)
            self.assertEqual(len(judgments), 2)
            self.assertEqual(judgments[0]["judge_backend"], "openws")
            self.assertEqual(judgments[0]["judge_model"], "gpt-4o-mini")

    @mock.patch("runtime.ollama.OllamaClient.generate_text")
    def test_run_judge_no_cache_flag_disables_primary_cache(
        self, mock_generate: mock.Mock
    ) -> None:
        mock_generate.return_value = OllamaResponse(
            text="A", latency_ms=1, raw={"response": "A"}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            instructions_path = tmp / "instructions.jsonl"
            responses_path = tmp / "responses.jsonl"
            judgments_path = tmp / "judgments.jsonl"
            pairs_path = tmp / "pairs.jsonl"

            write_jsonl(
                instructions_path,
                [{"instruction_id": "i1", "instruction": "Explain gravity."}],
            )
            write_jsonl(
                responses_path,
                [
                    {
                        "instruction_id": "i1",
                        "system_id": "baseline",
                        "response_text": "Gravity pulls objects together.",
                        "token_count": 4,
                        "word_count": 4,
                        "char_count": 33,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:base",
                    },
                    {
                        "instruction_id": "i1",
                        "system_id": "candidate_a",
                        "response_text": "Gravity is the attractive force between masses.",
                        "token_count": 7,
                        "word_count": 7,
                        "char_count": 48,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:shared",
                    },
                    {
                        "instruction_id": "i1",
                        "system_id": "candidate_b",
                        "response_text": "Gravity is the attractive force between masses.",
                        "token_count": 7,
                        "word_count": 7,
                        "char_count": 48,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:shared",
                    },
                ],
            )

            rc = main(
                [
                    "run-judge",
                    "--instructions",
                    str(instructions_path),
                    "--responses",
                    str(responses_path),
                    "--baseline-system",
                    "baseline",
                    "--candidate-systems",
                    "candidate_a,candidate_b",
                    "--judgments-out",
                    str(judgments_path),
                    "--pairs-out",
                    str(pairs_path),
                    "--no-cache",
                ]
            )
            self.assertEqual(rc, 0)
            judgments = load_jsonl(judgments_path)
            self.assertEqual(len(judgments), 4)
            self.assertEqual(mock_generate.call_count, 4)
            self.assertTrue(all(not row["cache_hit"] for row in judgments))

    @mock.patch("runtime.ollama.OllamaClient.generate_text")
    def test_run_judge_rubric_prompt_command(self, mock_generate: mock.Mock) -> None:
        mock_generate.return_value = OllamaResponse(
            text=(
                "CORRECTNESS: A\n"
                "INSTRUCTION_FOLLOWING: A\n"
                "RELEVANCE: A\n"
                "CLARITY: B\n"
                "FINAL: A"
            ),
            latency_ms=1,
            raw={"response": "rubric"},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            instructions_path = tmp / "instructions.jsonl"
            responses_path = tmp / "responses.jsonl"
            judgments_path = tmp / "judgments.jsonl"
            pairs_path = tmp / "pairs.jsonl"

            write_jsonl(
                instructions_path,
                [{"instruction_id": "i1", "instruction": "Explain gravity."}],
            )
            write_jsonl(
                responses_path,
                [
                    {
                        "instruction_id": "i1",
                        "system_id": "baseline",
                        "response_text": "Gravity pulls objects together.",
                        "token_count": 4,
                        "word_count": 4,
                        "char_count": 33,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:base",
                    },
                    {
                        "instruction_id": "i1",
                        "system_id": "candidate",
                        "response_text": "Gravity is the attractive force between masses.",
                        "token_count": 7,
                        "word_count": 7,
                        "char_count": 48,
                        "has_list": False,
                        "list_count": 0,
                        "response_hash": "sha256:cand",
                    },
                ],
            )

            rc = main(
                [
                    "run-judge",
                    "--instructions",
                    str(instructions_path),
                    "--responses",
                    str(responses_path),
                    "--baseline-system",
                    "baseline",
                    "--prompt-version",
                    "pairwise_rubric",
                    "--judgments-out",
                    str(judgments_path),
                    "--pairs-out",
                    str(pairs_path),
                    "--no-cache",
                ]
            )
            self.assertEqual(rc, 0)
            judgments = load_jsonl(judgments_path)
            self.assertEqual(len(judgments), 2)
            self.assertEqual(judgments[0]["judge_prompt_version"], "pairwise_rubric")
            self.assertEqual(judgments[0]["parsed_label"], "A")
            self.assertEqual(judgments[0]["parsed_rubric"]["correctness"], "A")
            self.assertEqual(judgments[0]["parsed_rubric"]["clarity"], "B")

    def test_fit_and_summarize_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pairs_path = tmp / "pairs.jsonl"
            model_path = tmp / "model.json"
            predictions_path = tmp / "predictions.jsonl"
            summary_path = tmp / "summary.json"

            pairs = [
                _pair_record(),
                _pair_record(
                    instruction_id="i2",
                    candidate_system_id="sys_b",
                    y_ab=0.0,
                    y_ba=0.0,
                    y_pos_balanced=0.0,
                    agreement_state="consistent_loss",
                    candidate_token_count=60,
                    baseline_token_count=80,
                    candidate_word_count=50,
                    baseline_word_count=70,
                    z_len_token=-0.2,
                    z_len_word=-0.2,
                ),
            ]
            write_jsonl(pairs_path, (to_dict(row) for row in pairs))
            write_jsonl(
                tmp / "judgments.jsonl",
                [
                    _judgment_row(
                        judge_prompt_version="pairwise_rubric",
                        judge_prompt_hash="sha256:p1",
                        ordering="AB",
                        candidate_slot="A",
                        raw_judge_output="rubric",
                        parsed_label="A",
                        parsed_rubric={
                            "correctness": "A",
                            "instruction_following": "A",
                            "relevance": "A",
                            "clarity": "T",
                            "final": "A",
                        },
                    ),
                    _judgment_row(
                        instruction_id="i2",
                        candidate_system_id="sys_b",
                        judge_prompt_version="pairwise_rubric",
                        judge_prompt_hash="sha256:p2",
                        ordering="AB",
                        candidate_slot="A",
                        raw_judge_output="rubric",
                        parsed_label="B",
                        parsed_rubric={
                            "correctness": "B",
                            "instruction_following": "B",
                            "relevance": "T",
                            "clarity": "B",
                            "final": "B",
                        },
                    ),
                ],
            )

            rc_fit = main(
                [
                    "fit-length-control",
                    "--pairs",
                    str(pairs_path),
                    "--model-out",
                    str(model_path),
                    "--predictions-out",
                    str(predictions_path),
                ]
            )
            self.assertEqual(rc_fit, 0)
            self.assertTrue(model_path.exists())
            self.assertTrue(predictions_path.exists())

            rc_summary = main(
                [
                    "summarize-results",
                    "--judgments",
                    str(tmp / "judgments.jsonl"),
                    "--pairs",
                    str(pairs_path),
                    "--predictions",
                    str(predictions_path),
                    "--summary-out",
                    str(summary_path),
                ]
            )
            self.assertEqual(rc_summary, 0)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertIn("raw_leaderboard", summary)
            self.assertIn("raw_leaderboard_conf", summary)
            self.assertIn("length_controlled_leaderboard", summary)
            self.assertIn("single_pass_leaderboard", summary)
            self.assertIn("randomized_leaderboard", summary)
            self.assertIn("consensus_leaderboard", summary)
            self.assertIn("rubric_based_leaderboard", summary)
            self.assertIn("multi_judge_ensemble_leaderboard", summary)
            self.assertIn("option_a_method_matrix", summary)
            self.assertIn("method_cost", summary)
            self.assertIn("bootstrap", summary)
            self.assertIn("method_comparison", summary)
            self.assertIn("rubric_summary", summary)
            self.assertIn("position_bias", summary)
            self.assertIn("agreement_consistency_matrix", summary)
            self.assertIn("repeated_judgment_disagreement_rate", summary)
            self.assertEqual(
                summary["single_pass_leaderboard"], summary["ab_leaderboard"]
            )
            self.assertEqual(summary["rubric_summary"]["num_rubric_judgments"], 2)
            self.assertEqual(summary["rubric_based_leaderboard"]["sys_a"], 0.875)
            self.assertEqual(summary["rubric_based_leaderboard"]["sys_b"], 0.125)
            self.assertTrue((tmp / "method_comparison.csv").exists())
            self.assertTrue((tmp / "method_costs.csv").exists())
            self.assertEqual(summary["position_bias"], 0.0)
            self.assertEqual(
                summary["agreement_consistency_matrix"]["counts"]["win"]["win"], 1
            )
            self.assertEqual(
                summary["agreement_consistency_matrix"]["counts"]["loss"]["loss"], 1
            )
            self.assertIsNone(summary["repeated_judgment_disagreement_rate"])
            self.assertTrue(
                any(
                    row["method"] == "length_controlled_model"
                    for row in summary["method_cost"]
                )
            )
            self.assertTrue(
                any(row["method"] == "rubric_based" for row in summary["method_cost"])
            )
            self.assertTrue(
                any(
                    row["method"] == "rubric_based"
                    for row in summary["option_a_method_matrix"]
                )
            )

    def test_summarize_results_with_multi_judge_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pairs_path = tmp / "pairs.jsonl"
            judgments_path = tmp / "judgments.jsonl"
            summary_path = tmp / "summary.json"

            pairs = [_pair_record()]
            write_jsonl(pairs_path, (to_dict(row) for row in pairs))
            write_jsonl(
                judgments_path,
                [
                    _judgment_row(
                        judge_prompt_hash="sha256:p1",
                        ordering="AB",
                        candidate_slot="A",
                        raw_judge_output="A",
                        parsed_label="A",
                    ),
                    _judgment_row(
                        judge_prompt_hash="sha256:p2",
                        ordering="BA",
                        candidate_slot="B",
                        raw_judge_output="B",
                        parsed_label="B",
                    ),
                    _judgment_row(
                        judge_model="qwen3:30b",
                        judge_prompt_hash="sha256:p3",
                        ordering="AB",
                        candidate_slot="A",
                        raw_judge_output="A",
                        parsed_label="A",
                    ),
                    _judgment_row(
                        judge_model="qwen3:30b",
                        judge_prompt_hash="sha256:p4",
                        ordering="BA",
                        candidate_slot="B",
                        raw_judge_output="B",
                        parsed_label="B",
                    ),
                ],
            )

            rc = main(
                [
                    "summarize-results",
                    "--judgments",
                    str(judgments_path),
                    "--pairs",
                    str(pairs_path),
                    "--summary-out",
                    str(summary_path),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["multi_judge_ensemble_leaderboard"]["sys_a"], 1.0)
            ensemble_cost = next(
                row
                for row in summary["method_cost"]
                if row["method"] == "multi_judge_ensemble"
            )
            self.assertEqual(ensemble_cost["judge_calls_per_pair"], 4.0)
            self.assertEqual(ensemble_cost["total_judge_calls"], 4)
            self.assertTrue(
                any(
                    row["method"] == "multi_judge_ensemble"
                    for row in summary["option_a_method_matrix"]
                )
            )


if __name__ == "__main__":
    unittest.main()
