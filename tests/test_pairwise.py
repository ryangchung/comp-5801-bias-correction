import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from config import ArtifactConfig, JudgeConfig, RuntimeConfig
from config.prompts import prompt_by_version
from evaluation.core import run_pairwise_judgment
from runtime.ollama import OllamaResponse


class _FakeClient:
    def __init__(self) -> None:
        self.calls = 0

    def generate_text(self, **_: object) -> OllamaResponse:
        self.calls += 1
        return OllamaResponse(text="A", latency_ms=1, raw={"response": "A"})


class _SequenceClient:
    def __init__(self, responses: list[OllamaResponse]) -> None:
        self._responses = iter(responses)

    def generate_text(self, **_: object) -> OllamaResponse:
        return next(self._responses)


class PairwiseTests(unittest.TestCase):
    def test_single_label_parser_accepts_narrow_mistral_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts = ArtifactConfig(cache_dir=Path(tmpdir))
            judge_cfg = JudgeConfig()

            variants = [
                (" T", "T"),
                ("A.", "A"),
                ("B\nextra text", "B"),
                ("T\r\nextra text", "T"),
            ]

            for raw_text, expected in variants:
                client = _SequenceClient(
                    [OllamaResponse(text=raw_text, latency_ms=1, raw={"response": raw_text})]
                )
                record = run_pairwise_judgment(
                    client=client,
                    artifacts=artifacts,
                    judge_cfg=judge_cfg,
                    instruction_id="i1",
                    instruction="Explain.",
                    candidate_system_id="sys",
                    baseline_system_id="base",
                    candidate_text="candidate",
                    baseline_text="baseline",
                    candidate_hash=f"sha256:c:{expected}",
                    baseline_hash=f"sha256:b:{expected}",
                    ordering="AB",
                    use_cache=False,
                )
                self.assertEqual(record.parsed_label, expected)

    def test_salvaged_single_label_responses_are_logged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = _SequenceClient(
                [OllamaResponse(text="A.", latency_ms=1, raw={"response": "A."})]
            )
            artifacts = ArtifactConfig(cache_dir=Path(tmpdir))
            judge_cfg = JudgeConfig()
            buffer = StringIO()

            with redirect_stdout(buffer):
                record = run_pairwise_judgment(
                    client=client,
                    artifacts=artifacts,
                    judge_cfg=judge_cfg,
                    instruction_id="i1",
                    instruction="Explain.",
                    candidate_system_id="sys",
                    baseline_system_id="base",
                    candidate_text="candidate",
                    baseline_text="baseline",
                    candidate_hash="sha256:c",
                    baseline_hash="sha256:b",
                    ordering="AB",
                    use_cache=False,
                )

            self.assertEqual(record.parsed_label, "A")
            output = buffer.getvalue()
            self.assertIn("judge-parse-salvaged:", output)
            self.assertIn("\"response_text\": \"A.\"", output)

    def test_unknown_and_removed_prompt_names_are_not_supported(self) -> None:
        for prompt_version in (
            "pairwise_legacy",
            "pairwise_plain",
            "pairwise_ignore_order_length",
            "pairwise_calibrated",
            "pairwise_with_rationale",
        ):
            with self.subTest(prompt_version=prompt_version):
                with self.assertRaisesRegex(ValueError, "unsupported prompt version"):
                    prompt_by_version(
                        prompt_version,
                        instruction="Explain.",
                        answer_a="A",
                        answer_b="B",
                    )

    def test_rubric_prompt_includes_rubric_text(self) -> None:
        prompt = prompt_by_version(
            "pairwise_rubric",
            instruction="Explain.",
            answer_a="A",
            answer_b="B",
        )
        self.assertIn("Use this rubric internally before deciding:", prompt)
        self.assertIn("Correctness:", prompt)
        self.assertIn("Instruction-following:", prompt)
        self.assertIn("CORRECTNESS: <A|B|T>", prompt)
        self.assertIn("FINAL: <A|B|T>", prompt)

    def test_pairwise_prompt_includes_order_and_verbosity_guardrail(self) -> None:
        prompt = prompt_by_version(
            "pairwise",
            instruction="Explain.",
            answer_a="A",
            answer_b="B",
        )
        self.assertIn(
            "Ignore answer order. Do not reward verbosity unless it improves quality.",
            prompt,
        )
        self.assertNotIn("Do not start your answer with Answer", prompt)

    def test_pairwise_prompt_can_disallow_answer_prefix(self) -> None:
        prompt = prompt_by_version(
            "pairwise",
            instruction="Explain.",
            answer_a="A",
            answer_b="B",
            disallow_answer_prefix=True,
        )
        self.assertIn(
            "Judge based on helpfulness, correctness, and relevance. Do not start your answer with Answer",
            prompt,
        )

    def test_pairwise_uses_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = _FakeClient()
            artifacts = ArtifactConfig(cache_dir=Path(tmpdir))
            judge_cfg = JudgeConfig()
            kwargs = dict(
                client=client,
                artifacts=artifacts,
                judge_cfg=judge_cfg,
                instruction_id="i1",
                instruction="Explain.",
                candidate_system_id="sys",
                baseline_system_id="base",
                candidate_text="candidate",
                baseline_text="baseline",
                candidate_hash="sha256:c",
                baseline_hash="sha256:b",
                ordering="AB",
            )
            first = run_pairwise_judgment(**kwargs)
            second = run_pairwise_judgment(**kwargs)
            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)
            self.assertEqual(client.calls, 1)

    def test_cache_hit_rebinds_system_metadata_for_identical_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = _FakeClient()
            artifacts = ArtifactConfig(cache_dir=Path(tmpdir))
            judge_cfg = JudgeConfig()
            common = dict(
                client=client,
                artifacts=artifacts,
                judge_cfg=judge_cfg,
                instruction_id="i1",
                instruction="Write Test",
                baseline_system_id="base",
                candidate_text="Test",
                baseline_text="Test",
                candidate_hash="sha256:same",
                baseline_hash="sha256:same",
                ordering="AB",
            )
            first = run_pairwise_judgment(
                candidate_system_id="gpt4",
                **common,
            )
            second = run_pairwise_judgment(
                candidate_system_id="claude",
                **common,
            )

            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)
            self.assertEqual(client.calls, 1)
            self.assertEqual(first.candidate_system_id, "gpt4")
            self.assertEqual(second.candidate_system_id, "claude")

    def test_non_compliant_judge_responses_are_logged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = _SequenceClient(
                [
                    OllamaResponse(
                        text="Answer: A",
                        latency_ms=1,
                        raw={"response": "Answer: A"},
                    ),
                    OllamaResponse(text="A", latency_ms=1, raw={"response": "A"}),
                ]
            )
            artifacts = ArtifactConfig(cache_dir=Path(tmpdir))
            judge_cfg = JudgeConfig(max_parse_retries=1)
            buffer = StringIO()

            with redirect_stdout(buffer):
                record = run_pairwise_judgment(
                    client=client,
                    artifacts=artifacts,
                    judge_cfg=judge_cfg,
                    instruction_id="i1",
                    instruction="Explain.",
                    candidate_system_id="sys",
                    baseline_system_id="base",
                    candidate_text="candidate",
                    baseline_text="baseline",
                    candidate_hash="sha256:c",
                    baseline_hash="sha256:b",
                    ordering="AB",
                )

            self.assertEqual(record.parsed_label, "A")
            output = buffer.getvalue()
            self.assertIn("judge-parse-warning:", output)
            self.assertIn("Answer: A", output)
            self.assertIn("\"raw_response\": {\"response\": \"Answer: A\"}", output)


if __name__ == "__main__":
    unittest.main()
