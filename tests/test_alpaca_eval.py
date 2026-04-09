import unittest

from data.alpaca import build_alpaca_eval_records


class AlpacaEvalTests(unittest.TestCase):
    def test_build_records_groups_generators_by_instruction(self) -> None:
        rows = [
            {
                "instruction": "Explain gravity.",
                "output": "Gravity pulls masses together.",
                "generator": "text_davinci_003",
            },
            {
                "instruction": "Explain gravity.",
                "output": "Gravity is an attractive force between masses.",
                "generator": "gpt4_turbo",
            },
            {
                "instruction": "Name a mammal.",
                "output": "A whale is a mammal.",
                "generator": "text_davinci_003",
            },
        ]

        instructions, responses = build_alpaca_eval_records(
            rows=rows,
            generators=["text_davinci_003", "gpt4_turbo"],
            seed=42,
        )

        self.assertEqual(len(instructions), 2)
        self.assertEqual(len(responses), 3)
        self.assertEqual(instructions[0].instruction_id, "alpacaeval_000000")
        self.assertEqual(instructions[1].instruction_id, "alpacaeval_000002")
        self.assertEqual(
            [response.system_id for response in responses],
            ["text_davinci_003", "gpt4_turbo", "text_davinci_003"],
        )

    def test_build_records_skips_rows_with_missing_outputs_or_generators(self) -> None:
        rows = [
            {
                "instruction": "Explain gravity.",
                "output": "Gravity pulls masses together.",
                "generator": "text_davinci_003",
            },
            {
                "instruction": "Explain gravity.",
                "output": "",
                "generator": "broken_model",
            },
            {
                "instruction": "Name a mammal.",
                "output": "A whale is a mammal.",
                "generator": "",
            },
        ]

        instructions, responses = build_alpaca_eval_records(rows=rows, seed=42)

        self.assertEqual(len(instructions), 1)
        self.assertEqual(len(responses), 1)
        self.assertEqual(instructions[0].instruction, "Explain gravity.")
        self.assertEqual(responses[0].system_id, "text_davinci_003")


if __name__ == "__main__":
    unittest.main()
