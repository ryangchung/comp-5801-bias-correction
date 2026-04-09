import unittest

from data.utils import make_cache_key


class CacheKeyTests(unittest.TestCase):
    def test_prompt_hash_changes_key(self) -> None:
        common = dict(
            judge_backend_id="ollama:http://127.0.0.1:11434",
            judge_model="qwen3:8b",
            judge_prompt_version="pairwise",
            instruction_id="i1",
            response_a_hash="sha256:a",
            response_b_hash="sha256:b",
            ordering="AB",
        )
        key_a = make_cache_key(judge_prompt_hash="sha256:p1", **common)
        key_b = make_cache_key(judge_prompt_hash="sha256:p2", **common)
        self.assertNotEqual(key_a, key_b)

    def test_backend_namespace_changes_key(self) -> None:
        common = dict(
            judge_model="qwen3:8b",
            judge_prompt_version="pairwise",
            judge_prompt_hash="sha256:p1",
            instruction_id="i1",
            response_a_hash="sha256:a",
            response_b_hash="sha256:b",
            ordering="AB",
        )
        key_a = make_cache_key(
            judge_backend_id="ollama:http://127.0.0.1:11434",
            **common,
        )
        key_b = make_cache_key(
            judge_backend_id="openws:https://ai.openws.org",
            **common,
        )
        self.assertNotEqual(key_a, key_b)


if __name__ == "__main__":
    unittest.main()
