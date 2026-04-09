import json
import unittest
from unittest import mock

from config import RuntimeConfig
from runtime.ollama import OllamaClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class OllamaTests(unittest.TestCase):
    @mock.patch("runtime.ollama.request.urlopen")
    def test_generate_text_sends_zero_temperature_for_judging(
        self,
        mock_urlopen: mock.Mock,
    ) -> None:
        mock_urlopen.return_value = _FakeHTTPResponse({"response": "A"})
        client = OllamaClient(RuntimeConfig(ollama_base_url="http://127.0.0.1:11434"))

        response = client.generate_text(
            model="qwen3:8b",
            prompt="Reply with exactly A",
            temperature=0.0,
            top_p=1.0,
            max_tokens=4,
        )

        self.assertEqual(response.text, "A")
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/generate")
        payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(payload["options"]["temperature"], 0.0)
        self.assertEqual(payload["options"]["top_p"], 1.0)
        self.assertEqual(payload["options"]["num_predict"], 4)

    @mock.patch("runtime.ollama.request.urlopen")
    def test_generate_text_disables_qwen3_thinking(
        self,
        mock_urlopen: mock.Mock,
    ) -> None:
        mock_urlopen.return_value = _FakeHTTPResponse({"response": "A"})
        client = OllamaClient(RuntimeConfig(ollama_base_url="http://127.0.0.1:11434"))

        client.generate_text(
            model="qwen3:8b",
            prompt="Reply with exactly A",
            temperature=0.0,
            top_p=1.0,
            max_tokens=4,
        )

        req = mock_urlopen.call_args.args[0]
        payload = json.loads(req.data.decode("utf-8"))
        self.assertFalse(payload["think"])


if __name__ == "__main__":
    unittest.main()
