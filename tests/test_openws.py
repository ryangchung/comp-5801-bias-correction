import json
import unittest
from unittest import mock

from config import RuntimeConfig
from runtime.openws import OpenWSClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class OpenWSTests(unittest.TestCase):
    @mock.patch("runtime.openws.request.urlopen")
    def test_generate_text_uses_bearer_and_curl_like_headers(
        self,
        mock_urlopen: mock.Mock,
    ) -> None:
        mock_urlopen.return_value = _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "A",
                        }
                    }
                ]
            }
        )
        client = OpenWSClient(
            RuntimeConfig(
                openws_base_url="https://ai.openws.org",
                openws_api_key="sk-test",
            )
        )

        response = client.generate_text(
            model="mistral:7b",
            prompt="Reply with exactly A",
            temperature=0.0,
            top_p=1.0,
            max_tokens=4,
        )

        self.assertEqual(response.text, "A")
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "https://ai.openws.org/api/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer sk-test")
        self.assertEqual(req.get_header("Accept"), "application/json")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(req.get_header("User-agent"), "curl/8.7.1")

    @mock.patch("runtime.openws.request.urlopen")
    def test_generate_text_disables_qwen3_thinking(
        self,
        mock_urlopen: mock.Mock,
    ) -> None:
        mock_urlopen.return_value = _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "A",
                        }
                    }
                ]
            }
        )
        client = OpenWSClient(
            RuntimeConfig(
                openws_base_url="https://ai.openws.org",
                openws_api_key="sk-test",
            )
        )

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
