from __future__ import annotations

from dataclasses import dataclass
from urllib import request

from config import RuntimeConfig
from ._common import maybe_disable_qwen3_thinking, post_json, retry_call


class OllamaError(RuntimeError):
    """Raised when the Ollama API is unavailable or returns invalid data."""


@dataclass(frozen=True)
class OllamaResponse:
    text: str
    latency_ms: int
    raw: dict


class OllamaClient:
    def __init__(self, cfg: RuntimeConfig):
        self._cfg = cfg

    @property
    def cache_namespace(self) -> str:
        return f"ollama:{self._cfg.ollama_base_url.rstrip('/')}"

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> OllamaResponse:
        def _do_request() -> OllamaResponse:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": max_tokens,
                },
            }
            maybe_disable_qwen3_thinking(payload, model=model)
            url = f"{self._cfg.ollama_base_url}/api/generate"
            raw, latency_ms = post_json(
                url=url,
                payload=payload,
                headers={"Content-Type": "application/json"},
                timeout_seconds=self._cfg.timeout_seconds,
                urlopen=request.urlopen,
                error_cls=OllamaError,
                service_name="Ollama",
            )
            text = str(raw.get("response", ""))
            return OllamaResponse(text=text, latency_ms=latency_ms, raw=raw)

        return retry_call(
            _do_request,
            max_retries=self._cfg.max_retries,
            backoff_seconds=self._cfg.retry_backoff_seconds,
        )
