from __future__ import annotations

from dataclasses import dataclass
from urllib import request

from config import RuntimeConfig
from ._common import maybe_disable_qwen3_thinking, post_json, retry_call


class OpenWSError(RuntimeError):
    """Raised when the Open WebUI API is unavailable or returns invalid data."""


@dataclass(frozen=True)
class OpenWSResponse:
    text: str
    latency_ms: int
    raw: dict


def _extract_message_text(raw: dict) -> str:
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenWSError("invalid Open WebUI response: missing choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise OpenWSError("invalid Open WebUI response: missing message")
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


class OpenWSClient:
    def __init__(self, cfg: RuntimeConfig):
        self._cfg = cfg

    @property
    def cache_namespace(self) -> str:
        return f"openws:{self._cfg.openws_base_url.rstrip('/')}"

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> OpenWSResponse:
        if not self._cfg.openws_api_key:
            raise OpenWSError("openws backend requires --openws-api-key")

        def _do_request() -> OpenWSResponse:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
            maybe_disable_qwen3_thinking(payload, model=model)
            url = f"{self._cfg.openws_base_url.rstrip('/')}/api/chat/completions"
            raw, latency_ms = post_json(
                url=url,
                payload=payload,
                headers={
                    "Authorization": f"Bearer {self._cfg.openws_api_key}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "User-Agent": "curl/8.7.1",
                },
                timeout_seconds=self._cfg.timeout_seconds,
                urlopen=request.urlopen,
                error_cls=OpenWSError,
                service_name="Open WebUI",
            )
            text = _extract_message_text(raw)
            return OpenWSResponse(text=text, latency_ms=latency_ms, raw=raw)

        return retry_call(
            _do_request,
            max_retries=self._cfg.max_retries,
            backoff_seconds=self._cfg.retry_backoff_seconds,
        )
