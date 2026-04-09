from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import TypeVar
from urllib import error, request

T = TypeVar("T")


def maybe_disable_qwen3_thinking(payload: dict, *, model: str) -> None:
    if model.startswith("qwen3"):
        payload["think"] = False


def retry_call(
    fn: Callable[[], T],
    *,
    max_retries: int,
    backoff_seconds: tuple[float, ...],
) -> T:
    attempts = 0
    while True:
        try:
            return fn()
        except Exception:
            if attempts >= max_retries:
                raise
            delay = (
                backoff_seconds[min(attempts, len(backoff_seconds) - 1)]
                if backoff_seconds
                else 0.0
            )
            if delay > 0:
                time.sleep(delay)
            attempts += 1


def post_json(
    *,
    url: str,
    payload: dict,
    headers: dict[str, str],
    timeout_seconds: float,
    urlopen: Callable[..., object] = request.urlopen,
    error_cls: type[Exception],
    service_name: str,
) -> tuple[dict, int]:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers=headers,
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urlopen(req, timeout=timeout_seconds) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except error.URLError as exc:
        raise error_cls(f"unable to reach {service_name} at {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise error_cls(f"invalid JSON response from {service_name}: {exc}") from exc
    latency_ms = int((time.perf_counter() - start) * 1000)
    return raw, latency_ms
