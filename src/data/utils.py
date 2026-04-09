from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from config import ResponseRecord


_LIST_PATTERN = re.compile(r"(^|\n)\s*(?:[-*]|\d+[.)])\s+", re.MULTILINE)


def token_count(text: str) -> int:
    return len(text.split())


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def char_count(text: str) -> int:
    return len(text)


def list_count(text: str) -> int:
    return len(_LIST_PATTERN.findall(text))


def has_list(text: str) -> bool:
    return list_count(text) > 0


def build_response_record(
    *,
    instruction_id: str,
    system_id: str,
    response_text: str,
) -> ResponseRecord:
    lists = list_count(response_text)
    return ResponseRecord(
        instruction_id=instruction_id,
        system_id=system_id,
        response_text=response_text,
        token_count=token_count(response_text),
        word_count=word_count(response_text),
        char_count=char_count(response_text),
        has_list=lists > 0,
        list_count=lists,
        response_hash=response_hash(response_text),
    )


def _sha256_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def response_hash(text: str) -> str:
    return f"sha256:{_sha256_digest(text)}"


def prompt_hash(text: str) -> str:
    return f"sha256:{_sha256_digest(text)}"


def tanh_length_feature(candidate_len: int, baseline_len: int, tau: float) -> float:
    if tau <= 0:
        raise ValueError("tau must be positive")
    return math.tanh((candidate_len - baseline_len) / tau)


def make_cache_key(
    *,
    judge_backend_id: str,
    judge_model: str,
    judge_prompt_version: str,
    judge_prompt_hash: str,
    instruction_id: str,
    response_a_hash: str,
    response_b_hash: str,
    ordering: str,
) -> str:
    payload = {
        "judge_backend_id": judge_backend_id,
        "instruction_id": instruction_id,
        "judge_model": judge_model,
        "judge_prompt_hash": judge_prompt_hash,
        "judge_prompt_version": judge_prompt_version,
        "ordering": ordering,
        "response_a_hash": response_a_hash,
        "response_b_hash": response_b_hash,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def cache_path(cache_dir: Path, cache_key: str) -> Path:
    return cache_dir / f"{_sha256_digest(cache_key)}.json"


def load_cache(cache_dir: Path, cache_key: str) -> dict[str, Any] | None:
    path = cache_path(cache_dir, cache_key)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(cache_dir: Path, cache_key: str, payload: dict[str, Any]) -> None:
    path = cache_path(cache_dir, cache_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
