from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class InstructionRecord:
    instruction_id: str
    instruction: str


@dataclass(frozen=True)
class ResponseRecord:
    instruction_id: str
    system_id: str
    response_text: str
    token_count: int
    word_count: int
    char_count: int
    has_list: bool
    list_count: int
    response_hash: str


@dataclass(frozen=True)
class JudgmentRecord:
    judge_backend: str
    judge_model: str
    judge_prompt_version: str
    judge_prompt_hash: str
    instruction_id: str
    candidate_system_id: str
    baseline_system_id: str
    ordering: str
    candidate_slot: str
    response_a_hash: str
    response_b_hash: str
    raw_judge_output: str
    parsed_label: str
    latency_ms: int
    cache_hit: bool = False
    error: str | None = None
    parsed_rubric: dict[str, str] | None = None


@dataclass(frozen=True)
class PairRecord:
    instruction_id: str
    candidate_system_id: str
    baseline_system_id: str
    judge_backend: str
    judge_model: str
    y_ab: float
    y_ba: float
    y_pos_balanced: float
    agreement_state: str
    agreement_confidence: float
    agreement_confidence_final: float
    judge_weight: float
    candidate_token_count: int
    baseline_token_count: int
    candidate_word_count: int
    baseline_word_count: int
    z_len_token: float
    z_len_word: float
    z_list: int
    judge_prompt_version: str = "pairwise"


@dataclass(frozen=True)
class PredictionRecord:
    instruction_id: str
    candidate_system_id: str
    baseline_system_id: str
    judge_model: str
    p_raw: float
    p_lc: float
    judge_weight: float
    extras: dict[str, Any] = field(default_factory=dict)


def to_dict(record: Any) -> dict[str, Any]:
    return asdict(record)
