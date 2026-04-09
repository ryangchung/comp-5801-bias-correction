from __future__ import annotations

import json
import re

from config import ArtifactConfig, DebiasConfig, JudgeConfig
from config import JudgmentRecord, PairRecord, ResponseRecord, prompt_by_version
from data.utils import (
    load_cache,
    make_cache_key,
    prompt_hash,
    save_cache,
    tanh_length_feature,
)
from typing import Any


VALID_LABELS = {"A", "B", "T"}
VALID_SLOTS = {"A", "B"}
RUBRIC_FIELDS = (
    "CORRECTNESS",
    "INSTRUCTION_FOLLOWING",
    "RELEVANCE",
    "CLARITY",
    "FINAL",
)
_RUBRIC_LINE_PATTERN = re.compile(
    r"^\s*(CORRECTNESS|INSTRUCTION[_ -]?FOLLOWING|RELEVANCE|CLARITY|FINAL)\s*:\s*([ABT])\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_AGREEMENT_STATE_BY_VALUES = {
    frozenset({1.0}): "consistent_win",
    frozenset({0.0}): "consistent_loss",
    frozenset({0.5}): "consistent_tie",
    frozenset({0.5, 1.0}): "win_tie_mix",
    frozenset({0.0, 0.5}): "loss_tie_mix",
    frozenset({0.0, 1.0}): "direct_conflict",
}
_AGREEMENT_CONFIDENCE_BY_STATE = {
    "consistent_win": 1.0,
    "consistent_loss": 1.0,
    "consistent_tie": 0.75,
    "win_tie_mix": 0.5,
    "loss_tie_mix": 0.5,
    "direct_conflict": 0.0,
}


def _judge_log_payload(
    *,
    instruction_id: str,
    candidate_system_id: str,
    baseline_system_id: str,
    ordering: str,
    judge_cfg: JudgeConfig,
    attempt: int,
    response: Any,
    parse_error: ValueError | None = None,
) -> dict[str, Any]:
    payload = {
        "attempt": attempt,
        "baseline_system_id": baseline_system_id,
        "candidate_system_id": candidate_system_id,
        "instruction_id": instruction_id,
        "judge_backend": judge_cfg.backend,
        "judge_model": judge_cfg.model,
        "judge_prompt_version": judge_cfg.prompt_version,
        "latency_ms": getattr(response, "latency_ms", None),
        "ordering": ordering,
        "raw_response": getattr(response, "raw", None),
        "response_text": getattr(response, "text", None),
    }
    if parse_error is not None:
        payload["parse_error"] = str(parse_error)
    return payload


def _parse_judge_label_with_metadata(raw: str) -> tuple[str, bool]:
    stripped = raw.lstrip()
    if not stripped:
        raise ValueError(f"invalid judge label: {raw!r}")

    label = stripped[0].upper()
    if label not in VALID_LABELS:
        raise ValueError(f"invalid judge label: {raw!r}")

    remainder = stripped[1:]
    if not remainder:
        return label, stripped != raw
    if remainder == ".":
        return label, True
    if remainder.startswith(("\n", "\r")):
        return label, True
    if remainder.strip() == "":
        return label, True
    raise ValueError(f"invalid judge label: {raw!r}")


def parse_judge_label(raw: str) -> str:
    label, _ = _parse_judge_label_with_metadata(raw)
    return label


def _normalize_rubric_key(raw: str) -> str:
    return raw.strip().upper().replace("-", "_").replace(" ", "_")


def parse_rubric_output(raw: str) -> tuple[str, dict[str, str]]:
    matches: dict[str, str] = {}
    for key, label in _RUBRIC_LINE_PATTERN.findall(raw):
        matches[_normalize_rubric_key(key)] = parse_judge_label(label)
    missing = [field for field in RUBRIC_FIELDS if field not in matches]
    if missing:
        raise ValueError(f"missing rubric fields: {missing}")
    rubric = {field.lower(): matches[field] for field in RUBRIC_FIELDS}
    return matches["FINAL"], rubric


def parse_judge_output(
    raw: str, *, prompt_version: str
) -> tuple[str, dict[str, str] | None, bool]:
    if prompt_version == "pairwise_rubric":
        label, rubric = parse_rubric_output(raw)
        return label, rubric, False
    label, used_fallback = _parse_judge_label_with_metadata(raw)
    return label, None, used_fallback


def judge_max_tokens(*, prompt_version: str, default_max_tokens: int) -> int:
    if prompt_version == "pairwise_rubric":
        return max(default_max_tokens, 32)
    return default_max_tokens


def _log_non_compliant_judge_response(
    *,
    instruction_id: str,
    candidate_system_id: str,
    baseline_system_id: str,
    ordering: str,
    judge_cfg: JudgeConfig,
    attempt: int,
    response: Any,
    parse_error: ValueError,
) -> None:
    print(
        "judge-parse-warning:"
        + json.dumps(
            _judge_log_payload(
                instruction_id=instruction_id,
                candidate_system_id=candidate_system_id,
                baseline_system_id=baseline_system_id,
                ordering=ordering,
                judge_cfg=judge_cfg,
                attempt=attempt,
                response=response,
                parse_error=parse_error,
            ),
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )


def _log_salvaged_judge_response(
    *,
    instruction_id: str,
    candidate_system_id: str,
    baseline_system_id: str,
    ordering: str,
    judge_cfg: JudgeConfig,
    attempt: int,
    response: Any,
) -> None:
    print(
        "judge-parse-salvaged:"
        + json.dumps(
            _judge_log_payload(
                instruction_id=instruction_id,
                candidate_system_id=candidate_system_id,
                baseline_system_id=baseline_system_id,
                ordering=ordering,
                judge_cfg=judge_cfg,
                attempt=attempt,
                response=response,
            ),
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )


def canonicalize_label(*, parsed_label: str, candidate_slot: str) -> float:
    if candidate_slot not in VALID_SLOTS:
        raise ValueError(f"invalid candidate slot: {candidate_slot}")

    label = parse_judge_label(parsed_label)
    if label == "T":
        return 0.5
    return 1.0 if label == candidate_slot else 0.0


def agreement_state(y_ab: float, y_ba: float) -> str:
    state = _AGREEMENT_STATE_BY_VALUES.get(frozenset({y_ab, y_ba}))
    if state is None:
        raise ValueError(f"unsupported agreement pattern: {(y_ab, y_ba)}")
    return state


def agreement_confidence(state: str) -> float:
    confidence = _AGREEMENT_CONFIDENCE_BY_STATE.get(state)
    if confidence is None:
        raise ValueError(f"unsupported agreement state: {state}")
    return confidence


def judge_weight(confidence: float, *, weight_floor: float = 0.25) -> float:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    if not 0.0 < weight_floor <= 1.0:
        raise ValueError("weight_floor must be in (0, 1]")
    return weight_floor + (1.0 - weight_floor) * confidence


def judgment_score(row: JudgmentRecord) -> float:
    return canonicalize_label(
        parsed_label=row.parsed_label,
        candidate_slot=row.candidate_slot,
    )


def _pair_length_features(
    *,
    candidate_response: ResponseRecord,
    baseline_response: ResponseRecord,
    tau_tokens: float,
) -> tuple[float, float, int]:
    z_len_token = tanh_length_feature(
        candidate_response.token_count,
        baseline_response.token_count,
        tau_tokens,
    )
    z_len_word = tanh_length_feature(
        candidate_response.word_count,
        baseline_response.word_count,
        tau_tokens,
    )
    z_list = int(candidate_response.has_list) - int(baseline_response.has_list)
    return z_len_token, z_len_word, z_list


def build_pair_record(
    *,
    judgment_ab: JudgmentRecord,
    judgment_ba: JudgmentRecord,
    candidate_response: ResponseRecord,
    baseline_response: ResponseRecord,
    cfg: DebiasConfig,
) -> PairRecord:
    y_ab = judgment_score(judgment_ab)
    y_ba = judgment_score(judgment_ba)
    y_pos_balanced = (y_ab + y_ba) / 2.0
    state = agreement_state(y_ab, y_ba)
    confidence = agreement_confidence(state)
    final_confidence = confidence
    weight = judge_weight(final_confidence, weight_floor=cfg.weight_floor)
    z_len_token, z_len_word, z_list = _pair_length_features(
        candidate_response=candidate_response,
        baseline_response=baseline_response,
        tau_tokens=cfg.tau_tokens,
    )
    return PairRecord(
        instruction_id=judgment_ab.instruction_id,
        candidate_system_id=judgment_ab.candidate_system_id,
        baseline_system_id=judgment_ab.baseline_system_id,
        judge_backend=judgment_ab.judge_backend,
        judge_model=judgment_ab.judge_model,
        judge_prompt_version=judgment_ab.judge_prompt_version,
        y_ab=y_ab,
        y_ba=y_ba,
        y_pos_balanced=y_pos_balanced,
        agreement_state=state,
        agreement_confidence=confidence,
        agreement_confidence_final=final_confidence,
        judge_weight=weight,
        candidate_token_count=candidate_response.token_count,
        baseline_token_count=baseline_response.token_count,
        candidate_word_count=candidate_response.word_count,
        baseline_word_count=baseline_response.word_count,
        z_len_token=z_len_token,
        z_len_word=z_len_word,
        z_list=z_list,
    )


def _resolve_ordering(
    *,
    ordering: str,
    candidate_text: str,
    baseline_text: str,
    candidate_hash: str,
    baseline_hash: str,
) -> tuple[str, str, str, str, str]:
    if ordering == "AB":
        return candidate_text, baseline_text, candidate_hash, baseline_hash, "A"
    if ordering == "BA":
        return baseline_text, candidate_text, baseline_hash, candidate_hash, "B"
    raise ValueError(f"unsupported ordering: {ordering}")


def _cached_judgment_record(
    *,
    artifacts: ArtifactConfig,
    key: str,
    cache_enabled: bool,
    judge_cfg: JudgeConfig,
    prompt_digest: str,
    instruction_id: str,
    candidate_system_id: str,
    baseline_system_id: str,
    ordering: str,
    candidate_slot: str,
    response_a_hash: str,
    response_b_hash: str,
) -> JudgmentRecord | None:
    cached = load_cache(artifacts.cache_dir, key) if cache_enabled else None
    if cached is None:
        return None
    return JudgmentRecord(
        **{
            **cached,
            "judge_backend": judge_cfg.backend,
            "judge_model": judge_cfg.model,
            "judge_prompt_version": judge_cfg.prompt_version,
            "judge_prompt_hash": prompt_digest,
            "instruction_id": instruction_id,
            "candidate_system_id": candidate_system_id,
            "baseline_system_id": baseline_system_id,
            "ordering": ordering,
            "candidate_slot": candidate_slot,
            "response_a_hash": response_a_hash,
            "response_b_hash": response_b_hash,
            "cache_hit": True,
        }
    )


def _request_judgment_with_retries(
    *,
    client: Any,
    judge_cfg: JudgeConfig,
    prompt: str,
    instruction_id: str,
    candidate_system_id: str,
    baseline_system_id: str,
    ordering: str,
) -> tuple[Any, str, dict[str, str] | None]:
    last_response = None
    max_tokens = judge_max_tokens(
        prompt_version=judge_cfg.prompt_version,
        default_max_tokens=judge_cfg.max_tokens,
    )
    for attempt in range(1, judge_cfg.max_parse_retries + 2):
        response = client.generate_text(
            model=judge_cfg.model,
            prompt=prompt,
            temperature=judge_cfg.temperature,
            top_p=judge_cfg.top_p,
            max_tokens=max_tokens,
        )
        last_response = response
        try:
            label, rubric, used_fallback = parse_judge_output(
                response.text,
                prompt_version=judge_cfg.prompt_version,
            )
            if used_fallback:
                _log_salvaged_judge_response(
                    instruction_id=instruction_id,
                    candidate_system_id=candidate_system_id,
                    baseline_system_id=baseline_system_id,
                    ordering=ordering,
                    judge_cfg=judge_cfg,
                    attempt=attempt,
                    response=response,
                )
            return response, label, rubric
        except ValueError as exc:
            _log_non_compliant_judge_response(
                instruction_id=instruction_id,
                candidate_system_id=candidate_system_id,
                baseline_system_id=baseline_system_id,
                ordering=ordering,
                judge_cfg=judge_cfg,
                attempt=attempt,
                response=response,
                parse_error=exc,
            )
    raise ValueError(
        "judge returned an invalid label after retries"
        f" for instruction {instruction_id}"
        f" (last_response_text={getattr(last_response, 'text', None)!r})"
    )


def _build_judgment_record(
    *,
    judge_cfg: JudgeConfig,
    prompt_digest: str,
    instruction_id: str,
    candidate_system_id: str,
    baseline_system_id: str,
    ordering: str,
    candidate_slot: str,
    response_a_hash: str,
    response_b_hash: str,
    response: Any,
    label: str,
    rubric: dict[str, str] | None,
) -> JudgmentRecord:
    return JudgmentRecord(
        judge_backend=judge_cfg.backend,
        judge_model=judge_cfg.model,
        judge_prompt_version=judge_cfg.prompt_version,
        judge_prompt_hash=prompt_digest,
        instruction_id=instruction_id,
        candidate_system_id=candidate_system_id,
        baseline_system_id=baseline_system_id,
        ordering=ordering,
        candidate_slot=candidate_slot,
        response_a_hash=response_a_hash,
        response_b_hash=response_b_hash,
        raw_judge_output=response.text,
        parsed_label=label,
        latency_ms=response.latency_ms,
        cache_hit=False,
        parsed_rubric=rubric,
    )


def run_pairwise_judgment(
    *,
    client: Any,
    artifacts: ArtifactConfig,
    judge_cfg: JudgeConfig,
    instruction_id: str,
    instruction: str,
    candidate_system_id: str,
    baseline_system_id: str,
    candidate_text: str,
    baseline_text: str,
    candidate_hash: str,
    baseline_hash: str,
    ordering: str,
    use_cache: bool | None = None,
) -> JudgmentRecord:
    answer_a, answer_b, response_a_hash, response_b_hash, candidate_slot = (
        _resolve_ordering(
            ordering=ordering,
            candidate_text=candidate_text,
            baseline_text=baseline_text,
            candidate_hash=candidate_hash,
            baseline_hash=baseline_hash,
        )
    )
    prompt = prompt_by_version(
        judge_cfg.prompt_version,
        instruction=instruction,
        answer_a=answer_a,
        answer_b=answer_b,
        disallow_answer_prefix=judge_cfg.disallow_answer_prefix,
    )
    prompt_digest = prompt_hash(prompt)
    key = make_cache_key(
        judge_backend_id=getattr(client, "cache_namespace", judge_cfg.backend),
        judge_model=judge_cfg.model,
        judge_prompt_version=judge_cfg.prompt_version,
        judge_prompt_hash=prompt_digest,
        instruction_id=instruction_id,
        response_a_hash=response_a_hash,
        response_b_hash=response_b_hash,
        ordering=ordering,
    )
    cache_enabled = judge_cfg.use_cache if use_cache is None else use_cache
    cached = _cached_judgment_record(
        artifacts=artifacts,
        key=key,
        cache_enabled=cache_enabled,
        judge_cfg=judge_cfg,
        prompt_digest=prompt_digest,
        instruction_id=instruction_id,
        candidate_system_id=candidate_system_id,
        baseline_system_id=baseline_system_id,
        ordering=ordering,
        candidate_slot=candidate_slot,
        response_a_hash=response_a_hash,
        response_b_hash=response_b_hash,
    )
    if cached is not None:
        return cached

    response, label, rubric = _request_judgment_with_retries(
        client=client,
        judge_cfg=judge_cfg,
        prompt=prompt,
        instruction_id=instruction_id,
        candidate_system_id=candidate_system_id,
        baseline_system_id=baseline_system_id,
        ordering=ordering,
    )
    record = _build_judgment_record(
        judge_cfg=judge_cfg,
        prompt_digest=prompt_digest,
        instruction_id=instruction_id,
        candidate_system_id=candidate_system_id,
        baseline_system_id=baseline_system_id,
        ordering=ordering,
        candidate_slot=candidate_slot,
        response_a_hash=response_a_hash,
        response_b_hash=response_b_hash,
        response=response,
        label=label,
        rubric=rubric,
    )
    if cache_enabled:
        save_cache(artifacts.cache_dir, key, record.__dict__)
    return record
