from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlopen

from config import InstructionRecord, ResponseRecord
from .utils import build_response_record


DEFAULT_ALPACA_EVAL_URL = (
    "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/"
    "alpaca_eval.json"
)
DEFAULT_ALPACA_EVAL_ALL_OUTPUTS_URL = (
    "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/"
    "alpaca_eval_all_outputs.json"
)


def download_alpaca_eval_rows(url: str, timeout_seconds: float) -> list[dict[str, object]]:
    with urlopen(url, timeout=timeout_seconds) as response:
        payload = json.load(response)
    if not isinstance(payload, list):
        raise ValueError("alpaca eval payload must be a JSON list")
    rows: list[dict[str, object]] = []
    for row in payload:
        if not isinstance(row, dict):
            raise ValueError("alpaca eval payload rows must be JSON objects")
        rows.append(row)
    return rows


def format_alpaca_eval_instruction(instruction: str, input_text: str | None) -> str:
    instruction_text = instruction.strip()
    input_value = (input_text or "").strip()
    if not input_value:
        return instruction_text
    return f"{instruction_text}\n\nInput:\n{input_value}"


def sanitize_system_id(raw_system_id: str) -> str:
    value = raw_system_id.strip()
    if not value:
        raise ValueError("system id cannot be empty")
    return value.replace("/", "_")


def _group_rows_by_instruction(
    rows: Sequence[dict[str, object]],
) -> tuple[dict[str, list[tuple[int, dict[str, object]]]], dict[str, int]]:
    grouped_rows: dict[str, list[tuple[int, dict[str, object]]]] = {}
    first_indices: dict[str, int] = {}
    for source_index, row in enumerate(rows):
        instruction_value = row.get("instruction")
        input_value = row.get("input")
        if not isinstance(instruction_value, str) or not instruction_value.strip():
            raise ValueError(f"row {source_index} is missing a valid instruction")
        if input_value is not None and not isinstance(input_value, str):
            raise ValueError(f"row {source_index} has a non-string input field")
        instruction_text = format_alpaca_eval_instruction(instruction_value, input_value)
        grouped_rows.setdefault(instruction_text, []).append((source_index, row))
        first_indices.setdefault(instruction_text, source_index)
    return grouped_rows, first_indices


def _sample_indexed_instructions(
    indexed_instructions: list[tuple[str, int]],
    *,
    sample_size: int | None,
    seed: int,
) -> list[tuple[str, int]]:
    if sample_size is None or sample_size >= len(indexed_instructions):
        return indexed_instructions
    rng = random.Random(seed)
    sampled = rng.sample(indexed_instructions, sample_size)
    return sorted(sampled, key=lambda item: item[1])


def _resolve_row_system_id(
    *,
    row: dict[str, object],
    prepared_system_id: str | None,
) -> str | None:
    if prepared_system_id is not None:
        return prepared_system_id
    generator_value = row.get("generator")
    if not isinstance(generator_value, str) or not generator_value.strip():
        return None
    return sanitize_system_id(generator_value)


def _build_instruction_responses(
    *,
    instruction_id: str,
    rows: list[tuple[int, dict[str, object]]],
    prepared_system_id: str | None,
    selected_generators: set[str] | None,
) -> list[ResponseRecord]:
    instruction_responses: list[ResponseRecord] = []
    seen_system_ids: set[str] = set()
    for _, row in rows:
        output_value = row.get("output")
        if not isinstance(output_value, str) or not output_value.strip():
            continue
        row_system_id = _resolve_row_system_id(
            row=row,
            prepared_system_id=prepared_system_id,
        )
        if row_system_id is None:
            continue
        if selected_generators is not None and row_system_id not in selected_generators:
            continue
        if row_system_id in seen_system_ids:
            raise ValueError(
                f"duplicate response for instruction {instruction_id} and system {row_system_id}"
            )
        seen_system_ids.add(row_system_id)
        instruction_responses.append(
            build_response_record(
                instruction_id=instruction_id,
                system_id=row_system_id,
                response_text=output_value.strip(),
            )
        )
    return instruction_responses


def build_alpaca_eval_records(
    rows: Sequence[dict[str, object]],
    system_id: str | None = None,
    generators: Sequence[str] | None = None,
    sample_size: int | None = None,
    seed: int = 42,
) -> tuple[list[InstructionRecord], list[ResponseRecord]]:
    selected_generators = (
        {sanitize_system_id(value) for value in generators}
        if generators is not None
        else None
    )
    grouped_rows, first_indices = _group_rows_by_instruction(rows)
    indexed_instructions = _sample_indexed_instructions(
        sorted(first_indices.items(), key=lambda item: item[1]),
        sample_size=sample_size,
        seed=seed,
    )

    prepared_system_id = sanitize_system_id(system_id) if system_id is not None else None
    instructions: list[InstructionRecord] = []
    responses: list[ResponseRecord] = []
    for instruction_text, source_index in indexed_instructions:
        instruction_id = f"alpacaeval_{source_index:06d}"
        instruction_responses = _build_instruction_responses(
            instruction_id=instruction_id,
            rows=grouped_rows[instruction_text],
            prepared_system_id=prepared_system_id,
            selected_generators=selected_generators,
        )
        if not instruction_responses:
            continue
        instructions.append(
            InstructionRecord(
                instruction_id=instruction_id,
                instruction=instruction_text,
            )
        )
        responses.extend(instruction_responses)
    return instructions, responses


def default_alpaca_eval_paths(datasets_dir: Path, split_name: str) -> tuple[Path, Path]:
    suffix = split_name.replace("-", "_")
    instructions_path = datasets_dir / f"{suffix}_instructions.jsonl"
    responses_path = datasets_dir / f"{suffix}_responses.jsonl"
    return instructions_path, responses_path
