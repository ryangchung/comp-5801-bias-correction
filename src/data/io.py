from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from config import (
    InstructionRecord,
    JudgmentRecord,
    PairRecord,
    PredictionRecord,
    ResponseRecord,
)


def _write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]], *, mode: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True))
            handle.write("\n")


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    _write_jsonl(path, rows, mode="w")


def append_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    _write_jsonl(path, rows, mode="a")


def _load_records(
    path: Path,
    record_type: type[Any],
    *,
    defaults: dict[str, Any] | None = None,
) -> list[Any]:
    records = []
    for row in load_jsonl(path):
        if defaults:
            for key, value in defaults.items():
                row.setdefault(key, value(row) if callable(value) else value)
        records.append(record_type(**row))
    return records


def load_instructions(path: Path) -> list[InstructionRecord]:
    return [InstructionRecord(**row) for row in load_jsonl(path)]


def load_responses(path: Path) -> list[ResponseRecord]:
    return [ResponseRecord(**row) for row in load_jsonl(path)]


def load_judgments(path: Path) -> list[JudgmentRecord]:
    return _load_records(
        path,
        JudgmentRecord,
        defaults={"parsed_rubric": None},
    )


def load_pairs(path: Path) -> list[PairRecord]:
    return _load_records(
        path,
        PairRecord,
        defaults={
            "agreement_confidence_final": lambda row: row.get("agreement_confidence"),
            "judge_prompt_version": "pairwise",
        },
    )


def load_predictions(path: Path) -> list[PredictionRecord]:
    return [PredictionRecord(**row) for row in load_jsonl(path)]


def sample_instructions(
    instructions: list[InstructionRecord],
    *,
    sample_size: int,
    seed: int,
) -> list[InstructionRecord]:
    if sample_size >= len(instructions):
        return list(instructions)
    rng = random.Random(seed)
    return rng.sample(instructions, sample_size)
