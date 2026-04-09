from __future__ import annotations


def non_none_kwargs(**kwargs: object) -> dict[str, object]:
    return {key: value for key, value in kwargs.items() if value is not None}


def split_csv_arg(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_seed(seed: int | None, *, default: int) -> int:
    return default if seed is None else seed
