from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    ollama_base_url: str = "http://127.0.0.1:11434"
    openws_base_url: str = "https://ai.openws.org"
    openws_api_key: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 2
    retry_backoff_seconds: tuple[float, ...] = (0.5, 1.0)


@dataclass(frozen=True)
class JudgeConfig:
    backend: str = "ollama"
    model: str = "qwen3:8b"
    prompt_version: str = "pairwise"
    disallow_answer_prefix: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1
    max_parse_retries: int = 10
    use_cache: bool = True


@dataclass(frozen=True)
class DatasetConfig:
    sample_size: int = 100
    random_seed: int = 42
    instruction_path: Path = Path("artifacts/datasets/instructions.jsonl")
    response_path: Path = Path("artifacts/datasets/responses.jsonl")
    judgment_path: Path = Path("artifacts/judgments/judgments.jsonl")
    pair_path: Path = Path("artifacts/judgments/pairs.jsonl")
    prediction_path: Path = Path("artifacts/tables/predictions.jsonl")
    summary_path: Path = Path("artifacts/tables/summary.json")


@dataclass(frozen=True)
class DebiasConfig:
    tau_tokens: float = 100.0
    l2_lambda: float = 1e-3
    weight_floor: float = 0.25


@dataclass(frozen=True)
class EvalConfig:
    bootstrap_resamples: int = 1000
    confidence_level: float = 0.95


@dataclass(frozen=True)
class ArtifactConfig:
    cache_dir: Path = Path("artifacts/cache")
    datasets_dir: Path = Path("artifacts/datasets")
    model_path: Path = Path("artifacts/models/length_control_model.json")


@dataclass(frozen=True)
class ProjectConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    debias: DebiasConfig = field(default_factory=DebiasConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)

    def with_judge(self, **changes: object) -> "ProjectConfig":
        if not changes:
            return self
        return replace(self, judge=replace(self.judge, **changes))

    def with_runtime(self, **changes: object) -> "ProjectConfig":
        if not changes:
            return self
        return replace(self, runtime=replace(self.runtime, **changes))
