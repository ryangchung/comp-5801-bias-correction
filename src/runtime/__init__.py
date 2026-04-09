from config import RuntimeConfig

from .ollama import OllamaClient, OllamaError
from .openws import OpenWSClient, OpenWSError


def build_text_client(cfg: RuntimeConfig, *, backend: str):
    if backend == "ollama":
        return OllamaClient(cfg)
    if backend == "openws":
        return OpenWSClient(cfg)
    raise ValueError(f"unsupported judge backend: {backend}")

__all__ = [
    "OllamaClient",
    "OllamaError",
    "OpenWSClient",
    "OpenWSError",
    "build_text_client",
]
