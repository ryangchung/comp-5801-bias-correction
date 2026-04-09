from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "judge_debias_matplotlib")
)

import matplotlib.pyplot as plt

__all__ = ["plt"]
