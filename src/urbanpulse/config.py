"""Project paths and TOML configuration."""

import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FEATURES = ROOT / "data" / "features"
MODELS = ROOT / "models"
EXPERIMENTS = ROOT / "experiments"
REPORTS = ROOT / "reports"


def load_config(path: Path = ROOT / "configs" / "default.toml") -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def month_range(start: str, end: str) -> list[str]:
    """Inclusive list of YYYY-MM strings."""
    y, m = map(int, start.split("-"))
    out = []
    while f"{y}-{m:02d}" <= end:
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out
