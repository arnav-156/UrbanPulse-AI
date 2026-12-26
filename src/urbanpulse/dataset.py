"""Disk-backed feature cache, so experiments share memory-mapped arrays instead of RAM."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES, PROCESSED
from .features import build_features
from .geo import load_geo
from .preprocessing import DEMAND, DROPOFFS, load_demand


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray  # (time, zone, feature), memory-mapped
    names: list[str]
    demand: pd.DataFrame

    @property
    def y(self) -> np.ndarray:
        return self.demand.to_numpy("float32")

    @property
    def ts(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.demand.index)

    def mask(self, start: str | pd.Timestamp, end: str | pd.Timestamp) -> np.ndarray:
        return np.asarray((self.ts >= pd.Timestamp(start)) & (self.ts < pd.Timestamp(end)))

    def matrix(self, rows: np.ndarray, columns: list[str]) -> np.ndarray:
        """Contiguous time rows as (rows * zones, features)."""
        i = np.flatnonzero(rows)
        cols = [self.names.index(c) for c in columns]
        block = np.asarray(self.x[i[0] : i[-1] + 1])[..., cols]
        return block[i - i[0]].reshape(-1, len(cols))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_feature_cache(lead: int, prefix: str = "yellow") -> dict:
    x, names = build_features(
        load_demand(),
        load_geo(),
        lead,
        dropoffs=pd.read_parquet(DROPOFFS),
        weather=pd.read_parquet(PROCESSED / "weather.parquet"),
    )
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES / f"{prefix}_lead{lead}.npy", x)
    meta = {"lead": lead, "names": names, "shape": list(x.shape), "demand_hash": file_hash(DEMAND)}
    (FEATURES / f"{prefix}_lead{lead}.json").write_text(json.dumps(meta, indent=2))
    return {k: meta[k] for k in ("lead", "shape", "demand_hash")}


def load_dataset(lead: int, prefix: str = "yellow") -> Dataset:
    meta = json.loads((FEATURES / f"{prefix}_lead{lead}.json").read_text())
    if meta["demand_hash"] != file_hash(DEMAND):
        raise RuntimeError("Feature cache is stale; run scripts/build_dataset.py")
    x = np.load(FEATURES / f"{prefix}_lead{lead}.npy", mmap_mode="r")
    return Dataset(x, meta["names"], load_demand())
