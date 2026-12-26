"""Serving path: one forecast for every zone from history available at an origin time."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODELS
from .features import WEEK, build_features
from .geo import ZoneGeo
from .intervals import ConformalIntervals
from .models import CountModel

MODEL_PATH = MODELS / "final_model.joblib"
STEP = pd.Timedelta("15min")
# Longest look-back of any feature (four weeks plus a two-hour window), with slack.
HISTORY = 4 * WEEK + 16


@dataclass
class Bundle:
    model: CountModel
    intervals: ConformalIntervals
    lead: int
    metadata: dict


def save_bundle(bundle: Bundle, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_bundle(path: Path = MODEL_PATH) -> Bundle:
    """Load a locally trained bundle. joblib executes code: never load untrusted files."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/final_eval.py first")
    return joblib.load(path)


def predict_at(
    bundle: Bundle,
    demand: pd.DataFrame,
    geo: ZoneGeo,
    origin: pd.Timestamp,
    dropoffs: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Forecast [origin + (lead-1)*15min, +15min). Rows at or after ``origin`` are never read.

    ``origin`` may equal the end of the data, which yields a genuine out-of-data forecast.
    """
    if origin != origin.floor(STEP):
        raise ValueError("Origin must lie on a 15-minute boundary")
    start, target = origin - HISTORY * STEP, origin + (bundle.lead - 1) * STEP
    if start < demand.index[0]:
        raise ValueError(f"Origin needs {HISTORY / WEEK:.0f} weeks of history")
    if origin > demand.index[-1] + STEP:
        raise ValueError(f"No observations up to {origin}; data ends {demand.index[-1] + STEP}")
    index = pd.date_range(start, target, freq=STEP, name="ts")

    def visible(df: pd.DataFrame | None) -> pd.DataFrame | None:
        return None if df is None else df[(df.index >= start) & (df.index < origin)].reindex(index)

    past = visible(demand)
    assert past is not None
    x, names = build_features(past, geo, bundle.lead, visible(dropoffs), visible(weather))
    cols = [names.index(c) for c in bundle.model.columns]
    p = bundle.model.predict(x[-1][:, cols])
    lo, hi = bundle.intervals.predict(p.astype("float64"))
    return pd.DataFrame(
        {"zone": geo.zones, "origin": origin, "target_start": target,
         "target_end": target + STEP, "predicted": p, "lower": lo, "upper": hi}
    )  # fmt: skip


def actual_at(demand: pd.DataFrame, target: pd.Timestamp) -> np.ndarray:
    """Observed demand for the target interval, NaN where not (yet) observed."""
    if target in demand.index:
        return demand.loc[target].to_numpy("float32")
    return np.full(demand.shape[1], np.nan, "float32")
