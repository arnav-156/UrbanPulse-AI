"""Naive forecasts. All respect the same information cut-off as the models."""

import numpy as np
import pandas as pd

from .features import DAY, WEEK, _mean, shift


def baselines(demand: pd.DataFrame, lead: int, train_end: pd.Timestamp) -> dict[str, np.ndarray]:
    """Forecasts for every row of ``demand``; the static average sees only ts < train_end."""
    y = demand.to_numpy("float32")
    ts = pd.DatetimeIndex(demand.index)
    slot = np.asarray(ts.day_of_week * DAY + ts.hour * 4 + ts.minute // 15)
    train = demand[ts < train_end]
    table = train.groupby(slot[ts < train_end]).mean().reindex(range(WEEK))
    out = {
        "zero": np.zeros_like(y),
        "previous_interval": shift(y, lead),
        "same_time_yesterday": shift(y, DAY),
        "same_time_last_week": shift(y, WEEK),
        "zone_time_of_week_mean": table.to_numpy("float32")[slot],
        "rolling_4_week_mean": _mean([shift(y, WEEK * w) for w in range(1, 5)]),
    }
    # A lagged slot can fall in an excluded DST hour: fall back to the training average.
    fallback = out["zone_time_of_week_mean"]
    return {k: np.where(np.isnan(v), fallback, v) for k, v in out.items()}
