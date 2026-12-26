"""Leakage-safe feature construction.

Timing contract. A row for target interval ``i`` (starting at ``ts[i]``) is forecast at
origin time ``ts[i] - (lead-1)*15min``. The newest fully observed interval is ``o = i - lead``.
Every demand-derived value uses intervals <= o only. ``tests/test_features.py`` proves this by
corrupting everything after ``o`` and checking that the row does not change.
"""

import holidays
import numpy as np
import pandas as pd

from .geo import ZoneGeo
from .preprocessing import STEPS_PER_DAY

DAY, WEEK = STEPS_PER_DAY, 7 * STEPS_PER_DAY

GROUPS: dict[str, list[str]] = {
    "zone": ["zone", "lat", "lon", "area_km2"],
    "calendar": [
        "hour", "dow", "weekend", "month", "holiday",
        "tod_sin", "tod_cos", "dow_sin", "dow_cos",
    ],
    "lags": ["prev_15", "prev_30", "roll_1h", "roll_2h", "same_yesterday", "same_last_week"],
    "spatial": ["adjacent_prev_15", "nearby_prev_15", "city_prev_15", "city_share_2h"],
    # Candidate groups, only retained if an experiment supports them.
    "seasonal": ["week_mean_4", "week_origin_4", "yesterday_1h", "last_week_1h"],
    "surprise": ["zone_surprise_2h", "city_surprise_1h", "adjacent_surprise_1h"],
    "holiday_ctx": ["day_before_holiday", "day_after_holiday", "lag_week_holiday"],
    "dropoffs": ["dropoffs_prev_15", "dropoffs_1h", "adjacent_dropoffs_prev_15"],
    "weather": ["temp_f", "precip_in", "precip_3h", "wind_kt"],
}  # fmt: skip
BASE = ["zone", "calendar", "lags", "spatial"]
CATEGORICAL = ["zone"]


def shift(a: np.ndarray, k: int) -> np.ndarray:
    """Value ``k`` steps earlier along axis 0; NaN where history does not exist."""
    if k < 0:
        raise ValueError("Negative shift would read the future")
    out = np.full_like(a, np.nan)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


def _mean(arrays: list[np.ndarray]) -> np.ndarray:
    """NaN-ignoring mean without the all-NaN warning."""
    total = np.zeros_like(arrays[0])
    n = np.zeros_like(arrays[0])
    for a in arrays:
        ok = ~np.isnan(a)
        total[ok] += a[ok]
        n += ok
    return np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)


def rolling(a: np.ndarray, first: int, width: int) -> np.ndarray:
    """Mean of the ``width`` values ending ``first`` steps before each row."""
    return _mean([shift(a, first + k) for k in range(width)])


def calendar_features(ts: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    hol = holidays.US(years=range(ts[0].year - 1, ts[-1].year + 2))  # federal holidays
    days = ts.normalize()

    def is_hol(offset: int) -> np.ndarray:
        shifted = days + pd.Timedelta(days=offset)
        lut = {d: d.date() in hol for d in shifted.unique()}
        return np.array([lut[d] for d in shifted], dtype="float32")

    tod = (ts.hour * 60 + ts.minute).to_numpy() / 1440 * 2 * np.pi
    # Time of week, so Sunday 23:45 and Monday 00:00 are neighbours.
    dow = ts.day_of_week.to_numpy() / 7 * 2 * np.pi
    return {
        "hour": (ts.hour + ts.minute / 60).to_numpy(),
        "dow": ts.day_of_week.to_numpy(),
        "weekend": (ts.day_of_week >= 5).astype("float32"),
        "month": ts.month.to_numpy(),
        "holiday": is_hol(0),
        "tod_sin": np.sin(tod), "tod_cos": np.cos(tod),
        "dow_sin": np.sin(dow), "dow_cos": np.cos(dow),
        "day_before_holiday": is_hol(1),
        "day_after_holiday": is_hol(-1),
        "lag_week_holiday": is_hol(-7),
    }  # fmt: skip


def build_features(
    demand: pd.DataFrame,
    geo: ZoneGeo,
    lead: int,
    dropoffs: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return float32 array (time, zone, feature) and the feature names."""
    if lead < 1:
        raise ValueError("lead must be >= 1: lead 0 would read the target itself")
    ts = pd.DatetimeIndex(demand.index)
    if not (ts[1:] - ts[:-1] == pd.Timedelta("15min")).all():
        raise ValueError("Demand must be a gap-free 15-minute grid")
    if [int(c) for c in demand.columns] != geo.zones:
        raise ValueError("Demand columns must match zone geography order")
    y = demand.to_numpy("float32")
    n_t, n_z = y.shape

    def adj(a: np.ndarray, w: np.ndarray = geo.adjacency) -> np.ndarray:
        return np.where(w.sum(1) > 0, a @ w.T, np.nan)

    near = np.exp(-geo.distance_km / 1.0) * (geo.distance_km < 3)
    np.fill_diagonal(near, 0)
    near = (near / np.maximum(near.sum(1, keepdims=True), 1e-9)).astype("float32")

    prev = shift(y, lead)
    city = y.mean(axis=1, keepdims=True)
    roll2h = rolling(y, lead, 8)
    # Typical level of the *origin* and *target* slots over the four previous weeks.
    target4 = _mean([shift(y, WEEK * w) for w in range(1, 5)])
    origin2h4 = _mean([rolling(y, WEEK * w + lead, 8) for w in range(1, 5)])
    origin1h4 = _mean([rolling(y, WEEK * w + lead, 4) for w in range(1, 5)])
    roll1h = rolling(y, lead, 4)

    f: dict[str, np.ndarray] = {
        "zone": np.arange(n_z)[None, :],
        "lat": geo.lat[None, :], "lon": geo.lon[None, :], "area_km2": geo.area_km2[None, :],
        "prev_15": prev,
        "prev_30": shift(y, lead + 1),
        "roll_1h": roll1h,
        "roll_2h": roll2h,
        "same_yesterday": shift(y, DAY),
        "same_last_week": shift(y, WEEK),
        "adjacent_prev_15": adj(prev),
        "nearby_prev_15": adj(prev, near),
        "city_prev_15": shift(city, lead),
        "city_share_2h": roll2h / np.maximum(roll2h.sum(1, keepdims=True), 1e-9),
        "week_mean_4": target4,
        "week_origin_4": origin1h4,
        # Centred hour around the lagged slot; its newest term is DAY-2 >= lead for lead <= 94.
        "yesterday_1h": rolling(y, DAY - 2, 5),
        "last_week_1h": rolling(y, WEEK - 2, 5),
        "zone_surprise_2h": (roll2h + 1) / (origin2h4 + 1),
        "city_surprise_1h": (roll1h.sum(1, keepdims=True) + 1)
        / (origin1h4.sum(1, keepdims=True) + 1),
        "adjacent_surprise_1h": (adj(roll1h) + 1) / (adj(origin1h4) + 1),
    }  # fmt: skip
    f |= {k: v[:, None] for k, v in calendar_features(ts).items()}
    if dropoffs is not None:
        d = dropoffs.to_numpy("float32")
        f["dropoffs_prev_15"] = shift(d, lead)
        f["dropoffs_1h"] = rolling(d, lead, 4)
        f["adjacent_dropoffs_prev_15"] = adj(shift(d, lead))
    if weather is not None:
        # weather rows hold the last report available at the END of each interval
        w = weather.reindex(ts)
        f |= {c: shift(w[[c]].to_numpy("float32"), lead) for c in GROUPS["weather"]}

    names = [n for g in GROUPS.values() for n in g if n in f]
    out = np.empty((n_t, n_z, len(names)), dtype="float32")
    for j, name in enumerate(names):
        out[..., j] = f[name]
    return out, names


def select(groups: list[str], drop: list[str] | None = None) -> list[str]:
    return [n for g in groups for n in GROUPS[g] if n not in (drop or [])]
