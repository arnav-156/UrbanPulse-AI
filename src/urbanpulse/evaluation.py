"""Metrics, segment breakdowns and paired day-block bootstrap."""

import numpy as np
import pandas as pd

# Naive baselines can predict exactly 0, for which Poisson deviance is infinite when y > 0.
# All models are floored at this value for the deviance only.
DEVIANCE_FLOOR = 0.05


def poisson_deviance(y: np.ndarray, p: np.ndarray) -> float:
    p = np.maximum(p, DEVIANCE_FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / p), 0.0)
    return float(2 * np.mean(term - y + p))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Point metrics over valid (non-NaN target) cells. WAPE is NaN when there is no demand."""
    ok = ~np.isnan(y)
    y, p = y[ok].astype("float64"), p[ok].astype("float64")
    if np.isnan(p).any():
        raise ValueError("Predictions contain NaN where demand is observed")
    err = p - y
    total = y.sum()
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "poisson_deviance": poisson_deviance(y, p),
        "wape": float(np.abs(err).sum() / total) if total > 0 else float("nan"),
        "bias": float(err.mean()),
        "n": len(y),
    }


def segments(
    ts: pd.DatetimeIndex, y: np.ndarray, p: np.ndarray, peak: float, low: float
) -> dict[str, dict[str, float]]:
    """Metrics by demand level, day type and time of day.

    ``peak``/``low`` are demand cut-offs that must come from training data. Conditioning on the
    realised value makes any mean forecast look biased (regression to the mean), so compare
    segments between models rather than reading their bias in isolation.
    """
    wk = np.asarray(ts.day_of_week >= 5)
    hr = np.asarray(ts.hour)
    rows = {
        "weekday": ~wk,
        "weekend": wk,
        "night_00_06": hr < 6,
        "morning_06_12": (hr >= 6) & (hr < 12),
        "afternoon_12_18": (hr >= 12) & (hr < 18),
        "evening_18_24": hr >= 18,
    }
    out = {k: metrics(y[m], p[m]) for k, m in rows.items() if m.any()}
    with np.errstate(invalid="ignore"):
        cells = {"peak": y >= peak, "low": y <= low, "mid": (y > low) & (y < peak)}
    out |= {k: metrics(y[m], p[m]) for k, m in cells.items() if m.any()}
    return out


def zone_mae(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.nanmean(np.abs(p - y), axis=0)


def daily_mae(ts: pd.DatetimeIndex, y: np.ndarray, p: np.ndarray) -> pd.Series:
    return pd.Series(np.nanmean(np.abs(p - y), axis=1), ts).resample("D").mean().dropna()


def paired_bootstrap(
    ref: pd.Series, new: pd.Series, n: int = 5000, seed: int = 42
) -> dict[str, float]:
    """CI of relative MAE change (new vs ref), resampling whole days.

    Errors within a day are strongly dependent across zones and intervals; days are the
    smallest unit that can be treated as roughly independent.
    """
    if not ref.index.equals(new.index):
        raise ValueError("Models were evaluated on different windows")
    r, m = ref.to_numpy(), new.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(r), (n, len(r)))
    boot = m[idx].mean(1) / r[idx].mean(1) - 1
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "rel_change": float(m.mean() / r.mean() - 1),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "days_improved": float((m < r).mean()),
    }
