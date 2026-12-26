"""Prediction intervals from out-of-sample residuals (split conformal, by forecast level).

Count noise grows with the mean, so residuals are scaled by sqrt(prediction + 1) and
calibrated separately per forecast-level bin. Coverage is only as good as the assumption that
future residuals resemble calibration ones: always report measured coverage beside them.
"""

from dataclasses import dataclass

import numpy as np

EDGES = np.array([0.5, 2, 5, 10, 20, 40, 80], dtype="float64")


@dataclass(frozen=True)
class ConformalIntervals:
    level: float
    lower: np.ndarray  # scaled residual quantiles, one per forecast-level bin
    upper: np.ndarray

    @classmethod
    def fit(cls, y: np.ndarray, p: np.ndarray, level: float = 0.8) -> "ConformalIntervals":
        ok = ~np.isnan(y)
        y, p = y[ok], p[ok]
        score, bins = (y - p) / np.sqrt(p + 1), np.digitize(p, EDGES)
        lo, hi = [], []
        for b in range(len(EDGES) + 1):
            s = score[bins == b]
            if len(s) < 200:
                raise ValueError(f"Only {len(s)} calibration points in forecast bin {b}")
            a = (1 - level) / 2
            lo.append(np.quantile(s, a, method="lower"))
            hi.append(np.quantile(s, 1 - a, method="higher"))
        return cls(level, np.array(lo), np.array(hi))

    def predict(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Integer bounds (counts are integers), never below zero."""
        b, scale = np.digitize(p, EDGES), np.sqrt(p + 1)
        lo = np.maximum(np.ceil(p + self.lower[b] * scale - 1e-6), 0)
        return lo, np.maximum(np.floor(p + self.upper[b] * scale + 1e-6), lo)


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, float]:
    ok = ~np.isnan(y)
    y, lo, hi = y[ok], lo[ok], hi[ok]
    return {
        "coverage": float(((y >= lo) & (y <= hi)).mean()),
        "below": float((y < lo).mean()),
        "above": float((y > hi).mean()),
        "mean_width": float((hi - lo).mean()),
    }
