"""Failure analysis on validation months for one experiment (default: the selected one)."""

import json
import sys

import numpy as np
import pandas as pd

from urbanpulse.baselines import baselines
from urbanpulse.config import REPORTS, load_config
from urbanpulse.dataset import load_dataset
from urbanpulse.experiments import folds, load_preds
from urbanpulse.features import WEEK, _mean, shift
from urbanpulse.intervals import ConformalIntervals, coverage

if __name__ == "__main__":
    cfg = load_config()
    name, lead = (sys.argv[1:] or [cfg["final"]["experiment"]])[0], cfg["forecast"]["lead_steps"]
    ds, preds = load_dataset(lead), load_preds(name, lead)
    usual = _mean([shift(ds.y, WEEK * w) for w in range(1, 5)])
    prev = baselines(ds.demand, lead, folds()[0][1])["previous_interval"]
    parts = [(n, ds.mask(s, e)) for n, s, e in folds()]
    y = np.concatenate([ds.y[m] for _, m in parts])
    p = np.concatenate([preds[n] for n, _ in parts])
    u, b = (np.concatenate([a[m] for _, m in parts]) for a in (usual, prev))
    ok = ~np.isnan(y)

    # C. Surges and slumps relative to the usual level of that zone and slot.
    out: dict = {"experiment": name}
    with np.errstate(invalid="ignore"):
        cases = {"surge": ok & (y >= 1.5 * u) & (y - u >= 10),
                 "slump": ok & (y <= 0.5 * u) & (u - y >= 10)}  # fmt: skip
    for k, m in cases.items():
        out[k] = {
            "share_of_cells": float(m.sum() / ok.sum()),
            "mean_actual": float(y[m].mean()),
            "mean_usual": float(u[m].mean()),
            "mean_predicted": float(p[m].mean()),
            "share_of_deviation_anticipated": float((p[m] - u[m]).mean() / (y[m] - u[m]).mean()),
            "mae_model": float(np.abs(y - p)[m].mean()),
            "mae_previous_interval": float(np.abs(y - b)[m].mean()),
        }

    # Noise floor: error left even if every forecast were the exact Poisson rate.
    rng = np.random.default_rng(cfg["seed"]["value"])
    out["mae"] = float(np.abs(y - p)[ok].mean())
    out["poisson_noise_floor_mae"] = float(np.abs(rng.poisson(p) - p)[ok].mean())
    edges = [0, 0.5, 2, 5, 10, 20, 40, 80, np.inf]
    out["calibration_by_forecast_level"] = [
        {"from": lo, "n": int(m.sum()), "actual": float(y[m].mean()),
         "predicted": float(p[m].mean()),
         "variance_over_mean": float(((y - p)[m] ** 2).mean() / p[m].mean())}
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        if (m := ok & (p >= lo) & (p < hi)).any()
    ]  # fmt: skip

    # E. Conformal intervals, each month calibrated only on the EARLIER validation months.
    rows = {}
    for i, (n, m) in enumerate(parts):
        if i == 0:
            continue
        cy = np.concatenate([ds.y[q].ravel() for _, q in parts[:i]])
        cp = np.concatenate([preds[k].ravel() for k, _ in parts[:i]]).astype("float64")
        for level in (0.8, 0.95):
            ci = ConformalIntervals.fit(cy, cp, level)
            rows[f"{n}@{level}"] = coverage(ds.y[m], *ci.predict(preds[n].astype("float64")))
    out["interval_coverage"] = rows
    q = np.sqrt(np.maximum(p, 0)) * 1.2816
    out["plain_poisson_80_coverage"] = coverage(y, np.ceil(p - q), np.floor(p + q))["coverage"]

    day = pd.Series(np.nanmean(np.abs(y - p), axis=1),
                    np.concatenate([ds.ts[m] for _, m in parts]))  # fmt: skip
    worst = day.resample("D").mean().dropna().nlargest(8)
    out["worst_days"] = {str(k.date()): round(v, 2) for k, v in worst.items()}
    (REPORTS / "evaluation" / "error_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
