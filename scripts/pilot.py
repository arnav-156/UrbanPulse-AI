"""Phase 5 reproduction: one month, three training weeks, one frozen test day.

Run for the project's definition (lead 2: 10:00 -> 10:15-10:30) and for the easier
"next interval" definition (lead 1: 10:00 -> 10:00-10:15) that tutorials normally use.
"""

import json
import time

import numpy as np
import pandas as pd

from urbanpulse.baselines import baselines
from urbanpulse.config import EXPERIMENTS, RAW, load_config
from urbanpulse.evaluation import metrics
from urbanpulse.features import BASE, build_features, select
from urbanpulse.geo import load_geo
from urbanpulse.models import CountModel
from urbanpulse.preprocessing import aggregate_yellow, manhattan_zones, month_bounds, to_grid

if __name__ == "__main__":
    cfg = load_config()
    p, zones = cfg["pilot"], list(manhattan_zones())
    months = ["2025-09", cfg["data"]["pilot_month"]]  # September only supplies lag history
    counts = pd.concat(
        aggregate_yellow(RAW / f"yellow_tripdata_{m}.parquet", m, zones) for m in months
    )
    grid = to_grid(counts, month_bounds(months[0])[0], month_bounds(months[-1])[1], zones)
    ts, y, geo = pd.DatetimeIndex(grid.index), grid.to_numpy(), load_geo()
    test_end = pd.Timestamp(p["test_day"]) + pd.Timedelta(days=1)
    windows = {
        "validation": (ts >= p["train_end"]) & (ts < p["validation_end"]),
        "test_day": (ts >= p["test_day"]) & (ts < test_end),
    }
    train = (ts >= p["train_start"]) & (ts < p["train_end"])
    results: dict = {}
    for lead in (2, 1):
        x, names = build_features(grid, geo, lead)
        # One month cannot identify a month effect.
        cols = select(BASE, drop=["month"])
        xs = x[..., [names.index(c) for c in cols]]
        t0 = time.time()
        model = CountModel("hgb", cols).fit(xs[train].reshape(-1, len(cols)), y[train].ravel())
        preds = baselines(grid, lead, pd.Timestamp(p["train_end"]))
        preds["hist_gradient_boosting"] = np.full_like(y, np.nan)
        for w in windows.values():
            preds["hist_gradient_boosting"][w] = model.predict(
                xs[w].reshape(-1, len(cols))
            ).reshape(-1, len(zones))
        res = {w: {k: metrics(y[m], v[m]) for k, v in preds.items()} for w, m in windows.items()}
        results[f"lead_{lead}"] = res
        print(
            f"\nlead {lead}: fit+predict {time.time() - t0:.0f}s, {train.sum() * len(zones)} rows"
        )
        for w, r in res.items():
            print(w, pd.DataFrame(r).T.round(3).to_string(), sep="\n")
    (EXPERIMENTS / "pilot.json").write_text(json.dumps(results, indent=2) + "\n")
