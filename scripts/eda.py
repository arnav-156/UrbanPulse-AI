"""Exploratory statistics on the development period (holdout excluded). Writes eda.json."""

import json

import numpy as np
import pandas as pd

from urbanpulse.config import PROCESSED, REPORTS, load_config
from urbanpulse.features import WEEK
from urbanpulse.geo import load_geo
from urbanpulse.preprocessing import load_demand, manhattan_zones

if __name__ == "__main__":
    g = load_demand()[: pd.Timestamp(load_config()["splits"]["holdout_start"])].iloc[:-1]
    names, mean = manhattan_zones(), g.mean()
    y, geo = g.to_numpy(), load_geo()
    # Deviation from the zone's own time-of-week mean: what is left to forecast.
    slot = np.arange(len(g)) % WEEK
    resid = g - g.groupby(slot).transform("mean")
    r = resid.fillna(0).to_numpy()
    corr = np.corrcoef(r.T)
    near = geo.adjacency > 0
    far = (geo.distance_km > 6) & ~near
    lagged = {
        str(k): float(np.corrcoef(r[k:].ravel(), r[: len(r) - k].ravel())[0, 1])
        for k in (1, 2, 4, 8, 96, 672)
    }
    w = pd.read_parquet(PROCESSED / "weather.parquet").loc[g.index]
    rel = g.sum(axis=1) / g.groupby(slot).transform("mean").sum(axis=1)
    wet = w["precip_in"] >= 0.05
    out = {
        "period": [str(g.index[0]), str(g.index[-1])],
        "mean_per_zone_interval": float(np.nanmean(y)),
        "zero_share": float(np.nanmean(np.where(np.isnan(y), np.nan, y == 0))),
        "variance_to_mean_median_zone": float((resid.var() / mean).median()),
        "top10_zone_share": float(mean.nlargest(10).sum() / mean.sum()),
        "busiest": {names[int(k)]: round(v, 1) for k, v in mean.nlargest(8).items()},
        "zones_below_1_per_interval": int((mean < 1).sum()),
        "hourly_mean": g.mean(axis=1).groupby(g.index.hour).mean().round(2).tolist(),
        "weekday_mean": g.mean(axis=1).groupby(g.index.day_of_week).mean().round(2).tolist(),
        "monthly_mean": {
            f"{k:%Y-%m}": round(v, 2) for k, v in g.mean(axis=1).resample("MS").mean().items()
        },
        "residual_autocorrelation_by_lag": lagged,
        "residual_corr_adjacent": float(corr[near].mean()),
        "residual_corr_beyond_6km": float(corr[far].mean()),
        "relative_demand_wet": float(rel[wet].mean()),
        "relative_demand_dry": float(rel[~wet].mean()),
    }
    (REPORTS / "evaluation" / "eda.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
