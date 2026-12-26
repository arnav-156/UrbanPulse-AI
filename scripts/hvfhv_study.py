"""Uber (HVFHV) as a separate demand population. Development data only: June-August 2026.

1. Does the same method work on Uber demand when trained on Uber?
2. Does a Yellow-trained model transfer to Uber (is pooling defensible)?
3. Does recent Uber demand help to forecast Yellow demand?
Train 1 June - 31 July, validate August. Short history, so results are indicative.
"""

import json

import numpy as np
import pandas as pd

from urbanpulse.baselines import baselines
from urbanpulse.config import PROCESSED, REPORTS, load_config
from urbanpulse.evaluation import daily_mae, metrics, paired_bootstrap
from urbanpulse.experiments import load_specs, resolve
from urbanpulse.features import build_features, select, shift
from urbanpulse.geo import load_geo
from urbanpulse.models import CountModel
from urbanpulse.preprocessing import load_demand, to_grid

MONTHS, SPLIT, END = ["2026-06", "2026-07", "2026-08"], "2026-08-01", "2026-09-01"
STRIDE = 5

if __name__ == "__main__":
    cfg, geo = load_config(), load_geo()
    lead = cfg["forecast"]["lead_steps"]
    # Demand-only version of the selected specification.
    spec = resolve(cfg["final"]["experiment"], load_specs())
    cols = select([g for g in spec["groups"] if g not in ("dropoffs", "weather")], spec["drop"])
    counts = pd.concat(pd.read_parquet(PROCESSED / f"hvfhv_counts_{m}.parquet") for m in MONTHS)
    span = pd.Timestamp(f"{MONTHS[0]}-01"), pd.Timestamp(END)
    grids = {
        "uber": to_grid(counts[counts["license"] == "HV0003"], *span, geo.zones),
        "yellow": load_demand().loc[span[0] : span[1] - pd.Timedelta("1min")],
    }
    ts = pd.DatetimeIndex(grids["uber"].index)
    train = np.asarray(ts < SPLIT) & (np.arange(len(ts)) % STRIDE == 0)
    test = np.asarray(ts >= SPLIT)
    feats = {}
    for k, g in grids.items():
        x, names = build_features(g, geo, lead)
        feats[k] = x[..., [names.index(c) for c in cols]]

    def fit_predict(xf: np.ndarray, y: np.ndarray, xt: np.ndarray, names: list[str]) -> np.ndarray:
        m = CountModel("hgb", names, **spec["params"])
        m.fit(xf[train].reshape(-1, len(names)), y[train].ravel())
        return m.predict(xt[test].reshape(-1, len(names))).reshape(test.sum(), -1)

    y = {k: g.to_numpy("float32") for k, g in grids.items()}
    preds = {k: fit_predict(feats[k], y[k], feats[k], cols) for k in grids}
    out: dict = {"period": {"train": [MONTHS[0], SPLIT], "validate": [SPLIT, END]}}
    for k, g in grids.items():
        base = {n: b[test] for n, b in baselines(g, lead, pd.Timestamp(SPLIT)).items()}
        out[k] = {n: metrics(y[k][test], p) for n, p in (base | {"own_model": preds[k]}).items()}
    transfer = fit_predict(feats["yellow"], y["yellow"], feats["uber"], cols)
    out["uber"]["yellow_trained_model"] = metrics(y["uber"][test], transfer)

    # Uber's newest observed interval and trailing hour as extra inputs for Yellow.
    extra = np.stack([shift(y["uber"], lead), shift(y["uber"], lead + 1)], axis=-1)
    names2 = [*cols, "uber_prev_15", "uber_prev_30"]
    x2 = np.concatenate([feats["yellow"], extra], axis=-1)
    with_uber = fit_predict(x2, y["yellow"], x2, names2)
    out["yellow"]["own_model_plus_uber_lags"] = metrics(y["yellow"][test], with_uber)
    d = [daily_mae(ts[test], y["yellow"][test], p) for p in (preds["yellow"], with_uber)]
    out["uber_lags_effect_on_yellow"] = paired_bootstrap(*d)

    zm = {k: np.nanmean(v, axis=0) for k, v in y.items()}
    hod = {k: g.mean(axis=1).groupby(ts.hour).mean() for k, g in grids.items()}
    out["zone_mean_correlation"] = float(np.corrcoef(zm["uber"], zm["yellow"])[0, 1])
    out["hour_profile_correlation"] = float(np.corrcoef(hod["uber"], hod["yellow"])[0, 1])
    (REPORTS / "evaluation" / "hvfhv_study.json").write_text(json.dumps(out, indent=2) + "\n")
    for k in grids:
        print(k, pd.DataFrame(out[k]).T.round(3).to_string(), sep="\n")
    print({k: v for k, v in out.items() if k not in grids})
