"""Score the selected model on the frozen holdout, once.

    python scripts/final_eval.py            first and only scoring; refuses to run twice
    python scripts/final_eval.py --verify   refit, check the stored numbers, rebuild model and
                                            predictions (needed after a fresh clone)

Selection happens beforehand in configs/default.toml [final], using validation months only.
"""

import json
import platform
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import sklearn

from urbanpulse.baselines import baselines
from urbanpulse.config import PROCESSED, REPORTS, load_config
from urbanpulse.dataset import file_hash, load_dataset
from urbanpulse.experiments import (
    compare,
    fit_fold,
    folds,
    git_commit,
    holdout,
    load_preds,
    load_specs,
    resolve,
    summarise,
)
from urbanpulse.forecast import Bundle, save_bundle
from urbanpulse.intervals import ConformalIntervals, coverage
from urbanpulse.preprocessing import DEMAND

RESULTS = REPORTS / "evaluation" / "final_results.json"
PREDICTIONS = PROCESSED / "holdout_predictions.parquet"
MODEL = "urbanpulse_model"

if __name__ == "__main__":
    verify = "--verify" in sys.argv
    if RESULTS.exists() and not verify:
        raise SystemExit("The holdout was already scored. Use --verify to reproduce it.")
    cfg = load_config()
    lead, final, seed = cfg["forecast"]["lead_steps"], cfg["final"], cfg["seed"]["value"]
    ds, spec = load_dataset(lead), resolve(final["experiment"], load_specs())
    cut = pd.Timestamp(cfg["splits"]["holdout_start"])
    windows = holdout()

    model = fit_fold(ds, spec, cut, final["stride"], seed)
    base = baselines(ds.demand, lead, cut)
    preds = {k: {n: v[ds.mask(s, e)] for n, s, e in windows} for k, v in base.items()}
    preds[MODEL] = {
        n: model.predict(ds.matrix(ds.mask(s, e), model.columns)).reshape(
            -1, len(ds.demand.columns)
        )
        for n, s, e in windows
    }
    scores = {k: summarise(ds, p, windows) for k, p in preds.items()}

    if verify:
        old = json.loads(RESULTS.read_text())["models"]
        for k in scores:
            for m in ("mae", "rmse", "poisson_deviance", "wape"):
                a, b = old[k]["pooled"][m], scores[k]["pooled"][m]
                assert np.isclose(a, b, rtol=1e-6), f"{k} {m}: stored {a}, recomputed {b}"
        print("Reproduced:", {m: round(v, 4) for m, v in scores[MODEL]["pooled"].items()})

    # Intervals are calibrated on out-of-sample validation residuals, all before the holdout.
    val = load_preds(final["experiment"], lead)
    vy = np.concatenate([ds.y[ds.mask(s, e)] for _, s, e in folds()]).ravel()
    vp = np.concatenate([val[n] for n, _, _ in folds()]).ravel()
    ci = ConformalIntervals.fit(vy, vp.astype("float64"), cfg["final"]["interval_level"])

    y = np.concatenate([ds.y[ds.mask(s, e)] for _, s, e in windows])
    p = np.concatenate([preds[MODEL][n] for n, _, _ in windows])
    ts = pd.DatetimeIndex(np.concatenate([ds.ts[ds.mask(s, e)] for _, s, e in windows]))
    lo, hi = ci.predict(p.astype("float64"))
    peak = scores[MODEL]["thresholds"]["peak"]
    # Coverage by *forecast* level: conditioning on the outcome would be misleading.
    levels = {"forecast_low_<1": p < 1, "forecast_mid": (p >= 1) & (p < peak),
              f"forecast_high_>={peak:.0f}": p >= peak}  # fmt: skip
    cov = {"nominal": ci.level, "overall": coverage(y, lo, hi)}
    cov |= {k: coverage(y[m], lo[m], hi[m]) for k, m in levels.items()}
    zone_cov = [coverage(y[:, j], lo[:, j], hi[:, j])["coverage"] for j in range(y.shape[1])]
    cov["zone_coverage_min_median_max"] = np.quantile(zone_cov, [0, 0.5, 1]).round(4).tolist()

    meta = {
        "experiment": final["experiment"],
        "spec": spec | {"stride": final["stride"], "seed": seed},
        "features": model.columns,
        "lead_steps": lead,
        "train_period": [cfg["splits"]["train_start"], str(cut.date())],
        "holdout_period": [str(windows[0][1].date()), str(windows[-1][2].date())],
        "demand_hash": file_hash(DEMAND),
        "git": git_commit(),
        "scored_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    result = meta | {
        "models": scores,
        "model_vs": {k: compare(ds, preds[k], preds[MODEL], windows) for k in base if k != "zero"},
        "intervals": cov,
    }
    if not verify:
        RESULTS.write_text(json.dumps(result, indent=2) + "\n")
    save_bundle(Bundle(model, ci, lead, meta))

    n_t, n_z = y.shape
    out = pd.DataFrame(
        {"ts": np.repeat(ts, n_z), "zone": np.tile([int(c) for c in ds.demand.columns], n_t),
         "actual": y.ravel(), "predicted": p.ravel(), "lower": lo.ravel(), "upper": hi.ravel()}
    )  # fmt: skip
    for k in base:
        out[k] = np.concatenate([preds[k][n] for n, _, _ in windows]).ravel()
    out.to_parquet(PREDICTIONS, index=False)

    for k, v in scores.items():
        print(k, {m: round(x, 3) for m, x in v["pooled"].items()})
    print(json.dumps(result["model_vs"], indent=1), json.dumps(cov, indent=1), sep="\n")
