"""Config-driven rolling-origin experiments with an append-only registry."""

import json
import math
import platform
import subprocess
import time
import tomllib
from datetime import UTC, datetime
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import sklearn

from .baselines import baselines
from .config import EXPERIMENTS, ROOT, load_config
from .dataset import Dataset
from .evaluation import daily_mae, metrics, paired_bootstrap, segments, zone_mae
from .features import WEEK, select
from .models import CountModel

REGISTRY = EXPERIMENTS / "registry.jsonl"
PREDS = EXPERIMENTS / "predictions"


def load_specs() -> dict[str, dict]:
    return tomllib.loads((ROOT / "configs" / "experiments.toml").read_text(encoding="utf-8"))


def resolve(name: str, specs: dict[str, dict]) -> dict:
    """Follow ``parent`` links to a full definition."""
    s = specs[name]
    base = resolve(s["parent"], specs) if "parent" in s else {"drop": [], "params": {}}
    out = base | {k: s[k] for k in ("model", "groups", "stride", "history_days") if k in s}
    out["groups"] = [*out["groups"], *s.get("add_groups", [])]
    out["drop"] = [*base["drop"], *s.get("drop", []), *s.get("drop_features", [])]
    out["params"] = base["params"] | s.get("params", {})
    return out


Window = tuple[str, pd.Timestamp, pd.Timestamp]


def folds() -> list[Window]:
    cfg = load_config()["splits"]
    out = []
    for m in cfg["validation_months"]:
        start = pd.Timestamp(f"{m}-01")
        end = start + pd.offsets.MonthBegin(1)
        if end > pd.Timestamp(cfg["holdout_start"]):
            raise ValueError(f"Validation month {m} overlaps the final holdout")
        out.append((m, start, end))
    return out


def holdout() -> list[Window]:
    """The frozen final test period, as calendar months. Only scripts/final_eval.py uses it."""
    cfg = load_config()["splits"]
    starts = pd.date_range(cfg["holdout_start"], cfg["holdout_end"], freq="MS", inclusive="left")
    return [(f"{s:%Y-%m}", s, s + pd.offsets.MonthBegin(1)) for s in starts]


def train_rows(ds: Dataset, end: pd.Timestamp, stride: int, history_days: int | None) -> np.ndarray:
    """Every ``stride``-th interval before ``end``."""
    if math.gcd(stride, WEEK) != 1:
        raise ValueError(f"Stride {stride} would skip some times of the week entirely")
    start = pd.Timestamp(load_config()["splits"]["train_start"])
    if history_days:
        start = max(start, end - pd.Timedelta(days=history_days))
    rows = ds.mask(start, end)
    if stride > 1:
        rows &= np.arange(len(rows)) % stride == 0
    return rows


def fit_fold(ds: Dataset, spec: dict, end: pd.Timestamp, stride: int, seed: int) -> CountModel:
    cols = select(spec["groups"], spec["drop"])
    rows = train_rows(ds, end, stride, spec.get("history_days"))
    model = CountModel(spec["model"], cols, seed=seed, **spec["params"])
    return model.fit(ds.matrix(rows, cols), ds.y[rows].ravel())


def git_commit() -> str:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain") else "")


def summarise(
    ds: Dataset, preds: dict[str, np.ndarray], windows: list[Window] | None = None
) -> dict[str, Any]:
    """Fold, pooled, segment and zone metrics for predictions keyed by window name."""
    windows = windows or folds()
    out: dict[str, Any] = {"folds": {}}
    ys, ps, tss = [], [], []
    train_y = ds.y[ds.mask(load_config()["splits"]["train_start"], folds()[0][1])]
    peak, low = np.nanquantile(train_y, [0.9, 0.5])
    for name, start, end in windows:
        m = ds.mask(start, end)
        out["folds"][name] = metrics(ds.y[m], preds[name])
        ys.append(ds.y[m])
        ps.append(preds[name])
        tss.append(ds.ts[m])
    y, p = np.concatenate(ys), np.concatenate(ps)
    ts = pd.DatetimeIndex(np.concatenate(tss))
    out["pooled"] = metrics(y, p)
    out["segments"] = segments(ts, y, p, float(peak), float(low))
    out["thresholds"] = {"peak": float(peak), "low": float(low)}
    out["zone_mae"] = dict(zip(ds.demand.columns, zone_mae(y, p).round(4).tolist(), strict=True))
    return out


def pooled_daily(
    ds: Dataset, preds: dict[str, np.ndarray], windows: list[Window] | None = None
) -> pd.Series:
    return pd.concat(
        daily_mae(ds.ts[ds.mask(s, e)], ds.y[ds.mask(s, e)], preds[n])
        for n, s, e in windows or folds()
    )


def compare(
    ds: Dataset,
    ref: dict[str, np.ndarray],
    new: dict[str, np.ndarray],
    windows: list[Window] | None = None,
) -> dict[str, Any]:
    """Paired comparison of two models on identical windows."""
    windows = windows or folds()
    r = {n: metrics(ds.y[ds.mask(s, e)], ref[n]) for n, s, e in windows}
    m = {n: metrics(ds.y[ds.mask(s, e)], new[n]) for n, s, e in windows}
    daily = pooled_daily(ds, ref, windows), pooled_daily(ds, new, windows)
    out: dict[str, Any] = paired_bootstrap(*daily)
    out["folds_improved"] = sum(m[n]["mae"] < r[n]["mae"] for n in r)
    n = [r[k]["n"] for k in r]
    dev = [np.average([d[k]["poisson_deviance"] for k in r], weights=n) for d in (r, m)]
    out["deviance_change"] = float(dev[1] / dev[0] - 1)
    y = np.concatenate([ds.y[ds.mask(s, e)] for _, s, e in windows])
    z = [zone_mae(y, np.concatenate([d[k] for k, _, _ in windows])) for d in (ref, new)]
    out["zones_improved"] = int((z[1] < z[0]).sum())
    return out


def decide(cmp: dict, rule: dict, simplify: bool) -> str:
    if simplify:
        return "accept" if cmp["rel_change"] < rule["max_simplify_loss"] else "reject"
    good = (
        cmp["rel_change"] <= -rule["min_rel_gain"]
        and cmp["ci_high"] < 0
        and cmp["folds_improved"] >= rule["min_folds"]
        and cmp["deviance_change"] <= 0
    )
    return "accept" if good else "reject"


def load_preds(name: str, lead: int) -> dict[str, np.ndarray]:
    with np.load(PREDS / f"{name}_lead{lead}.npz") as z:
        return {k: z[k] for k in z.files}


def record(entry: dict) -> None:
    with REGISTRY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def registry() -> list[dict]:
    if not REGISTRY.exists():
        return []
    return [json.loads(x) for x in REGISTRY.read_text(encoding="utf-8").splitlines() if x]


def run(name: str, ds: Dataset, lead: int) -> dict:
    """Run one experiment over all folds, compare with its parent, append to the registry."""
    specs, cfg = load_specs(), load_config()
    raw, spec, rule = specs[name], resolve(name, specs), specs["rule"]
    stride, seed = spec.get("stride", rule["train_stride"]), cfg["seed"]["value"]
    preds, fit_s = {}, 0.0
    for fold, start, end in folds():
        t = time.time()
        model = fit_fold(ds, spec, start, stride, seed)
        fit_s += time.time() - t
        m = ds.mask(start, end)
        preds[fold] = model.predict(ds.matrix(m, model.columns)).reshape(m.sum(), -1)
        print(name, fold, metrics(ds.y[m], preds[fold]), f"{time.time() - t:.0f}s", flush=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PREDS / f"{name}_lead{lead}.npz", **preds)  # type: ignore[arg-type]
    entry = {
        "experiment": name,
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "hypothesis": raw["hypothesis"],
        "parent": raw.get("parent"),
        "lead_steps": lead,
        "spec": spec | {"stride": stride, "seed": seed},
        "features": select(spec["groups"], spec["drop"]),
        "train_start": cfg["splits"]["train_start"],
        "validation_months": cfg["splits"]["validation_months"],
        "fit_seconds": round(fit_s, 1),
        "git": git_commit(),
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "numpy": np.__version__,
        },
        **summarise(ds, preds),
    }
    if raw.get("parent"):
        cmp = compare(ds, load_preds(raw["parent"], lead), preds)
        entry["vs_parent"] = cmp
        entry["decision"] = decide(cmp, rule, raw.get("simplify", False))
        print(name, entry["decision"], {k: round(v, 4) for k, v in cmp.items()}, flush=True)
    record(entry)
    return entry


def run_baselines(ds: Dataset, lead: int) -> dict[str, dict]:
    by_fold = {n: baselines(ds.demand, lead, s) for n, s, _ in folds()}
    out = {}
    PREDS.mkdir(parents=True, exist_ok=True)
    for b in next(iter(by_fold.values())):
        preds = {n: by_fold[n][b][ds.mask(s, e)] for n, s, e in folds()}
        np.savez_compressed(PREDS / f"{b}_lead{lead}.npz", **preds)  # type: ignore[arg-type]
        out[b] = summarise(ds, preds)
    return out
