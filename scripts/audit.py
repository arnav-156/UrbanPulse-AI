"""Independent checks of the finished project. Recomputes things by a different route.

Exits non-zero if any check fails. Writes reports/audit/audit.json.
"""

import hashlib
import json
import re
import subprocess

import numpy as np
import pandas as pd

from urbanpulse.config import PROCESSED, RAW, REPORTS, ROOT, load_config
from urbanpulse.dataset import load_dataset
from urbanpulse.experiments import folds, holdout, load_specs, registry, resolve, train_rows
from urbanpulse.preprocessing import load_demand

CHECKS: dict[str, str] = {}


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS[name] = ("PASS" if ok else "FAIL") + (f": {detail}" if detail else "")
    print(CHECKS[name][:4], name, detail, flush=True)


def recount(day: pd.Timestamp, zones: list[int]) -> np.ndarray:
    """Count one day's pickups with pandas only, sharing no code with the DuckDB pipeline."""
    cols = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID",
            "DOLocationID", "payment_type"]  # fmt: skip
    end = day + pd.Timedelta(days=1)
    df = pd.read_parquet(
        RAW / f"yellow_tripdata_{day:%Y-%m}.parquet",
        columns=cols,
        filters=[("tpep_pickup_datetime", ">=", day), ("tpep_pickup_datetime", "<", end)],
    )
    df = df[(df["payment_type"] != 6) & (df["tpep_dropoff_datetime"] >= df["tpep_pickup_datetime"])]
    df = df.drop_duplicates(cols[:5])
    df = df[df["PULocationID"].isin(zones)]
    slot = ((df["tpep_pickup_datetime"] - day) // pd.Timedelta("15min")).to_numpy()
    out = np.zeros((96, len(zones)))
    np.add.at(out, (slot, df["PULocationID"].map({z: i for i, z in enumerate(zones)})), 1)
    return out


if __name__ == "__main__":
    cfg = load_config()
    grid, lead = load_demand(), cfg["forecast"]["lead_steps"]
    ds, zones = load_dataset(lead), [int(c) for c in grid.columns]
    rng = np.random.default_rng(7)

    manifest = json.loads((RAW / "manifest.json").read_text())
    bad = []
    for n, e in manifest.items():
        with (RAW / n).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != e["sha256"]:
                bad.append(n)
        if not e["url"].startswith("https://d37ci6vzurychx.cloudfront.net/"):
            bad.append(n)
    check("raw_files_match_manifest_and_official_host", not bad, f"{len(manifest)} files")

    days = pd.DatetimeIndex(rng.choice(grid.index.normalize().unique(), 6, replace=False))
    diff = [int(np.nansum(np.abs(recount(d, zones) - grid.loc[f"{d:%Y-%m-%d}"]))) for d in days]
    check("independent_recount_of_6_random_days", sum(diff) == 0, f"differences {diff}")

    # Recompute lag features one cell at a time from the published grid.
    y, wrong = grid.to_numpy(), 0
    for i, z in zip(rng.integers(3000, len(y), 300), rng.integers(0, 66, 300), strict=True):
        o = i - lead
        want = {"prev_15": y[o, z], "prev_30": y[o - 1, z], "same_yesterday": y[i - 96, z],
                "same_last_week": y[i - 672, z], "roll_1h": np.mean(y[o - 3 : o + 1, z]),
                "week_mean_4": np.mean([y[i - 672 * k, z] for k in (1, 2, 3, 4)])}  # fmt: skip
        got = {k: ds.x[i, z, ds.names.index(k)] for k in want}
        wrong += sum(np.isfinite(w) and not np.isclose(got[k], w, rtol=1e-5)
                     for k, w in want.items())  # fmt: skip
    check("features_recomputed_cell_by_cell", wrong == 0, "300 cells x 6 features")

    ends = [(ds.ts[train_rows(ds, s, 1, None)].max(), s) for _, s, _ in [*folds(), *holdout()]]
    check("training_precedes_every_scored_window", all(a < b for a, b in ends))

    runs, specs = registry(), load_specs()
    hold = cfg["splits"]["holdout_start"][:7]
    clean = all(max(r["validation_months"]) < hold and max(r["folds"]) < hold for r in runs)
    check("no_experiment_touched_the_holdout", clean, f"{len(runs)} recorded runs")
    missing = {k for k in specs if k != "rule"} - {r["experiment"] for r in runs}
    check("every_defined_experiment_is_recorded", not missing, str(missing or ""))

    res = json.loads((REPORTS / "evaluation" / "final_results.json").read_text())
    fit_end, start = res["train_period"][1], cfg["splits"]["holdout_start"]
    check("final_model_trained_only_before_the_holdout", fit_end == start, f"fit ends {fit_end}")
    pred = pd.read_parquet(PROCESSED / "holdout_predictions.parquet").dropna(subset=["actual"])
    g = grid.loc[pred["ts"].min() : pred["ts"].max()].to_numpy().ravel()
    same = np.array_equal(pred["actual"].to_numpy(), g[~np.isnan(g)])
    check("scored_actuals_equal_the_demand_grid", same, f"{len(pred)} cells")
    for name, col in [("urbanpulse_model", "predicted"), *[(b, b) for b in res["model_vs"]]]:
        e = (pred["actual"] - pred[col]).to_numpy("float64")
        m = res["models"][name]["pooled"]
        ok = np.isclose(np.abs(e).mean(), m["mae"]) and np.isclose((e**2).mean() ** 0.5, m["rmse"])
        check(f"metrics_recomputed_{name}", bool(ok), f"MAE {np.abs(e).mean():.4f}")
    chosen = min((r for r in runs if r["lead_steps"] == lead), key=lambda r: r["pooled"]["mae"])
    accepted = {r["experiment"] for r in runs if r.get("decision") == "accept"}
    check("final_model_was_an_accepted_experiment", res["experiment"] in accepted)
    check("final_spec_matches_config", res["spec"]["groups"]
          == resolve(res["experiment"], specs)["groups"])  # fmt: skip
    print("best validation MAE:", chosen["experiment"], "| scored:", res["experiment"])

    # Headline numbers quoted in the documents must exist in the results.
    mae = f"{res['models']['urbanpulse_model']['pooled']['mae']:.2f}"
    for doc in ("README.md", "RESEARCH_REPORT.md", "MODEL_CARD.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        check(f"{doc}_quotes_holdout_mae", mae in text and "<!--" not in text, mae)
        links = re.findall(r"\]\((?!http|#)([^)]+)\)", text)
        check(
            f"{doc}_links_resolve", all((ROOT / x).exists() for x in links), f"{len(links)} links"
        )

    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
    files = [f for f in tracked.stdout.split("\0") if f]
    big = [f for f in files if (ROOT / f).exists() and (ROOT / f).stat().st_size > 2_000_000]
    raw = [f for f in files if f.startswith("data/") and f.endswith((".parquet", ".zip", ".csv"))]
    check("no_raw_or_large_files_in_git", not big and not raw, f"{len(files)} tracked files")

    out = REPORTS / "audit" / "audit.json"
    out.write_text(json.dumps(CHECKS, indent=2) + "\n")
    raise SystemExit(any(v.startswith("FAIL") for v in CHECKS.values()))
