"""Usage: python scripts/run_experiments.py [--lead N] baselines E00 E01 ..."""

import argparse
import json

from urbanpulse.config import EXPERIMENTS, load_config
from urbanpulse.dataset import load_dataset
from urbanpulse.experiments import run, run_baselines

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--lead", type=int, default=load_config()["forecast"]["lead_steps"])
    a = ap.parse_args()
    ds = load_dataset(a.lead)
    for name in a.names:
        if name == "baselines":
            res = run_baselines(ds, a.lead)
            path = EXPERIMENTS / f"baselines_lead{a.lead}.json"
            path.write_text(json.dumps(res, indent=2) + "\n")
            for k, v in res.items():
                print(k, {m: round(x, 3) for m, x in v["pooled"].items()}, flush=True)
        else:
            run(name, ds, a.lead)
