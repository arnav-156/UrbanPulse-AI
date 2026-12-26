"""Raw files -> quality audit, demand grid, zone GeoJSON, weather grid and feature cache."""

import json

import pandas as pd

from urbanpulse.config import PROCESSED, RAW, REPORTS, load_config, month_range
from urbanpulse.dataset import build_feature_cache
from urbanpulse.external import RAW_CSV, download_weather, weather_grid
from urbanpulse.geo import write_geojson
from urbanpulse.preprocessing import build_grids
from urbanpulse.quality import audit_month, completeness

if __name__ == "__main__":
    cfg = load_config()
    write_geojson()
    grid, _ = build_grids()
    print("grid", grid.shape, flush=True)

    out = REPORTS / "evaluation"
    rows = []
    for month in month_range(cfg["data"]["yellow_start"], cfg["data"]["yellow_end"]):
        cache = PROCESSED / f"audit_{month}.json"
        if not cache.exists():
            row, daily = audit_month(RAW / f"yellow_tripdata_{month}.parquet", month)
            # Vendors must report on every day of the month, otherwise zeros are not demand.
            row["vendor_days"] = {
                str(v): int(n) for v, n in daily.groupby("vendor")["d"].nunique().items()
            }
            cache.write_text(json.dumps(row, default=int))
        rows.append(json.loads(cache.read_text()))
        print("audited", month, flush=True)
    report = {"months": rows, "completeness": completeness(grid)}
    (out / "data_quality.json").write_text(json.dumps(report, indent=2) + "\n")

    download_weather(grid.index[0], grid.index[-1] + pd.Timedelta(days=2))
    weather_grid(RAW_CSV.read_bytes(), pd.DatetimeIndex(grid.index)).to_parquet(
        PROCESSED / "weather.parquet"
    )
    for lead in (cfg["forecast"]["lead_steps"], 1):
        print("features", build_feature_cache(lead), flush=True)
