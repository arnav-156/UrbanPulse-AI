"""Aggregate HVFHV pickups per company from the remote Parquet files, columns on demand.

Only pickup time, zone and licence number are read (HTTP range requests), so the ~500 MB
monthly files are never stored. Output: data/processed/hvfhv_counts_<month>.parquet
"""

import json
import sys
import time
from datetime import UTC, datetime

import duckdb

from urbanpulse.config import PROCESSED, load_config
from urbanpulse.preprocessing import connect, manhattan_zones, month_bounds

# TLC HVFHV data dictionary, 18 March 2025.
COMPANIES = {"HV0002": "Juno", "HV0003": "Uber", "HV0004": "Via", "HV0005": "Lyft"}


def fetch(month: str) -> None:
    out = PROCESSED / f"hvfhv_counts_{month}.parquet"
    if out.exists():
        return
    url = f"{load_config()['data']['base_url']}/trip-data/fhvhv_tripdata_{month}.parquet"
    start, end = month_bounds(month)
    with connect() as con:
        con.execute("INSTALL httpfs; LOAD httpfs; SET http_timeout=120; SET http_retries=8")
        t = time.time()
        df = con.execute(
            """SELECT time_bucket(INTERVAL 15 MINUTE, pickup_datetime) AS ts,
                      PULocationID AS zone, hvfhs_license_num AS license, count(*) AS n
               FROM read_parquet(?)
               WHERE pickup_datetime >= ? AND pickup_datetime < ?
                 AND list_contains(?, PULocationID)
               GROUP BY ALL ORDER BY ALL""",
            [url, start, end, list(manhattan_zones())],
        ).df()
    df.to_parquet(out, index=False)
    totals = {COMPANIES.get(k, k): int(v) for k, v in df.groupby("license")["n"].sum().items()}
    meta = {
        "url": url,
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "manhattan_pickups": totals,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(month, totals, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["2026-06", "2026-07", "2026-08"]:
        for attempt in range(6):
            try:
                fetch(m)
                break
            except duckdb.Error as e:
                print(f"{m} attempt {attempt + 1}: {str(e)[:200]}", flush=True)
                time.sleep(10)
        else:
            raise SystemExit(f"Could not read {m}")
