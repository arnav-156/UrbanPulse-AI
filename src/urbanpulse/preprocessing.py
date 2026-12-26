"""Trip records -> audited, complete zone x 15-minute demand grid.

Counting rules (evidence in DATA_CARD.md):
* One pickup per (vendor, pickup, dropoff, PU zone, DO zone). TLC files carry reversed
  charges as a second row with negative amounts; counting rows would double-count them.
* Zero-duration trips are kept: vendor 7 reports dropoff == pickup for every trip.
* Dropped: voided trips (payment_type 6), dropoff before pickup, pickups outside the
  file's own month, zones outside road-accessible Manhattan.
"""

import csv
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import PROCESSED, RAW, load_config, month_range

FREQ = "15min"
STEPS_PER_DAY = 96
# Governors / Ellis / Liberty Islands: no road access, structurally zero taxi pickups.
ISLANDS = {103, 104, 105}
DEMAND = PROCESSED / "yellow_demand.parquet"
DROPOFFS = PROCESSED / "yellow_dropoffs.parquet"

TRIP_KEY = "VendorID, tpep_pickup_datetime, tpep_dropoff_datetime, PULocationID, DOLocationID"


def manhattan_zones(lookup: Path = RAW / "taxi_zone_lookup.csv") -> dict[int, str]:
    """LocationID -> name for the forecastable Manhattan zones, sorted by id."""
    with lookup.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["Borough"] == "Manhattan"]
    return {
        int(r["LocationID"]): r["Zone"]
        for r in sorted(rows, key=lambda r: int(r["LocationID"]))
        if int(r["LocationID"]) not in ISLANDS
    }


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads=3; SET memory_limit='1500MB'")
    return con


def month_bounds(month: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(f"{month}-01")
    return start, start + pd.offsets.MonthBegin(1)


def aggregate_yellow(path: Path, month: str, zones: list[int]) -> pd.DataFrame:
    """Long (ts, zone, n) counts of distinct valid trips. Absent pairs are not emitted."""
    start, end = month_bounds(month)
    with connect() as con:
        return con.execute(
            f"""
            SELECT time_bucket(INTERVAL 15 MINUTE, tpep_pickup_datetime) AS ts,
                   PULocationID AS zone, count(*) AS n
            FROM (SELECT DISTINCT {TRIP_KEY} FROM read_parquet(?)
                  WHERE tpep_pickup_datetime >= ? AND tpep_pickup_datetime < ?
                    AND tpep_dropoff_datetime >= tpep_pickup_datetime
                    AND payment_type IS DISTINCT FROM 6
                    AND list_contains(?, PULocationID))
            GROUP BY ALL ORDER BY ALL""",
            [str(path), start, end, zones],
        ).df()


def aggregate_dropoffs(path: Path, zones: list[int]) -> pd.DataFrame:
    """Long (ts, zone, n) counts of trips that *ended* in each interval.

    Vendor 7 is excluded because it does not report real drop-off times.
    """
    with connect() as con:
        return con.execute(
            f"""
            SELECT time_bucket(INTERVAL 15 MINUTE, tpep_dropoff_datetime) AS ts,
                   DOLocationID AS zone, count(*) AS n
            FROM (SELECT DISTINCT {TRIP_KEY} FROM read_parquet(?)
                  WHERE tpep_dropoff_datetime > tpep_pickup_datetime
                    AND payment_type IS DISTINCT FROM 6 AND VendorID <> 7
                    AND list_contains(?, DOLocationID))
            GROUP BY ALL ORDER BY ALL""",
            [str(path), zones],
        ).df()


def dst_affected(index: pd.DatetimeIndex) -> np.ndarray:
    """True where a naive New York wall-clock time does not exist or occurs twice."""
    local = index.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    return np.asarray(local.isna())


def to_grid(
    counts: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, zones: list[int]
) -> pd.DataFrame:
    """Complete ts x zone grid. Unobserved pairs become 0, DST-affected hours NaN.

    Only call this for periods whose reporting completeness has been checked
    (see ``quality.completeness``); otherwise missing data would masquerade as zero demand.
    """
    index = pd.date_range(start, end, freq=FREQ, inclusive="left", name="ts")
    if counts.duplicated(["ts", "zone"]).any():
        raise ValueError("Duplicate zone-time observations")
    grid = counts.pivot(index="ts", columns="zone", values="n")
    if not grid.index.isin(index).all():
        raise ValueError("Counts fall outside the declared period")
    grid = grid.reindex(index=index, columns=zones).fillna(0).astype("float32")
    grid[dst_affected(index)] = np.nan
    grid.columns = [str(z) for z in zones]
    return grid


def build_grids() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate every configured month (cached per month) into pickup and drop-off grids."""
    cfg = load_config()["data"]
    zones = list(manhattan_zones())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    parts, drops = [], []
    for month in month_range(cfg["yellow_start"], cfg["yellow_end"]):
        raw = RAW / f"yellow_tripdata_{month}.parquet"
        cache = PROCESSED / f"yellow_counts_{month}.parquet"
        if not cache.exists():
            aggregate_yellow(raw, month, zones).to_parquet(cache, index=False)
        parts.append(pd.read_parquet(cache))
        cache = PROCESSED / f"yellow_dropoffs_{month}.parquet"
        if not cache.exists():
            aggregate_dropoffs(raw, zones).to_parquet(cache, index=False)
        drops.append(pd.read_parquet(cache))
    start, end = month_bounds(cfg["yellow_start"])[0], month_bounds(cfg["yellow_end"])[1]
    grid = to_grid(pd.concat(parts), start, end, zones)
    grid.to_parquet(DEMAND)
    # A trip can end in the month after its pickup, so sum across files before gridding.
    d = pd.concat(drops).groupby(["ts", "zone"], as_index=False)["n"].sum()
    dgrid = to_grid(d[(d["ts"] >= start) & (d["ts"] < end)], start, end, zones)
    dgrid.to_parquet(DROPOFFS)
    return grid, dgrid


def load_demand() -> pd.DataFrame:
    return pd.read_parquet(DEMAND)
