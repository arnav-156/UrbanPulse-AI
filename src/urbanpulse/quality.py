"""Data-quality audit of raw monthly files. Reports impact of every rule before it is applied."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .preprocessing import TRIP_KEY, connect, manhattan_zones, month_bounds


def audit_month(path: Path, month: str) -> tuple[dict, pd.DataFrame]:
    """Return (summary counts, per-vendor daily Manhattan rows) for one Yellow Taxi file."""
    start, end = month_bounds(month)
    zones = list(manhattan_zones())
    with connect() as con:
        con.execute(
            f"""CREATE TEMP TABLE t AS SELECT {TRIP_KEY}, payment_type, total_amount
                FROM read_parquet('{path.as_posix()}')"""
        )
        summary = con.execute(
            """
            SELECT count(*) AS n_rows,
              count(*) FILTER (tpep_pickup_datetime IS NULL
                               OR tpep_dropoff_datetime IS NULL) AS null_timestamps,
              count(*) FILTER (tpep_pickup_datetime < $s
                               OR tpep_pickup_datetime >= $e) AS outside_month,
              count(*) FILTER (tpep_dropoff_datetime < tpep_pickup_datetime) AS negative_duration,
              count(*) FILTER (tpep_dropoff_datetime = tpep_pickup_datetime) AS zero_duration,
              count(*) FILTER (tpep_dropoff_datetime = tpep_pickup_datetime
                               AND VendorID = 7) AS zero_duration_vendor7,
              count(*) FILTER (tpep_dropoff_datetime - tpep_pickup_datetime
                               > INTERVAL 3 HOUR) AS over_3h,
              count(*) FILTER (PULocationID NOT BETWEEN 1 AND 263
                               OR PULocationID IS NULL) AS unknown_zone,
              count(*) FILTER (payment_type = 6) AS voided,
              count(*) FILTER (payment_type = 0) AS flex_fare,
              count(*) FILTER (total_amount < 0) AS negative_total
            FROM t""",
            {"s": start, "e": end},
        ).df()
        dup = con.execute(
            f"""SELECT coalesce(sum(n - 1), 0)::BIGINT AS duplicate_rows,
                  count(*) FILTER (n > 1 AND lo < 0 AND hi > 0) AS reversal_pairs
                FROM (SELECT count(*) AS n, min(total_amount) AS lo, max(total_amount) AS hi
                      FROM t GROUP BY {TRIP_KEY})"""
        ).df()
        daily = con.execute(
            """SELECT tpep_pickup_datetime::DATE AS d, VendorID AS vendor, count(*) AS n
               FROM t WHERE tpep_pickup_datetime >= $s AND tpep_pickup_datetime < $e
                 AND list_contains($z, PULocationID) GROUP BY ALL ORDER BY ALL""",
            {"s": start, "e": end, "z": zones},
        ).df()
    row = {"month": month, **summary.iloc[0].to_dict(), **dup.iloc[0].to_dict()}
    row["columns"] = len(pq.ParquetFile(path).schema_arrow)
    return row, daily


def completeness(grid: pd.DataFrame) -> dict:
    """Check that zeros in ``grid`` are demand, not missing reports."""
    total = grid.sum(axis=1, min_count=1).dropna()
    daily = total.resample("D").mean()
    # Same-weekday running median: a partially reported day stands out from its neighbours.
    typical = daily.groupby(daily.index.day_of_week).transform(
        lambda s: s.rolling(5, center=True, min_periods=3).median()
    )
    ratio = daily / typical
    return {
        "days": len(daily),
        "expected_days": (grid.index[-1].normalize() - grid.index[0].normalize()).days + 1,
        "citywide_zero_intervals": [str(t) for t in total.index[total == 0]],
        "low_days": {str(d.date()): round(r, 3) for d, r in ratio[ratio < 0.6].items()},
        "excluded_dst_intervals": [str(t) for t in grid.index[grid.isna().all(axis=1)]],
    }
