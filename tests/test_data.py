import numpy as np
import pandas as pd
import pytest

from urbanpulse.preprocessing import aggregate_yellow, dst_affected, to_grid
from urbanpulse.quality import completeness


@pytest.fixture
def trips(tmp_path):
    cols = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID",
            "DOLocationID", "payment_type", "total_amount"]  # fmt: skip
    rows = [
        (2, "2026-04-01 10:00:00", "2026-04-01 10:09:00", 4, 12, 1, 15.0),
        (2, "2026-04-01 10:14:59", "2026-04-01 10:30:00", 4, 12, 2, 20.0),
        (2, "2026-04-01 10:14:59", "2026-04-01 10:30:00", 4, 12, 2, -20.0),  # reversal row
        (2, "2026-04-01 10:15:00", "2026-04-01 10:20:00", 4, 12, 1, 9.0),  # next interval
        (7, "2026-04-01 10:01:00", "2026-04-01 10:01:00", 4, 12, 1, 9.0),  # vendor 7: kept
        (2, "2026-04-01 10:02:00", "2026-04-01 09:00:00", 4, 12, 1, 9.0),  # negative duration
        (2, "2026-04-01 10:03:00", "2026-04-01 10:08:00", 4, 12, 6, 9.0),  # voided
        (2, "2026-03-31 23:59:00", "2026-04-01 00:08:00", 4, 12, 1, 9.0),  # other month
        (2, "2026-04-01 10:03:00", "2026-04-01 10:08:00", 264, 12, 1, 9.0),  # unknown zone
    ]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[1:3]:
        df[c] = pd.to_datetime(df[c])
    path = tmp_path / "t.parquet"
    df.to_parquet(path)
    return path


def test_aggregation_rules(trips):
    got = aggregate_yellow(trips, "2026-04", [4, 12])
    got = {(str(t)[11:16], z): n for t, z, n in got.itertuples(index=False)}
    assert got == {("10:00", 4): 3, ("10:15", 4): 1}


def test_grid_is_complete_and_zero_filled(trips):
    counts = aggregate_yellow(trips, "2026-04", [4, 12])
    g = to_grid(counts, pd.Timestamp("2026-04-01"), pd.Timestamp("2026-04-03"), [4, 12])
    assert g.shape == (192, 2) and g.index.is_unique and not g.isna().any().any()
    assert g.loc["2026-04-01 10:00", "4"] == 3 and g["12"].sum() == 0


def test_grid_rejects_duplicates_and_out_of_range():
    s, e = pd.Timestamp("2026-04-01"), pd.Timestamp("2026-04-02")
    row = pd.DataFrame({"ts": [s, s], "zone": [4, 4], "n": [1, 2]})
    with pytest.raises(ValueError, match="Duplicate"):
        to_grid(row, s, e, [4])
    with pytest.raises(ValueError, match="outside"):
        to_grid(row.iloc[:1].assign(ts=e), s, e, [4])


def test_dst_hours_are_unknown_not_zero():
    for day, hour in [("2026-03-08", 2), ("2025-11-02", 1)]:
        ts = pd.date_range(day, periods=96, freq="15min")
        assert set(ts[dst_affected(ts)].hour) == {hour} and dst_affected(ts).sum() == 4
    empty = pd.DataFrame({"ts": pd.to_datetime([]), "zone": [], "n": []})
    g = to_grid(empty, pd.Timestamp("2026-03-08"), pd.Timestamp("2026-03-09"), [4])
    assert g["4"].isna().sum() == 4


def test_completeness_flags_missing_reports():
    ts = pd.date_range("2026-04-01", periods=96 * 35, freq="15min")
    g = pd.DataFrame(np.full((len(ts), 2), 10.0), ts, ["4", "12"])
    assert completeness(g)["low_days"] == {}
    g.loc["2026-04-15 06:00":"2026-04-15 23:59"] = 0
    r = completeness(g)
    assert list(r["low_days"]) == ["2026-04-15"] and len(r["citywide_zero_intervals"]) == 72
