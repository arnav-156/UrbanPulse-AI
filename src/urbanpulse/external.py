"""Hourly Central Park (KNYC) weather observations from the Iowa Environmental Mesonet."""

import io
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .config import RAW

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
RAW_CSV = RAW / "weather_knyc.csv"


def download_weather(start: pd.Timestamp, end: pd.Timestamp) -> None:
    if RAW_CSV.exists():
        return
    query = [
        ("station", "NYC"), ("data", "tmpf"), ("data", "p01i"), ("data", "sknt"),
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year), ("month2", end.month), ("day2", end.day),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"),
        ("missing", "M"), ("trace", "0.0001"), ("report_type", 3),
    ]  # fmt: skip
    with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(query)}", timeout=120) as r:
        body = r.read()
    if not body.startswith(b"station,valid"):
        raise OSError(f"Unexpected weather response: {body[:200]!r}")
    RAW_CSV.write_bytes(body)


def weather_grid(csv: bytes | str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Latest report issued by the end of each interval, on the naive New York clock."""
    text = csv.decode() if isinstance(csv, bytes) else csv
    w = pd.read_csv(io.StringIO(text), na_values="M", parse_dates=["valid"])
    w = w.drop_duplicates("valid").sort_values("valid")
    w["valid"] = w["valid"].dt.tz_localize("UTC")
    w = w.rename(columns={"tmpf": "temp_f", "p01i": "precip_in", "sknt": "wind_kt"})
    w["precip_3h"] = w["precip_in"].rolling(3, min_periods=1).sum()
    ends = (index + pd.Timedelta("15min")).tz_localize(
        "America/New_York", ambiguous=np.ones(len(index), bool), nonexistent="shift_forward"
    )
    left = pd.DataFrame({"end": ends.tz_convert("UTC").as_unit("ns")})
    left["order"] = range(len(left))
    w["valid"] = w["valid"].dt.as_unit("ns")
    # A report older than three hours is stale: leave the value missing.
    merged = pd.merge_asof(
        left.sort_values("end"), w, left_on="end", right_on="valid", tolerance=pd.Timedelta("3h")
    ).sort_values("order")
    cols = ["temp_f", "precip_in", "precip_3h", "wind_kt"]
    return pd.DataFrame(merged[cols].to_numpy("float32"), index=index, columns=cols)
