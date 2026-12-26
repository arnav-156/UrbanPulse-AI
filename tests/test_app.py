"""End-to-end checks on real artefacts. Skipped when the pipeline has not been run."""

import json

import numpy as np
import pandas as pd
import pytest

from urbanpulse.config import PROCESSED, REPORTS, ROOT, load_config
from urbanpulse.geo import GEOJSON
from urbanpulse.visualization import DIVERGING, MODES, SEQUENTIAL, colour_scale, demand_map

RESULTS = REPORTS / "evaluation" / "final_results.json"
PREDICTIONS = PROCESSED / "holdout_predictions.parquet"
needs_run = pytest.mark.skipif(not PREDICTIONS.exists(), reason="pipeline artefacts missing")


def frame(actual):
    return pd.DataFrame(
        {"zone": [4, 12], "name": ["A", "B"], "lat": [40.7, 40.8], "lon": [-74.0, -73.9],
         "predicted": [3.0, 40.0], "actual": actual}
    )  # fmt: skip


def test_colour_scale_ends_and_missing():
    c = colour_scale(np.array([0, 10, np.nan]), 0, 10, SEQUENTIAL)
    assert c[0] == [14, 61, 126] and c[1] == [204, 227, 253] and c[2] == [90, 90, 90]
    assert colour_scale(np.array([0.0]), -5, 5, DIVERGING)[0] == [56, 56, 56]


@pytest.mark.parametrize("mode", MODES)
def test_map_has_a_bar_per_zone_and_marks_unobserved_values(mode):
    geo = {"type": "FeatureCollection", "features": []}
    deck = json.loads(demand_map(frame([np.nan, 38.0]), geo, mode, 120).to_json())
    bars = [x for x in deck["layers"] if x["@@type"] == "ColumnLayer"]
    assert len(bars) == (2 if "beside" in mode else 1)
    assert all(len(b["data"]) == 2 for b in bars)
    assert bars[0]["data"][0]["actual_label"] == "not observed"
    with pytest.raises(ValueError):
        demand_map(frame([1, 2]), geo, "bogus", 120)


@needs_run
def test_zone_shapes_cover_every_forecast_zone():
    ids = {f["properties"]["LocationID"] for f in json.loads(GEOJSON.read_text())["features"]}
    assert ids == set(pd.read_parquet(PREDICTIONS, columns=["zone"])["zone"]) and len(ids) == 66


@needs_run
def test_stored_metrics_match_stored_predictions():
    p = pd.read_parquet(PREDICTIONS).dropna(subset=["actual"])
    r = json.loads(RESULTS.read_text())
    s = load_config()["splits"]
    assert p["ts"].min() == pd.Timestamp(s["holdout_start"])
    assert p["ts"].max() < pd.Timestamp(s["holdout_end"])
    assert not p.duplicated(["ts", "zone"]).any()
    for name, col in [("urbanpulse_model", "predicted"), ("previous_interval",) * 2]:
        mae = (p["actual"] - p[col]).abs().mean()
        assert mae == pytest.approx(r["models"][name]["pooled"]["mae"], rel=1e-5)


@needs_run
def test_live_serving_reproduces_offline_predictions():
    from urbanpulse.forecast import load_bundle, predict_at
    from urbanpulse.geo import load_geo
    from urbanpulse.preprocessing import DROPOFFS, load_demand

    b, p = load_bundle(), pd.read_parquet(PREDICTIONS)
    wx = pd.read_parquet(PROCESSED / "weather.parquet")
    for t in ("2026-09-07 08:15", "2026-10-15 18:00", "2026-10-31 23:45"):
        t = pd.Timestamp(t)
        origin = t - (b.lead - 1) * pd.Timedelta("15min")
        f = predict_at(b, load_demand(), load_geo(), origin, pd.read_parquet(DROPOFFS), wx)
        assert (f["target_start"] == t).all()
        np.testing.assert_allclose(f["predicted"], p.loc[p["ts"] == t, "predicted"], rtol=1e-4)


@needs_run
@pytest.mark.parametrize(
    ("page", "banner"),
    [
        ("Overview", "Offline predictions"),
        ("Live-style forecast", "Simulated forecast"),
        ("Historical analysis", "Observed pickups only"),
        ("Model evaluation", "frozen holdout"),
        ("Experiment comparison", "Development experiments"),
    ],
)
def test_every_dashboard_page_renders_with_its_data_status(page, banner):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120).run()
    app = app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception
    text = " ".join(m.value for m in [*app.info, *app.warning])
    assert banner in text
