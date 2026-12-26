import numpy as np
import pandas as pd
import pytest

from urbanpulse.evaluation import metrics, paired_bootstrap, segments


def test_metrics_by_hand():
    m = metrics(np.array([0.0, 2, 4, np.nan]), np.array([1.0, 2, 1, 99]))
    assert m["mae"] == pytest.approx(4 / 3) and m["n"] == 3
    assert m["wape"] == pytest.approx(4 / 6) and m["bias"] == pytest.approx(-2 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(10 / 3))


def test_wape_undefined_without_demand_and_deviance_finite_for_zero_forecast():
    assert np.isnan(metrics(np.zeros(3), np.ones(3))["wape"])
    assert np.isfinite(metrics(np.ones(3), np.zeros(3))["poisson_deviance"])


def test_nan_prediction_is_an_error():
    with pytest.raises(ValueError, match="NaN"):
        metrics(np.ones(2), np.array([1, np.nan]))


def test_segments_partition_the_data():
    ts = pd.date_range("2026-04-03", periods=96 * 3, freq="15min")
    y = np.random.default_rng(0).poisson(5, (len(ts), 2)).astype(float)
    s = segments(ts, y, y + 1, peak=9, low=2)
    assert s["weekday"]["n"] + s["weekend"]["n"] == y.size
    assert s["peak"]["n"] + s["low"]["n"] + s["mid"]["n"] == y.size


def test_bootstrap_requires_identical_windows():
    a = pd.Series([1.0, 2, 3], pd.date_range("2026-04-01", periods=3))
    r = paired_bootstrap(a, a * 0.9)
    assert r["rel_change"] == pytest.approx(-0.1) and r["ci_high"] < 0
    with pytest.raises(ValueError, match="different windows"):
        paired_bootstrap(a, a.shift(1, freq="D"))
