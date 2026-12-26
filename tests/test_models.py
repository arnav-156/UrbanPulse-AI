import numpy as np
import pandas as pd
import pytest

from urbanpulse.features import BASE, WEEK, build_features, select
from urbanpulse.forecast import HISTORY, Bundle, load_bundle, predict_at, save_bundle
from urbanpulse.intervals import ConformalIntervals, coverage
from urbanpulse.models import CountModel

COLS = select([*BASE, "seasonal"])


@pytest.fixture(scope="module")
def world():
    from urbanpulse.geo import ZoneGeo

    adj = np.array([[0, 1, 0], [0.5, 0, 0.5], [0, 1, 0]], "float32")
    d = np.abs(np.arange(3)[:, None] - np.arange(3)[None]).astype("float32")
    flat = np.ones(3, "float32")
    geo = ZoneGeo([4, 12, 13], flat * 40.7, flat * -74, flat, adj, d)
    ts = pd.date_range("2026-04-01", periods=6 * WEEK, freq="15min", name="ts")
    lam = np.exp(1 + np.sin(np.arange(len(ts)) / 96 * 2 * np.pi))[:, None] * [0.05, 1, 6]
    y = np.random.default_rng(0).poisson(lam).astype("float32")
    demand = pd.DataFrame(y, ts, ["4", "12", "13"])
    x, names = build_features(demand, geo, 2)
    x = x[..., [names.index(c) for c in COLS]]
    return geo, demand, x, y


@pytest.fixture(scope="module", params=["hgb", "lgbm", "poisson_glm"])
def fitted(request, world):
    _, _, x, y = world
    small = {"hgb": {"max_iter": 20}, "lgbm": {"n_estimators": 20}, "poisson_glm": {}}
    cut = 5 * WEEK
    m = CountModel(request.param, COLS, **small[request.param])
    return m.fit(x[:cut:5].reshape(-1, len(COLS)), y[:cut:5].ravel())


def test_forecasts_are_valid_counts_even_with_missing_history(fitted, world):
    x = world[2]
    p = fitted.predict(x[0])  # first row: every lag is NaN
    assert p.shape == (3,) and np.isfinite(p).all() and (p >= 0).all()
    with pytest.raises(ValueError, match="features"):
        fitted.predict(x[0][:, :-1])


def test_model_learns_and_is_reproducible(fitted, world):
    _, _, x, y = world
    test = slice(5 * WEEK, None)
    p = fitted.predict(x[test].reshape(-1, len(COLS)))
    truth = y[test].ravel()
    assert np.abs(p - truth).mean() < 0.6 * np.abs(truth - truth.mean()).mean()
    again = CountModel(fitted.kind, COLS, **fitted.params)
    cut = 5 * WEEK
    again.fit(x[:cut:5].reshape(-1, len(COLS)), y[:cut:5].ravel())
    np.testing.assert_allclose(p, again.predict(x[test].reshape(-1, len(COLS))), rtol=1e-6)


def test_serving_matches_batch_survives_disk_and_ignores_future(world, tmp_path):
    geo, demand, x, y = world
    cut = 5 * WEEK
    m = CountModel("hgb", COLS, max_iter=20)
    m.fit(x[:cut:5].reshape(-1, len(COLS)), y[:cut:5].ravel())
    ci = ConformalIntervals(0.8, np.full(8, -1.3), np.full(8, 1.3))
    save_bundle(Bundle(m, ci, 2, {}), tmp_path / "m.joblib")
    b = load_bundle(tmp_path / "m.joblib")
    i = HISTORY + 500
    origin = demand.index[i] - pd.Timedelta("15min")
    f = predict_at(b, demand, geo, origin)
    assert (f["target_start"] == demand.index[i]).all()
    assert (f["target_start"] - f["origin"] == pd.Timedelta("15min")).all()
    np.testing.assert_allclose(f["predicted"], m.predict(x[i]), rtol=1e-5)
    future = demand.copy()
    future.loc[origin:] = 1e6
    pd.testing.assert_frame_equal(f, predict_at(b, future, geo, origin))
    assert ((f["lower"] <= f["upper"]) & (f["lower"] >= 0)).all()
    # Past the end of the data is allowed for exactly one origin.
    end = demand.index[-1] + pd.Timedelta("15min")
    assert predict_at(b, demand, geo, end)["predicted"].notna().all()
    for bad in (end + pd.Timedelta("15min"), demand.index[3], origin + pd.Timedelta("7min")):
        with pytest.raises(ValueError):
            predict_at(b, demand, geo, bad)
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "none.joblib")


def test_intervals_cover_at_the_nominal_rate_on_exchangeable_data():
    rng = np.random.default_rng(0)
    p = np.exp(rng.uniform(-2, 5, 60000))
    y = rng.negative_binomial(5, 5 / (5 + p)).astype(float)  # overdispersed
    ci = ConformalIntervals.fit(y[:30000], p[:30000], 0.8)
    c = coverage(y[30000:], *ci.predict(p[30000:]))["coverage"]
    assert 0.79 <= c <= 0.86  # integer counts can only over-cover
