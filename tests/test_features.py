import numpy as np
import pandas as pd
import pytest

from urbanpulse.baselines import baselines
from urbanpulse.features import DAY, GROUPS, WEEK, build_features, shift

LEAD = 2


def _weather(index):
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.random((len(index), 4)), index, GROUPS["weather"])


@pytest.mark.parametrize("lead", [1, 2, 4])
def test_no_feature_or_baseline_reads_past_the_origin(demand, geo, lead):
    """Corrupt every input after the last observed interval; the row must not move."""
    i = len(demand) - 50
    aux = {"dropoffs": demand * 2, "weather": _weather(demand.index)}
    full, names = build_features(demand, geo, lead, **aux)
    base = baselines(demand, lead, demand.index[WEEK])

    def corrupt(df):
        df = df.copy()
        df.iloc[i - lead + 1 :] = 1e6
        return df

    aux = {k: corrupt(v) for k, v in aux.items()}
    broken, _ = build_features(corrupt(demand), geo, lead, **aux)
    np.testing.assert_array_equal(full[: i + 1], broken[: i + 1])
    for name, pred in baselines(corrupt(demand), lead, demand.index[WEEK]).items():
        np.testing.assert_array_equal(base[name][i], pred[i], err_msg=name)
    # The check has teeth: the next row does see the corrupted interval.
    assert (full[i + 1] != broken[i + 1]).any()
    assert set(names) == {n for g in GROUPS.values() for n in g}


def test_lags_and_windows(demand, geo):
    x, names = build_features(demand, geo, LEAD)
    y, i = demand.to_numpy(), 4 * WEEK + 137
    row = {n: x[i, :, j] for j, n in enumerate(names)}
    np.testing.assert_array_equal(row["prev_15"], y[i - 2])
    np.testing.assert_array_equal(row["prev_30"], y[i - 3])
    np.testing.assert_allclose(row["roll_1h"], y[i - 5 : i - 1].mean(0), rtol=1e-6)
    np.testing.assert_allclose(row["roll_2h"], y[i - 9 : i - 1].mean(0), rtol=1e-6)
    np.testing.assert_array_equal(row["same_yesterday"], y[i - 96])
    np.testing.assert_array_equal(row["same_last_week"], y[i - 672])
    np.testing.assert_allclose(row["yesterday_1h"], y[i - 98 : i - 93].mean(0), rtol=1e-6)
    np.testing.assert_allclose(
        row["week_mean_4"], y[[i - 672 * k for k in (1, 2, 3, 4)]].mean(0), rtol=1e-6
    )
    assert row["adjacent_prev_15"][1] == pytest.approx(y[i - 2, [0, 2]].mean())
    assert np.isnan(row["adjacent_prev_15"][3])  # island zone: unknown, not zero
    np.testing.assert_allclose(row["city_prev_15"], y[i - 2].mean(), rtol=1e-6)


def test_yesterday_and_last_week_share_wall_clock(demand):
    ts = demand.index
    assert ts[1000 - DAY] == ts[1000] - pd.Timedelta(days=1)
    assert ts[1000 - WEEK] == ts[1000] - pd.Timedelta(days=7)


def test_inference_on_short_history_matches_training_features(demand, geo):
    """Serving builds features from recent history only; they must equal the batch ones."""
    x, _ = build_features(demand, geo, LEAD)
    tail, _ = build_features(demand.iloc[-(4 * WEEK + 20) :], geo, LEAD)
    np.testing.assert_allclose(x[-1], tail[-1], rtol=1e-5)


def test_missing_history_is_nan_not_zero(demand, geo):
    x, names = build_features(demand, geo, LEAD)
    assert np.isnan(x[0, :, names.index("prev_15")]).all()


def test_invalid_inputs_rejected(demand, geo):
    with pytest.raises(ValueError, match="lead"):
        build_features(demand, geo, 0)
    with pytest.raises(ValueError, match="gap-free"):
        build_features(demand.drop(demand.index[5]), geo, LEAD)
    with pytest.raises(ValueError, match="order"):
        build_features(demand[demand.columns[::-1]], geo, LEAD)
    with pytest.raises(ValueError, match="future"):
        shift(demand.to_numpy(), -1)
