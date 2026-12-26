import numpy as np
import pandas as pd
import pytest

from urbanpulse import experiments as ex
from urbanpulse.dataset import Dataset
from urbanpulse.features import GROUPS, select


@pytest.fixture
def ds():
    ts = pd.date_range("2025-08-01", "2026-11-01", freq="15min", inclusive="left")
    y = pd.DataFrame(np.ones((len(ts), 1), "float32"), ts, ["4"])
    return Dataset(np.zeros((len(ts), 1, 1), "float32"), ["zone"], y)


def test_training_always_ends_before_the_scored_window(ds):
    for _, start, end in [*ex.folds(), *ex.holdout()]:
        rows = ex.train_rows(ds, start, 1, None)
        assert ds.ts[rows].max() < start < end
        assert not (rows & ds.mask(start, end)).any()


def test_validation_and_holdout_never_overlap(ds):
    val = np.logical_or.reduce([ds.mask(s, e) for _, s, e in ex.folds()])
    hold = np.logical_or.reduce([ds.mask(s, e) for _, s, e in ex.holdout()])
    assert not (val & hold).any() and hold.sum() == 61 * 96


def test_overlapping_validation_month_is_refused(monkeypatch):
    cfg = ex.load_config()
    cfg["splits"]["validation_months"] = ["2026-09"]
    monkeypatch.setattr(ex, "load_config", lambda: cfg)
    with pytest.raises(ValueError, match="holdout"):
        ex.folds()


def test_stride_covers_every_time_of_week_or_is_refused(ds):
    rows = ex.train_rows(ds, pd.Timestamp("2026-01-01"), 11, None)
    ts = ds.ts[rows]
    assert len(set(zip(ts.day_of_week, ts.time, strict=True))) == 672
    with pytest.raises(ValueError, match="skip"):
        ex.train_rows(ds, pd.Timestamp("2026-01-01"), 6, None)


def test_decision_rule():
    rule = ex.load_specs()["rule"]
    good = {"rel_change": -0.01, "ci_high": -0.005, "folds_improved": 5, "deviance_change": -0.01}
    assert ex.decide(good, rule, False) == "accept"
    for bad in ({"rel_change": -0.002}, {"ci_high": 0.001}, {"folds_improved": 3},
                {"deviance_change": 0.01}):  # fmt: skip
        assert ex.decide(good | bad, rule, False) == "reject"
    assert ex.decide(good | {"rel_change": 0.002}, rule, True) == "accept"
    assert ex.decide(good | {"rel_change": 0.003}, rule, True) == "reject"


def test_every_experiment_resolves_to_known_features():
    specs = ex.load_specs()
    known = {f for g in GROUPS.values() for f in g}
    for name in specs:
        if name != "rule":
            s = ex.resolve(name, specs)
            assert set(s["drop"]) <= known and select(s["groups"], s["drop"])
