"""Model definitions. Every model maps a feature matrix to non-negative expected counts."""

import os
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import CATEGORICAL

THREADS = int(os.environ.get("OMP_NUM_THREADS", "4"))

HGB_DEFAULTS: dict[str, Any] = {
    "loss": "poisson",
    "learning_rate": 0.1,
    "max_iter": 200,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
    # The default 10% random hold-out would mix adjacent intervals; use a fixed length instead.
    "early_stopping": False,
}
LGBM_DEFAULTS: dict[str, Any] = {
    "objective": "poisson",
    "learning_rate": 0.1,
    "n_estimators": 200,
    "num_leaves": 63,
    "min_child_samples": 100,
    "reg_lambda": 1.0,
    "verbose": -1,
    "n_jobs": THREADS,
    "deterministic": True,
    "force_row_wise": True,
}


class PerZone:
    """Independent model per zone (column 0 is the zone id), for the global-vs-local test."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.models: dict[float, HistGradientBoostingRegressor] = {}

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PerZone":
        for z in np.unique(x[:, 0]):
            m = x[:, 0] == z
            self.models[z] = HistGradientBoostingRegressor(**self.params).fit(x[m, 1:], y[m])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(len(x))
        for z in np.unique(x[:, 0]):
            m = x[:, 0] == z
            out[m] = self.models[z].predict(x[m, 1:])
        return out


class CountModel:
    """Thin wrapper keeping column names with the estimator and enforcing valid counts."""

    def __init__(self, kind: str, columns: list[str], seed: int = 42, **params: Any) -> None:
        self.kind, self.columns, self.seed, self.params = kind, columns, seed, params
        self.est = self._make()

    def _make(self) -> Any:
        cat = [self.columns.index(c) for c in CATEGORICAL if c in self.columns]
        if self.kind == "hgb":
            p = HGB_DEFAULTS | self.params
            return HistGradientBoostingRegressor(
                categorical_features=cat or None, random_state=self.seed, **p
            )
        if self.kind == "hgb_per_zone":
            return PerZone(HGB_DEFAULTS | {"random_state": self.seed} | self.params)
        if self.kind == "lgbm":
            return lgb.LGBMRegressor(random_state=self.seed, **(LGBM_DEFAULTS | self.params))
        if self.kind == "rf":
            p = {"n_estimators": 60, "min_samples_leaf": 20, "max_features": 0.4} | self.params
            return make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestRegressor(random_state=self.seed, n_jobs=THREADS, **p),
            )
        if self.kind == "poisson_glm":
            hour = [self.columns.index(c) for c in ("hour",) if c in self.columns]
            num = [i for i in range(len(self.columns)) if i not in cat + hour]
            log = FunctionTransformer(np.log1p, validate=False)
            # log1p suits counts under a log link; signed calendar terms are > -1 or == -1.
            sgn = [i for i in num if self.columns[i].endswith(("_sin", "_cos", "lon"))]
            cnt = [i for i in num if i not in sgn]
            prep = ColumnTransformer(
                [
                    ("onehot", OneHotEncoder(handle_unknown="ignore"), cat + hour),
                    ("count", make_pipeline(SimpleImputer(), log, StandardScaler()), cnt),
                    ("signed", make_pipeline(SimpleImputer(), StandardScaler()), sgn),
                ]
            )
            return make_pipeline(
                prep, PoissonRegressor(**({"alpha": 1e-4, "max_iter": 1000} | self.params))
            )
        raise ValueError(f"Unknown model kind {self.kind!r}")

    def fit(self, x: np.ndarray, y: np.ndarray) -> "CountModel":
        ok = ~np.isnan(y)
        kw: dict[str, Any] = {}
        if self.kind == "lgbm":
            kw["categorical_feature"] = [self.columns.index(c) for c in CATEGORICAL]
        self.est.fit(x[ok], y[ok], **kw)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != len(self.columns):
            raise ValueError(f"Expected (n, {len(self.columns)}) features, got {x.shape}")
        return np.maximum(self.est.predict(x), 0).astype("float32")
