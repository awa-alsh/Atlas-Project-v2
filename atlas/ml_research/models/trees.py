"""Official LightGBM, XGBoost and CatBoost regressors on one FX target.

These wrappers do not rank a cross-section and do not apply an equity calendar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atlas.ml_research.models.linear import LabelShapeError, _as_1d


def _matrix(x):
    array = np.asarray(x, dtype=float)
    if array.ndim != 2:
        raise LabelShapeError("tabular models expect a 2-d feature matrix")
    return array


class LightGBMModel:
    name = "lightgbm"
    reference = "Ke et al., LightGBM, NIPS 2017"

    def __init__(self, seed: int = 0, n_estimators: int = 30):
        self.seed = seed
        self.n_estimators = n_estimators
        self.model = None

    def fit(self, x, y):
        import lightgbm as lgb

        target = _as_1d(y)
        train = lgb.Dataset(_matrix(x), label=target)
        self.model = lgb.train(
            {
                "objective": "regression",
                "verbosity": -1,
                "seed": self.seed,
                "deterministic": True,
                "force_col_wise": True,
                "num_threads": 1,
                "num_leaves": 7,
                "learning_rate": 0.1,
            },
            train,
            num_boost_round=self.n_estimators,
        )
        return self

    def predict(self, x) -> np.ndarray:
        return np.asarray(self.model.predict(_matrix(x)), dtype=float)

    def export(self, path: Path):
        path.write_text(self.model.model_to_string(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, seed: int = 0):
        import lightgbm as lgb

        model = cls(seed=seed)
        booster = lgb.Booster(model_str=path.read_text(encoding="utf-8"))

        def _predict(x, booster=booster):
            return np.asarray(booster.predict(_matrix(x)), dtype=float)

        model.predict = _predict
        return model


class XGBoostModel:
    name = "xgboost"
    reference = "Chen and Guestrin, XGBoost, KDD 2016"

    def __init__(self, seed: int = 0, n_estimators: int = 30):
        self.seed = seed
        self.n_estimators = n_estimators
        self.model = None

    def fit(self, x, y):
        import xgboost as xgb

        dtrain = xgb.DMatrix(_matrix(x), label=_as_1d(y))
        self.model = xgb.train(
            {
                "objective": "reg:squarederror",
                "max_depth": 3,
                "eta": 0.1,
                "seed": self.seed,
                "nthread": 1,
            },
            dtrain,
            num_boost_round=self.n_estimators,
        )
        return self

    def predict(self, x) -> np.ndarray:
        import xgboost as xgb

        return np.asarray(self.model.predict(xgb.DMatrix(_matrix(x))), dtype=float)

    def export(self, path: Path):
        self.model.save_model(str(path))

    @classmethod
    def load(cls, path: Path, seed: int = 0):
        import xgboost as xgb

        model = cls(seed=seed)
        model.model = xgb.Booster()
        model.model.load_model(str(path))
        return model


class CatBoostModel:
    name = "catboost"
    reference = "Prokhorenkova et al., CatBoost, NeurIPS 2018"

    def __init__(self, seed: int = 0, iterations: int = 30):
        self.seed = seed
        self.iterations = iterations
        self.model = None

    def fit(self, x, y):
        from catboost import CatBoostRegressor

        self.model = CatBoostRegressor(
            iterations=self.iterations,
            depth=4,
            learning_rate=0.1,
            loss_function="RMSE",
            random_seed=self.seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        )
        self.model.fit(_matrix(x), _as_1d(y))
        return self

    def predict(self, x) -> np.ndarray:
        return np.asarray(self.model.predict(_matrix(x)), dtype=float)

    def export(self, path: Path):
        self.model.save_model(str(path), format="json")

    @classmethod
    def load(cls, path: Path, seed: int = 0):
        from catboost import CatBoostRegressor

        model = cls(seed=seed)
        model.model = CatBoostRegressor()
        model.model.load_model(str(path), format="json")
        return model
