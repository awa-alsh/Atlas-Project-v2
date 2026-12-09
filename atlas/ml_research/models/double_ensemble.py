"""DoubleEnsemble for a single FX target.

Adapted from the MIT-licensed Qlib implementation
(qlib/contrib/model/double_ensemble.py, Microsoft) and Zhang et al., ICDM 2020.
Qlib's DatasetH, cross-sectional index and China-equity handler are not used.
The GBM base is LightGBM. decay defaults to 0.5, matching the published Qlib
benchmark configuration; the upstream constructor default of None would raise.

Sample reweighting uses the learning-trajectory h-value. Feature selection
shuffles one column at a time and bins features by the standardized loss increase.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from atlas.ml_research.models.linear import LabelShapeError, _as_1d


class DoubleEnsemble:
    def __init__(
        self,
        num_models: int = 3,
        enable_sr: bool = True,
        enable_fs: bool = True,
        alpha1: float = 1.0,
        alpha2: float = 1.0,
        bins_sr: int = 5,
        bins_fs: int = 3,
        decay: float = 0.5,
        sample_ratios: list[float] | None = None,
        epochs: int = 20,
        seed: int = 0,
    ):
        self.num_models = num_models
        self.enable_sr = enable_sr
        self.enable_fs = enable_fs
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.bins_sr = bins_sr
        self.bins_fs = bins_fs
        self.decay = decay
        self.sample_ratios = sample_ratios or [0.8, 0.6, 0.4]
        if len(self.sample_ratios) != bins_fs:
            raise ValueError("sample_ratios length must equal bins_fs")
        self.epochs = epochs
        self.seed = seed
        self.ensemble = []
        self.sub_features: list[list[int]] = []
        self.rng = np.random.default_rng(seed)

    def fit(self, x, y, x_valid=None, y_valid=None):
        import lightgbm as lgb

        target = _as_1d(y)
        features = np.asarray(x, dtype=float)
        if features.ndim != 2:
            raise LabelShapeError("expected a 2-d feature matrix")
        if x_valid is None:
            x_valid, y_valid = features, target
        else:
            y_valid = _as_1d(y_valid)
            x_valid = np.asarray(x_valid, dtype=float)
        n_rows, n_cols = features.shape
        weights = np.ones(n_rows, dtype=float)
        cols = list(range(n_cols))
        self.ensemble = []
        self.sub_features = []
        for k in range(self.num_models):
            self.sub_features.append(list(cols))
            model = self._train(features, target, x_valid, y_valid, weights, cols, lgb)
            self.ensemble.append(model)
            if k + 1 == self.num_models:
                break
            loss_curve = self._loss_curve(model, features[:, cols], target)
            pred = self._predict_matrix(features)
            loss_values = (target - pred) ** 2
            if self.enable_sr:
                weights = self._sample_reweight(loss_curve, loss_values, k + 1)
            if self.enable_fs:
                cols = self._feature_select(features, target, loss_values)
        return self

    def _train(self, features, target, x_valid, y_valid, weights, cols, lgb):
        params = {
            "objective": "regression",
            "verbosity": -1,
            "seed": self.seed,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 1,
            "num_leaves": 7,
            "learning_rate": 0.1,
        }
        train = lgb.Dataset(features[:, cols], label=target, weight=weights)
        valid = lgb.Dataset(x_valid[:, cols], label=y_valid, reference=train)
        return lgb.train(params, train, num_boost_round=self.epochs, valid_sets=[valid], callbacks=[])

    def _loss_curve(self, model, x_used, target):
        n_rows = x_used.shape[0]
        trees = model.num_trees()
        curve = np.zeros((n_rows, trees))
        pred = np.zeros(n_rows)
        for tree in range(trees):
            pred = pred + model.predict(x_used, start_iteration=tree, num_iteration=1)
            curve[:, tree] = (target - pred) ** 2
        return curve

    def _predict_matrix(self, features) -> np.ndarray:
        pred = np.zeros(features.shape[0])
        for model, cols in zip(self.ensemble, self.sub_features):
            pred += model.predict(features[:, cols])
        return pred / max(len(self.ensemble), 1)

    def _sample_reweight(self, loss_curve, loss_values, k_th):
        curve = pd.DataFrame(loss_curve)
        curve_norm = curve.rank(axis=0, pct=True)
        loss_norm = pd.Series(-loss_values).rank(pct=True)
        part = max(int(loss_curve.shape[1] * 0.1), 1)
        l_start = curve_norm.iloc[:, :part].mean(axis=1)
        l_end = curve_norm.iloc[:, -part:].mean(axis=1)
        h2 = (l_end / l_start).rank(pct=True)
        h = self.alpha1 * loss_norm + self.alpha2 * h2
        binned = pd.cut(h, self.bins_sr)
        weights = np.zeros(len(h), dtype=float)
        frame = pd.DataFrame({"h": h, "bin": binned})
        averages = frame.groupby("bin", observed=False)["h"].mean()
        for bucket, average in averages.items():
            if pd.isna(average):
                continue
            weights[frame["bin"] == bucket] = 1.0 / ((self.decay ** k_th) * float(average) + 0.1)
        weights[weights <= 0] = 1.0
        return weights

    def _feature_select(self, features, target, loss_values):
        n_rows, n_cols = features.shape
        g = np.zeros(n_cols)
        current_cols = self.sub_features[-1]
        for index in current_cols:
            shuffled = features.copy()
            shuffled[:, index] = self.rng.permutation(shuffled[:, index])
            pred = np.zeros(n_rows)
            for model, cols in zip(self.ensemble, self.sub_features):
                pred += model.predict(shuffled[:, cols])
            pred /= len(self.ensemble)
            delta = (target - pred) ** 2 - loss_values
            g[index] = float(np.mean(delta) / (np.std(delta) + 1e-7))
        g = np.nan_to_num(g, nan=0.0)
        chosen_g = g[current_cols]
        try:
            bins = pd.cut(chosen_g, self.bins_fs)
        except ValueError:
            return list(current_cols)
        order = sorted(pd.unique(bins), key=lambda item: (pd.isna(item), -float(item.left) if not pd.isna(item) else 0), reverse=False)
        # Higher g is more important. Sort bins by their left edge descending.
        ranked = [item for item in pd.unique(bins) if not pd.isna(item)]
        ranked.sort(key=lambda item: item.left, reverse=True)
        selected = []
        for i, bucket in enumerate(ranked):
            members = [current_cols[j] for j, value in enumerate(bins) if value == bucket]
            if not members:
                continue
            ratio = self.sample_ratios[min(i, len(self.sample_ratios) - 1)]
            take = max(1, int(np.ceil(ratio * len(members))))
            take = min(take, len(members))
            pick = self.rng.choice(members, size=take, replace=False)
            selected.extend(int(v) for v in np.atleast_1d(pick))
        return selected or list(current_cols)

    def predict(self, x) -> np.ndarray:
        return self._predict_matrix(np.asarray(x, dtype=float))
