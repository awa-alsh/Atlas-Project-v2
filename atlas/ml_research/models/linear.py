"""Ridge and L2 logistic regression. Closed form / IRLS, single target."""

from __future__ import annotations

import json

import numpy as np


class LabelShapeError(ValueError):
    pass


def _as_1d(y) -> np.ndarray:
    array = np.asarray(y, dtype=float)
    if array.ndim != 1:
        raise LabelShapeError("FX models require a single 1-d target, not a cross-sectional label matrix")
    if not np.isfinite(array).all():
        raise LabelShapeError("target contains non-finite values")
    return array


class RidgeModel:
    def __init__(self, lam: float = 1.0):
        self.lam = float(lam)
        self.coef_ = None

    def fit(self, x, y):
        target = _as_1d(y)
        features = np.asarray(x, dtype=float)
        design = np.column_stack([np.ones(len(features)), features])
        penalty = np.eye(design.shape[1]) * self.lam
        penalty[0, 0] = 0.0
        self.coef_ = np.linalg.solve(design.T @ design + penalty, design.T @ target)
        return self

    def predict(self, x) -> np.ndarray:
        features = np.asarray(x, dtype=float)
        design = np.column_stack([np.ones(len(features)), features])
        return design @ self.coef_

    def export(self, path):
        payload = {"kind": "ridge", "lam": self.lam, "coef": self.coef_.tolist()}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls(payload["lam"])
        model.coef_ = np.asarray(payload["coef"], dtype=float)
        return model


class LogisticModel:
    def __init__(self, lam: float = 1.0, iters: int = 25):
        self.lam = float(lam)
        self.iters = iters
        self.coef_ = None

    def fit(self, x, y):
        target = _as_1d(y)
        if not set(np.unique(target)).issubset({0.0, 1.0}):
            raise LabelShapeError("logistic target must be 0/1")
        features = np.asarray(x, dtype=float)
        design = np.column_stack([np.ones(len(features)), features])
        coef = np.zeros(design.shape[1])
        penalty = np.eye(design.shape[1]) * self.lam
        penalty[0, 0] = 0.0
        for _ in range(self.iters):
            z = design @ coef
            prob = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            weight = prob * (1.0 - prob)
            weight = np.clip(weight, 1e-6, None)
            gradient = design.T @ (prob - target) + penalty @ coef
            hessian = design.T @ (design * weight[:, None]) + penalty
            step = np.linalg.solve(hessian, gradient)
            coef = coef - step
        self.coef_ = coef
        return self

    def predict_proba(self, x) -> np.ndarray:
        features = np.asarray(x, dtype=float)
        design = np.column_stack([np.ones(len(features)), features])
        z = design @ self.coef_
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
