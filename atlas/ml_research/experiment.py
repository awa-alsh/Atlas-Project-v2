"""Train-only scaling, threshold calibration, checkpoints and ablations."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from atlas.hashing import sha256_bytes


class TrainOnlyScaler:
    def fit(self, x):
        array = np.asarray(x, dtype=float)
        self.mean_ = np.nanmean(array, axis=0)
        self.std_ = np.nanstd(array, axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.mean_) / self.std_


def calibrate_threshold(pred_train, outcome_train, grid=None) -> float:
    """Pick a symmetric threshold using training outcomes only."""
    pred = np.asarray(pred_train, dtype=float)
    outcome = np.asarray(outcome_train, dtype=float)
    grid = grid if grid is not None else np.linspace(0, float(np.nanmax(np.abs(pred)) or 1), 11)
    best_t, best_score = 0.0, -1e18
    for threshold in grid:
        taken = np.abs(pred) >= threshold
        if not np.any(taken):
            score = 0.0
        else:
            sign = np.sign(pred[taken])
            score = float(np.mean(sign * outcome[taken]))
        if score > best_score:
            best_t, best_score = float(threshold), score
    return best_t


def calibrate_side_threshold(pred_train, long_train, short_train, quantiles=None, min_taken: int = 200) -> float:
    """Pick the symmetric threshold on |prediction| from training rows only.

    The prediction is the expected edge of long over short. A row is taken long
    when the prediction is above the threshold and short when it is below minus
    the threshold. The threshold with the best mean outcome of the side actually
    taken is kept, provided it still takes at least `min_taken` training rows
    (or every row when there are fewer). Outcomes are in multiples of the stop.
    """
    pred = np.asarray(pred_train, dtype=float)
    long_r = np.asarray(long_train, dtype=float)
    short_r = np.asarray(short_train, dtype=float)
    size = np.abs(pred)
    taken_outcome = np.where(pred > 0, long_r, short_r)
    quantiles = quantiles if quantiles is not None else (0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
    floor = min(int(min_taken), len(pred))
    best_threshold, best_score = 0.0, -np.inf
    for q in quantiles:
        threshold = float(np.quantile(size, q)) if len(size) else 0.0
        taken = (size > threshold) if threshold > 0 else (size > 0)
        if int(taken.sum()) < max(floor, 1):
            continue
        score = float(np.mean(taken_outcome[taken]))
        if score > best_score:
            best_threshold, best_score = threshold, score
    return best_threshold


def apply_threshold(pred, threshold: float) -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    direction = np.zeros(len(pred), dtype=int)
    direction[pred > threshold] = 1
    direction[pred < -threshold] = -1
    return direction


def save_checkpoint(path: Path, state: dict) -> str:
    """Write the checkpoint and its checksum by rename, so a crash leaves the old one intact."""
    path = Path(path)
    raw = json.dumps(state, sort_keys=True).encode()
    digest = sha256_bytes(raw)
    side = path.with_suffix(path.suffix + ".sha256")
    for target, payload in ((path, raw), (side, digest.encode("utf-8"))):
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, target)
    return digest


def load_checkpoint(path: Path) -> dict:
    path = Path(path)
    raw = path.read_bytes()
    digest = path.with_suffix(path.suffix + ".sha256").read_text(encoding="utf-8").strip()
    if sha256_bytes(raw) != digest:
        raise ValueError("checkpoint checksum mismatch")
    return json.loads(raw.decode())


ABLATIONS = {
    "A": {"instruments": ("EUR_USD",), "smt": False, "triangle": False},
    "B": {"instruments": ("EUR_USD", "GBP_USD"), "smt": False, "triangle": False},
    "C": {"instruments": ("EUR_USD", "EUR_GBP"), "smt": False, "triangle": False},
    "D": {"instruments": ("EUR_USD", "GBP_USD", "EUR_GBP"), "smt": False, "triangle": False},
    "E_off": {"instruments": ("EUR_USD", "GBP_USD", "EUR_GBP"), "smt": False, "triangle": False},
    "E_on": {"instruments": ("EUR_USD", "GBP_USD", "EUR_GBP"), "smt": True, "triangle": True},
}


class AblationBudgetError(ValueError):
    pass


def run_ablations(candles_by_name, build_frame, fit_predict, *, budget: int, capacity: int, folds: int) -> dict:
    if budget < 1 or capacity < 1 or folds < 1:
        raise AblationBudgetError("budget, capacity and folds must be positive")
    reports = {}
    matched = None
    for name, spec in ABLATIONS.items():
        present = {key: candles_by_name[key] for key in spec["instruments"] if key in candles_by_name}
        frame = build_frame(
            present,
            required_instruments=spec["instruments"],
            include_smt=spec["smt"],
            include_triangle=spec["triangle"],
        )
        usable = frame.loc[~frame["abstain"].astype(bool)]
        stamp = set(pd_stamps(usable))
        if name == "A":
            full_history = len(frame)
        else:
            full_history = len(frame)
        if matched is None:
            matched = stamp
        else:
            matched = matched & stamp
        reports[name] = {
            "budget": budget,
            "capacity": capacity,
            "folds": folds,
            "rows": int(len(usable)),
            "full_history_rows": int(full_history),
            "instruments": list(spec["instruments"]),
            "explicit_smt_triangle": bool(spec["smt"] or spec["triangle"]),
            "stamps": stamp,
        }
    if matched is None:
        matched = set()
    for name, report in reports.items():
        report["matched_rows"] = len(matched & report.pop("stamps"))
        report["coverage_loss_vs_matched"] = report["rows"] - report["matched_rows"]
    # Fit once per ablation on the matched index size so budgets stay identical.
    for name, report in reports.items():
        prediction = fit_predict(name, report["matched_rows"], budget, capacity)
        report["prediction_summary"] = prediction
        report["runtime_units"] = budget
    return {"ablations": reports, "matched_rows": len(matched), "budget": budget, "capacity": capacity}


def pd_stamps(frame):
    return [str(value) for value in frame["decision_time"].tolist()]
