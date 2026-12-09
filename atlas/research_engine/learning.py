"""A first machine learning branch inside the research loop (spec V2.0.11 in part, built as V2.0.17).

What it does: for one timeframe and one hold, a model is trained walk-forward
to predict the mid-price move over that hold, in units of the recent range,
from a fixed set of features written in the expression language. Its
out-of-sample predictions become a signal, and that signal is judged exactly
like any other hypothesis: a relationship test first, and a strategy through
the idea screen only if the relationship pays its costs in every period.

Two models, so that the complex one is always compared with a simple one on
the same rows: a ridge regression and gradient-boosted trees (XGBoost).

What keeps it honest:

- every month a prediction is made for is a month the model had not trained
  on: 2005-2010 predicts 2011-2016, 2005-2016 predicts 2017-2020, 2005-2020
  predicts 2021-2023 (`predictor.fold_rows`, the tested split of V1.5.11);
- a training row is used only if its label was fully resolved before the
  months predicted, by the time the move actually ended;
- scaling and early stopping use training rows only; settings are fixed in
  advance and written here, not searched;
- the label and every feature are held inside the 1st and 99th percentile of
  the training rows of each step. Both are ratios to a recent range, and on a
  bar with almost no range they are hundreds of times their usual size; the
  first models, trained without this, were fitted on hourly bars to a handful
  of such bars (decision log, 9 December 2026);
- how well predictions matched outcomes is reported as a rank correlation
  against the label as it was, not the limited one, for the same reason;
- the label is a mid-price move with no costs in it; costs are charged where
  they always are, in the relationship test's estimate and in the simulator;
- each trained model is one experiment, and so is the test of its signal.

It is not the machine learning engine of V2.0.11: one label, one feature set,
two models, no search over architectures, no probability calibration.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.timealign import ns
from atlas.hashing import canonical_json
from atlas.research_engine.expressions import evaluate, normalize
from atlas.research_engine.relationships import PIP, MoveTape

# The features every model sees. Written once, before any model was trained; changing the list is a new experiment.
FEATURE_SET = tuple(normalize(text) for text in (
    "ret(1) / atr(14)", "ret(4) / atr(14)", "ret(16) / atr(14)", "ret(64) / atr(14)", "ret(4) - lag(ret(4), 4)",
    "z(20)", "z(100)", "pos(20)", "pos(100)", "atr(5) / atr(50)", "vol(20) / vol(100)",
    "body()", "mean(body(), 5)", "rng() / atr(14)", "spread()",
    "(ret(4) - gret(4)) / atr(14)", "(ret(16) - gret(16)) / atr(14)", "gret(1) / atr(14)", "xret(4) / atr(14)", "xret(16) / atr(14)",
    "tri()", "zs(tri(), 100)", "hour()", "dow()", "sign(ret(16)) * (atr(5) / atr(50))",
))
MODELS = ("ridge", "xgboost")
RIDGE_ALPHA = 100.0
# The label and each feature are held between this percentile of the training rows and its mirror. Chosen once, not searched.
LIMIT_PERCENT = 1.0
TRAIN_START_YEAR = 2005
ID_BITS = 40
# The timeframes and holds a model is trained for, in the order they are run. Longer horizons first.
PLAN = (("D", 7200), ("D", 14400), ("H4", 5760), ("D", 2880), ("H4", 1440), ("H1", 1440), ("H1", 480))


def feature_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per bar: its close time and every feature of FEATURE_SET, each from that bar and earlier ones."""
    table = pd.DataFrame({"close_time": frame["close_time"].to_numpy()})
    for position, text in enumerate(FEATURE_SET):
        table[f"f{position}"] = evaluate(text, frame).astype(np.float32)
    return table


def move_labels(frame: pd.DataFrame, tape: MoveTape, hold_minutes: int) -> dict:
    """For every bar: the mid move over the hold after it, in units of the 14-bar average true range, and when it ended.

    The move runs from the first M5 open at or after the bar's close to the
    first M5 open at or after the hold has passed, as in a relationship test.
    A bar whose move does not end inside the tape has no label.
    """
    decision_ns = pd.to_datetime(frame["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    count = len(tape.open_ns)
    entry = np.searchsorted(tape.open_ns, decision_ns, side="left")
    reachable = entry < count
    exit_ = np.searchsorted(tape.open_ns, tape.open_ns[np.minimum(entry, count - 1)] + int(hold_minutes) * 60 * 1_000_000_000, side="left")
    reachable &= exit_ < count
    entry, exit_ = np.minimum(entry, count - 1), np.minimum(exit_, count - 1)
    scale = evaluate("atr(14)", frame)
    with np.errstate(invalid="ignore", divide="ignore"):
        move = (tape.mid_open[exit_] - tape.mid_open[entry]) / PIP / scale
    target = np.where(reachable & np.isfinite(move), move, np.nan)
    return {"target": target, "label_end_ns": np.where(reachable, tape.open_ns[exit_], -1).astype(np.int64), "decision_ns": decision_ns}


def model_definition(kind: str, timeframe: str, hold_minutes: int, folds) -> dict:
    """Exactly what a model is. Its identity, and the definition of the experiment that training it is."""
    from atlas.ml_research.predictor import EARLY_STOP_MONTHS, PARAMS, PATIENCE, ROUNDS

    if kind not in MODELS:
        raise ValueError(f"a model is one of {MODELS}")
    settings = {"alpha": RIDGE_ALPHA} if kind == "ridge" else {**{key: value for key, value in PARAMS.items()}, "rounds": ROUNDS, "patience": PATIENCE}
    return {
        "kind": "walk_forward_model", "model": kind, "settings": settings, "pair": "EUR_USD", "timeframe": timeframe, "hold": int(hold_minutes),
        "label": "mid move over the hold / atr(14)", "features": list(FEATURE_SET), "train_start_year": TRAIN_START_YEAR, "early_stop_months": EARLY_STOP_MONTHS,
        "limits": {"percent": LIMIT_PERCENT, "of": "the training rows of each step", "applied_to": ["label", "features"]},
        "periods": [[fold.fold_id, fold.train_end.isoformat(), fold.test_start.isoformat(), fold.test_end.isoformat()] for fold in folds],
    }


def model_id(definition: dict) -> int:
    return int(hashlib.sha256(canonical_json(definition).encode("utf-8")).hexdigest()[: ID_BITS // 4], 16)


def _information(predictions: np.ndarray, realised: np.ndarray) -> float | None:
    """Rank correlation between what was predicted and what happened. None when it cannot be measured.

    Ranks, because a plain correlation is decided by its largest pair: one bar with almost no range gives a label and a
    prediction hundreds of times the usual size, and the correlation is then that bar.
    """
    good = np.isfinite(predictions) & np.isfinite(realised)
    if good.sum() < 100:
        return None
    first = pd.Series(predictions[good]).rank().to_numpy(dtype=float)
    second = pd.Series(realised[good]).rank().to_numpy(dtype=float)
    if np.std(first) == 0 or np.std(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def _limits(values: np.ndarray, rows: np.ndarray) -> tuple:
    """The LIMIT_PERCENT and (100 - LIMIT_PERCENT) percentile of each column of `values` among `rows`, the training rows.

    A column with no finite value among them has no limit.
    """
    import warnings

    known = np.where(np.isfinite(values[rows]), values[rows], np.nan).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)        # a column of nothing but NaN
        low, high = np.nanpercentile(known, [LIMIT_PERCENT, 100.0 - LIMIT_PERCENT], axis=0)
    return np.where(np.isfinite(low), low, -np.inf), np.where(np.isfinite(high), high, np.inf)


def _limited(values: np.ndarray, rows: np.ndarray) -> tuple:
    """`values` with each column held inside the limits of its training rows, and those limits. NaN stays NaN; an infinity becomes NaN."""
    low, high = _limits(values, rows)
    return np.clip(np.where(np.isfinite(values), values, np.nan), low, high), (low, high)


def _ridge(matrix: np.ndarray, target: np.ndarray, fit: np.ndarray, stop: np.ndarray, predict: np.ndarray) -> tuple:
    """Ridge regression on standardized features. Mean, scale and weights come from the training window only.

    Ridge needs no early stopping, so it is fitted on the fit rows and the stopping rows together; both lie
    before the months predicted. Its typical size is measured on the stopping rows, as for the trees.
    """
    import warnings

    rows = fit | stop
    with warnings.catch_warnings():
        # A feature with no value in the window (no pound candles, say) has no mean; it is then a column of zeros.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(matrix[rows], axis=0)
        scale = np.nanstd(matrix[rows], axis=0)
    mean[~np.isfinite(mean)] = 0.0
    scale[~(scale > 0)] = 1.0

    def scaled(part: np.ndarray) -> np.ndarray:
        return np.nan_to_num((part - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)

    x, y = scaled(matrix[rows]), target[rows].astype(np.float64)
    centre = y.mean()
    weights = np.linalg.solve(x.T @ x + RIDGE_ALPHA * np.eye(x.shape[1]), x.T @ (y - centre))
    typical = float(np.std(scaled(matrix[stop]) @ weights))
    return scaled(matrix[predict]) @ weights + centre, {"fit_rows": int(rows.sum()), "predicted_rows": int(predict.sum()), "typical_size": typical}


def walk_forward(kind: str, features: pd.DataFrame, labels: dict, folds, *, device: str = "cuda", train_start=None) -> tuple:
    """Out-of-sample predictions in units of their own typical size, and what each step did.

    For each period the model is fitted on rows decided from `train_start` on
    whose labels had ended before the period begins, and predicts the rows
    decided inside the period. The label and the features of every row,
    predicted rows included, are held inside limits taken from the training
    rows of that period alone.
    """
    from datetime import datetime, timezone

    from atlas.ml_research import predictor

    if kind not in MODELS:
        raise ValueError(f"a model is one of {MODELS}")
    train_start = train_start or datetime(TRAIN_START_YEAR, 1, 1, tzinfo=timezone.utc)
    names = [name for name in features.columns if name != "close_time"]
    matrix = features[names].to_numpy(dtype=np.float32)
    decision_ns, target = labels["decision_ns"], np.asarray(labels["target"], dtype=np.float64)
    scaled = np.full(len(features), np.nan)
    steps = []
    for fold in folds:
        fit, stop, predict = predictor.fold_rows(decision_ns, labels["label_end_ns"], target, fold.train_end, fold.test_start, fold.test_end, train_start)
        if fit.sum() < 1000 or stop.sum() < 200:
            raise ValueError("too few resolved rows to train on")
        rows = fit | stop
        held, _ = _limited(matrix, rows)
        held = held.astype(np.float32)
        aim, (low, high) = _limited(target, rows)
        if kind == "ridge":
            got, details = _ridge(held, aim, fit, stop, predict)
        else:
            got, details = predictor.fit_predict(held, aim, fit, stop, predict, device=device)
            top = sorted(details.pop("gain").items(), key=lambda item: -item[1])[:8]
            details["top_features"] = [names[int(key[1:])] if key.startswith("f") and key[1:].isdigit() and int(key[1:]) < len(names) else key for key, _ in top]
        if details["typical_size"] > 0:
            scaled[predict] = got / details["typical_size"]
        # Judged against the label as it was, not the limited one.
        steps.append({"period": fold.fold_id, "trained_to": fold.train_end.isoformat(), **details, "label_limits": [float(low), float(high)],
                      "information": _information(got, target[predict])})
    return scaled, steps


# ----- stored predictions, and the signal family that reads them ------------------


class PredictionStore:
    """Out-of-sample predictions by model id, with the definition each id stands for. Append-only."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._cache: dict = {}

    def save(self, definition: dict, close_time, scaled: np.ndarray) -> int:
        key = model_id(definition)
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self.folder / f"{key}.parquet"
        if not target.exists():
            table = pd.DataFrame({"close_time": pd.to_datetime(pd.Series(close_time), utc=True), "z": np.asarray(scaled, dtype=float)}).dropna()
            temporary = target.with_name(target.name + ".tmp")
            table.to_parquet(temporary, index=False)
            temporary.replace(target)
            with (self.folder / "models.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": key, "definition": definition}, sort_keys=True) + "\n")
        return key

    def load(self, key: int) -> tuple | None:
        key = int(key)
        if key not in self._cache:
            path = self.folder / f"{key}.parquet"
            if not path.exists():
                return None
            table = pd.read_parquet(path).sort_values("close_time")
            stamps = pd.to_datetime(table["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
            self._cache[key] = ((stamps // 1000) * 1000, table["z"].to_numpy(dtype=float))
        return self._cache[key]


PREDICTIONS_DIR = Path("research") / "memory" / "predictions"
_STORE: PredictionStore | None = None


def use_store(folder: Path | None = None) -> PredictionStore:
    global _STORE
    _STORE = PredictionStore(PREDICTIONS_DIR if folder is None else folder)
    return _STORE


def store() -> PredictionStore:
    return _STORE if _STORE is not None else use_store()


def prediction_signal(key: int, k_tenths: int, follow: int, frame: pd.DataFrame) -> np.ndarray:
    """Direction at each bar close from a stored model's prediction for that bar: where it is at least k tenths of its typical size from zero.

    A bar the model made no out-of-sample prediction for gives no signal.
    """
    out = np.zeros(len(frame), dtype=int)
    loaded = store().load(key)
    if loaded is None:
        return out
    stamps, values = loaded
    closes = pd.to_datetime(frame["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    closes = (closes // 1000) * 1000
    at = np.minimum(np.searchsorted(stamps, closes), len(stamps) - 1)
    score = np.where(stamps[at] == closes, values[at], np.nan)
    limit = int(k_tenths) / 10.0
    with np.errstate(invalid="ignore"):
        out[score >= limit] = 1
        out[score <= -limit] = -1
    return out if int(follow) == 1 else -out


def period_bounds(folds) -> list:
    return [(fold.fold_id, ns(fold.test_start), ns(fold.test_end)) for fold in folds]
