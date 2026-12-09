"""Prediction model trained on this computer (ATLAS_MASTER_SPEC.md V1.5.11).

Gradient-boosted trees predict, at the close of each bar, the result of buying
minus the result of selling under one fixed stop, target and hold. Training is
walk-forward: each of the three screen periods is predicted by a model trained
only on earlier years. The predictions are written to a file; the idea screen
then judges signals taken from them like any other idea.

Only pre-2024 candles are read. Features use completed bars only.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.labels import LabelSpec, template_outcomes, training_mask
from atlas.atlas_core.rewards import execution_template
from atlas.atlas_core.timealign import ns
from atlas.execution import prepare_tape
from atlas.local_research import structure
from atlas.local_research.screen import SCREEN_FOLDS

UTC = timezone.utc
TRAIN_START = datetime(2005, 1, 1, tzinfo=UTC)
# The exit each model is trained for and trades with. The model number is its place in this list.
LABELS = (
    {"stop_pips": 30, "reward_risk": "1.0", "hold": 240},
    {"stop_pips": 45, "reward_risk": "2.0", "hold": 480},
    {"stop_pips": 90, "reward_risk": "1.0", "hold": 1440},
    {"stop_pips": 120, "reward_risk": "1.0", "hold": 2880},
)
# Signal where the prediction is at least this many hundredths of R from zero. Written before any run. Models 0 and 1.
THRESHOLDS = (2, 5, 10, 15, 20)
# Models 2 and up: signal where the prediction is at least this many tenths of its own typical size from zero.
SIGMAS = (10, 15, 20, 25, 30)
R_THRESHOLD_MODELS = (0, 1)
EARLY_STOP_MONTHS = 12
ROUNDS = 600
PATIENCE = 50
SEED = 17
PARAMS = {
    "tree_method": "hist",
    "objective": "reg:squarederror",
    "max_depth": 5,
    "eta": 0.03,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "min_child_weight": 200,
    "lambda": 5.0,
    "max_bin": 128,
    "seed": SEED,
}
DEFAULT_DIR = Path("research") / "models"
PARTNER = {"EUR_USD": "GBP_USD", "GBP_USD": "EUR_USD"}


def _log_mid(frame: pd.DataFrame) -> np.ndarray:
    return np.log((frame["bid_c"].to_numpy(dtype=float) + frame["ask_c"].to_numpy(dtype=float)) / 2)


def _shifted(values: np.ndarray, bars: int) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    if bars < len(values):
        out[bars:] = values[:-bars]
    return out


def _position(close: np.ndarray, bars: int) -> np.ndarray:
    """Where the close sits in the range of the last `bars` closes: 0 at the low, 1 at the high."""
    series = pd.Series(close)
    low = series.rolling(bars, min_periods=bars).min().to_numpy()
    high = series.rolling(bars, min_periods=bars).max().to_numpy()
    width = high - low
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(width > 0, (close - low) / width, 0.5)


def _slow_features(frame: pd.DataFrame, prefix: str, returns: tuple) -> pd.DataFrame:
    """Features of a slower timeframe, stamped with the close of the bar they come from."""
    logp = _log_mid(frame)
    out = pd.DataFrame({"close_time": frame["close_time"].to_numpy()})
    for bars in returns:
        out[f"{prefix}_ret_{bars}"] = (logp - _shifted(logp, bars)) * 100
    out[f"{prefix}_pos_20"] = _position(logp, 20)
    return out


def build_features(base: pd.DataFrame, h4: pd.DataFrame | None = None, daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per bar of `base`, decided at that bar's close from that bar and earlier ones.

    `base` is the signal timeframe with the cross-market columns of `attach_cross_market`.
    Slower bars are joined as of the decision: only a slower bar that had already closed is used.
    """
    base = base.sort_values("close_time").reset_index(drop=True)
    open_, high, low, close = (base[name].to_numpy(dtype=float) for name in ("bid_o", "bid_h", "bid_l", "bid_c"))
    logp = _log_mid(base)
    before = _shifted(close, 1)
    true_range = np.fmax(high - low, np.fmax(np.abs(high - before), np.abs(low - before)))
    true_range[0] = high[0] - low[0]
    atr = pd.Series(true_range).rolling(14, min_periods=14).mean().to_numpy()
    atr_slow = pd.Series(true_range).rolling(96, min_periods=96).mean().to_numpy()
    unit = atr / close  # the recent range as a fraction of price; moves are measured in it
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for bars in (1, 2, 4, 8, 16, 32, 96):
            out[f"ret_{bars}"] = (logp - _shifted(logp, bars)) / unit
        out["pos_16"] = _position(close, 16)
        out["pos_96"] = _position(close, 96)
        out["range_ratio"] = atr / atr_slow
        out["body"] = np.where(true_range > 0, (close - open_) / true_range, 0.0)
        out["upper_wick"] = np.where(true_range > 0, (high - np.maximum(open_, close)) / true_range, 0.0)
        out["lower_wick"] = np.where(true_range > 0, (np.minimum(open_, close) - low) / true_range, 0.0)
        out["spread_pips"] = (base["ask_c"].to_numpy(dtype=float) - close) * 1e4
        out["spread_in_range"] = (base["ask_c"].to_numpy(dtype=float) - close) / atr

        stamps = pd.to_datetime(base["close_time"], utc=True)
        hour = (stamps.dt.hour + stamps.dt.minute / 60).to_numpy()
        out["hour_sin"] = np.sin(hour * 2 * np.pi / 24)
        out["hour_cos"] = np.cos(hour * 2 * np.pi / 24)
        inside = stamps - pd.Timedelta(microseconds=1)
        dates = inside.dt.tz_localize(None).dt.floor("D").to_numpy(dtype="datetime64[D]")
        out["weekday"] = ((dates.astype(int) + 3) % 7).astype(float)
        months = dates.astype("datetime64[M]")
        out["weekdays_to_month_end"] = np.busday_count(dates, (months + 1).astype("datetime64[D]")).astype(float)

        # Yesterday's range and the last confirmed swings, as distances in units of the recent range.
        trading = np.busday_offset(dates, 0, roll="forward")
        ranges = pd.DataFrame({"day": trading, "high": high, "low": low}).groupby("day").agg(high=("high", "max"), low=("low", "min")).shift(1)
        out["above_prev_day_high"] = (close - ranges["high"].reindex(trading).to_numpy()) / atr
        out["above_prev_day_low"] = (close - ranges["low"].reindex(trading).to_numpy()) / atr
        swing_high, swing_low = structure.swing_levels(np.ascontiguousarray(high), np.ascontiguousarray(low), 5)
        out["above_swing_high"] = (close - swing_high) / atr
        out["above_swing_low"] = (close - swing_low) / atr

        if "gu_mid" in base.columns:
            other = np.log(base["gu_mid"].to_numpy(dtype=float))
            for bars in (1, 4, 16, 96):
                moved = (other - _shifted(other, bars)) / unit
                out[f"partner_ret_{bars}"] = moved
                if bars in (4, 16):
                    out[f"lead_{bars}"] = out[f"ret_{bars}"] - moved
        if "eg_mid" in base.columns:
            cross = np.log(base["eg_mid"].to_numpy(dtype=float))
            for bars in (1, 4, 16):
                out[f"cross_ret_{bars}"] = (cross - _shifted(cross, bars)) / unit
        if "triangle_residual" in base.columns:
            out["triangle"] = base["triangle_residual"].to_numpy(dtype=float) * 1e4
    features = pd.DataFrame(out)
    features.insert(0, "close_time", base["close_time"].to_numpy())
    for frame, prefix, returns in ((h4, "h4", (1, 4)), (daily, "d", (1, 5, 20))):
        if frame is None:
            continue
        slow = _slow_features(frame.sort_values("close_time").reset_index(drop=True), prefix, returns)
        features = pd.merge_asof(features, slow, on="close_time", direction="backward")
    names = [name for name in features.columns if name != "close_time"]
    features[names] = features[names].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return features


def labels_at(execution: pd.DataFrame, decision_ns: np.ndarray, label: dict) -> dict:
    """Buy and sell results for an order decided at each of `decision_ns`, from the M5 execution tape."""
    template = execution_template(label["stop_pips"], label["reward_risk"])
    spec = LabelSpec(Decimal(template["stop"]), Decimal(template["target"]), int(label["hold"]))
    outcome = template_outcomes(prepare_tape(execution), spec)
    closes = outcome["decision_ns"]
    at = np.searchsorted(closes, decision_ns)
    found = (at < len(closes)) & (closes[np.minimum(at, len(closes) - 1)] == decision_ns)
    at = np.minimum(at, len(closes) - 1)
    long_r = np.where(found, outcome["long_r"][at], np.nan)
    short_r = np.where(found, outcome["short_r"][at], np.nan)
    end_ns = np.where(found, outcome["label_end_ns"][at], -1)
    return {"long_r": long_r, "short_r": short_r, "target": long_r - short_r, "label_end_ns": end_ns}


def fold_rows(decision_ns: np.ndarray, label_end_ns: np.ndarray, target: np.ndarray, train_end: datetime, test_start: datetime, test_end: datetime, train_start: datetime = TRAIN_START):
    """Rows to fit on, rows to stop on, and rows to predict, for one walk-forward step.

    Fit and stop rows were decided on or after `train_start` and fully resolved by `train_end`.
    The stop rows are the last twelve months of that window; a fit row must be resolved before they begin.
    """
    known = np.isfinite(target)
    stop_start = train_end - timedelta(days=365 * EARLY_STOP_MONTHS // 12)
    usable = training_mask(decision_ns, label_end_ns, train_end) & known & (decision_ns >= ns(train_start))
    fit = usable & (label_end_ns < ns(stop_start))
    stop = usable & (decision_ns >= ns(stop_start))
    predict = (decision_ns >= ns(test_start)) & (decision_ns <= ns(test_end))
    return fit, stop, predict


def fit_predict(features: np.ndarray, target: np.ndarray, fit: np.ndarray, stop: np.ndarray, predict: np.ndarray, device: str = "cuda") -> tuple:
    """Train on the fit rows, stop on the stop rows, predict the predict rows. Returns (predictions, details)."""
    import xgboost as xgb

    if fit.sum() < 1000 or stop.sum() < 200:
        raise ValueError("too few resolved rows to train on")
    params = {**PARAMS, "device": device}
    try:
        train = xgb.QuantileDMatrix(features[fit], target[fit].astype(np.float32), max_bin=PARAMS["max_bin"])
        halt = xgb.QuantileDMatrix(features[stop], target[stop].astype(np.float32), ref=train, max_bin=PARAMS["max_bin"])
        booster = xgb.train(params, train, num_boost_round=ROUNDS, evals=[(halt, "stop")], early_stopping_rounds=PATIENCE, verbose_eval=False)
    except xgb.core.XGBoostError:
        if device == "cpu":
            raise
        return fit_predict(features, target, fit, stop, predict, device="cpu")
    used = int(booster.best_iteration) + 1
    predictions = booster.predict(xgb.DMatrix(features[predict]), iteration_range=(0, used))
    # The prediction's typical size, measured on the stopping months: before the months predicted, and not fitted on.
    typical = float(np.std(booster.predict(xgb.DMatrix(features[stop]), iteration_range=(0, used))))
    gain = booster.get_score(importance_type="gain")
    return predictions, {"device": device, "trees": used, "fit_rows": int(fit.sum()), "stop_rows": int(stop.sum()), "predicted_rows": int(predict.sum()), "typical_size": typical, "gain": gain}


def information(predictions: np.ndarray, realised: np.ndarray) -> float | None:
    """Correlation between what was predicted and what happened. None when it cannot be measured."""
    good = np.isfinite(predictions) & np.isfinite(realised)
    if good.sum() < 100 or np.std(predictions[good]) == 0 or np.std(realised[good]) == 0:
        return None
    return float(np.corrcoef(predictions[good], realised[good])[0, 1])


def walk_forward(features: pd.DataFrame, labels: dict, folds=SCREEN_FOLDS, device: str = "cuda", train_start: datetime = TRAIN_START) -> tuple:
    """Out-of-sample predictions for every fold's test window, and what each step did."""
    names = [name for name in features.columns if name != "close_time"]
    matrix = features[names].to_numpy(dtype=np.float32)
    decision_ns = pd.to_datetime(features["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    predictions = np.full(len(features), np.nan, dtype=np.float64)
    scaled = np.full(len(features), np.nan, dtype=np.float64)
    steps = []
    for fold in folds:
        fit, stop, predict = fold_rows(decision_ns, labels["label_end_ns"], labels["target"], fold.train_end, fold.test_start, fold.test_end, train_start)
        got, details = fit_predict(matrix, labels["target"], fit, stop, predict, device=device)
        predictions[predict] = got
        if details["typical_size"] > 0:
            scaled[predict] = got / details["typical_size"]
        top = sorted(details.pop("gain").items(), key=lambda item: -item[1])[:8]
        steps.append(
            {
                "period": fold.fold_id,
                "trained_to": fold.train_end.isoformat(),
                **details,
                "information": information(got, labels["target"][predict]),
                "share_above_each_threshold": {str(level): float(np.mean(np.abs(got) >= level / 100)) for level in THRESHOLDS},
                "top_features": [names[int(key[1:])] if key.startswith("f") and key[1:].isdigit() else key for key, _ in top],
            }
        )
    return predictions, scaled, steps


def load_frames(parquet_root: Path, instrument: str, timeframe: str, start_year: int = 2004) -> dict:
    """Pre-2024 candles the model needs: the signal timeframe with cross-market columns, H4, D, and the M5 execution tape."""
    from atlas.atlas_core.features import triangle_residual
    from atlas.local_research.discovery import attach_cross_market, load_discovery_tape

    partner = PARTNER[instrument]
    base = load_discovery_tape(parquet_root, instrument, timeframe, start_year=start_year)
    frame = attach_cross_market(base, load_discovery_tape(parquet_root, partner, timeframe, start_year=start_year), load_discovery_tape(parquet_root, "EUR_GBP", timeframe, start_year=start_year))
    if instrument == "GBP_USD":
        own_mid = (frame["bid_c"].astype(float) + frame["ask_c"].astype(float)) / 2
        frame["triangle_residual"] = -triangle_residual(frame["gu_mid"].to_numpy(dtype=float), own_mid.to_numpy(), frame["eg_mid"].to_numpy(dtype=float))
    return {
        "base": frame,
        "h4": load_discovery_tape(parquet_root, instrument, "H4", start_year=start_year - 1),
        "daily": load_discovery_tape(parquet_root, instrument, "D", start_year=None),
        "execution": load_discovery_tape(parquet_root, instrument, "M5", start_year=start_year),
    }


def predictions_path(out_dir: Path, instrument: str, timeframe: str) -> Path:
    return Path(out_dir) / f"predictions_{instrument}_{timeframe}.parquet"


def train_model(parquet_root: Path, instrument: str, timeframe: str, *, out_dir: Path = DEFAULT_DIR, device: str = "cuda", say=None) -> dict:
    """Train every label's model walk-forward and write the out-of-sample predictions."""
    say = say if say is not None else (lambda line: print(line, flush=True))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = load_frames(Path(parquet_root), instrument, timeframe)
    features = build_features(frames["base"], frames["h4"], frames["daily"])
    decision_ns = pd.to_datetime(features["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    table = pd.DataFrame({"close_time": features["close_time"]})
    report = {"instrument": instrument, "timeframe": timeframe, "generated_utc": datetime.now(UTC).isoformat(), "features": [name for name in features.columns if name != "close_time"], "rows": int(len(features)), "labels": [], "thresholds": list(THRESHOLDS)}
    for number, label in enumerate(LABELS):
        labels = labels_at(frames["execution"], decision_ns, label)
        predictions, scaled, steps = walk_forward(features, labels, device=device)
        table[f"pred_{number}"] = predictions
        table[f"z_{number}"] = scaled
        report["labels"].append({"model": number, **label, "steps": steps})
        shown = ", ".join(f"{step['period'][1:]} {'none' if step['information'] is None else format(step['information'], '+.3f')} ({step['trees']} trees)" for step in steps)
        say(f"{instrument} {timeframe} model {number} (stop {label['stop_pips']}p, {label['reward_risk']}:1, hold {label['hold']}m): prediction against outcome, by period: {shown}")
    target = predictions_path(out_dir, instrument, timeframe)
    temporary = target.with_name(target.name + ".tmp")
    table.to_parquet(temporary, index=False)
    os.replace(temporary, target)
    (out_dir / f"report_{instrument}_{timeframe}.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def attach_predictions(context, timeframe: str, table: pd.DataFrame) -> list:
    """Put the predictions on the context's bars of that timeframe, matched by the bar's close. Returns the columns added."""
    tape = context.signals[timeframe]
    closes = pd.to_datetime(tape.frame["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    given = pd.to_datetime(table["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    order = np.argsort(given)
    given = given[order]
    at = np.minimum(np.searchsorted(given, closes), len(given) - 1)
    same = given[at] == closes
    added = []
    for name in table.columns:
        if not name.startswith(("pred_", "z_")):
            continue
        values = table[name].to_numpy(dtype=float)[order]
        tape.frame[name] = np.where(same, values[at], np.nan)
        added.append(name)
    # Signals already worked out from this frame may not have had these columns.
    context._directions.clear()
    return added


def model_candidates(instrument: str, timeframe: str) -> list:
    """The variants the screen judges: each label's model at each threshold, with that label's own exit."""
    from atlas.local_research.evaluate import make_candidate

    out = []
    for number, label in enumerate(LABELS):
        shape = dict(stop_pips=label["stop_pips"], reward_risk=label["reward_risk"], hold=label["hold"], instrument=instrument)
        if number in R_THRESHOLD_MODELS:
            out.extend(make_candidate("model", timeframe, {"model": number, "threshold": level}, None, **shape) for level in THRESHOLDS)
        else:
            out.extend(make_candidate("model_z", timeframe, {"model": number, "sigmas": level}, None, **shape) for level in SIGMAS)
    return out
