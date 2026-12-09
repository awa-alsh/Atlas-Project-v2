"""The decision a trading script would make with a trained model (spec V2.0.20).

Every model trained so far was judged on one rule: trade wherever the score is
one typical size from its mean, at any hour of the day, with a model fitted
three times in thirteen years. The best of them, on hourly bars held eight
hours, moved about 2.2 pips a signal and paid about 2.4. This module puts the
two models of V2.0.17 to that one question again, changed in the three ways a
script would differ. Each is written here before any of it was run.

- A refit every January. One step for each calendar year the periods cover:
  fitted on every row from 2005 whose label had ended before 1 January, and
  predicting that year. The three periods of the screen are still what the
  result is judged on.
- The forecast against the cost. A prediction is the move over the hold in
  units of atr(14); times the bar's atr(14) it is a forecast in pips. The cost
  a script can see at the bar is the quoted spread plus the 0.2 pips of
  slippage the relationship test charges. The score is the first divided by
  the second, so a score of 1 is a forecast that just covers the cost. Nothing
  is centred or scaled on validation rows and there is no threshold to choose.
- Decided in liquid hours. Only a bar that closes from 06:00 to 12:59 UTC has
  a score. An eight-hour hold from the last of them ends at 20:00 UTC, before
  the hour in which the quoted spread is widest and before the rollover, so
  the trade pays no financing. The hours come from the cost audit and the
  clock, not from any return.

The label, the features, the settings and the limits on outliers are those of
V2.0.17. Nothing is searched. The signal is the family `pred` at k = 10: a buy
where the score is at least 1, a sell where it is at most -1, one position at
a time. It is judged by the relationship test and the promotion rule as they
stand, and a strategy is built and screened only if it is promoted.

Each model is one experiment and the test of its signal another (V2.0.7).
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from atlas.atlas_core.splits import Fold
from atlas.research_engine import learning
from atlas.research_engine.expressions import evaluate
from atlas.research_engine.relationships import SLIPPAGE_PIPS

UTC = timezone.utc
KIND = "yearly_decision_model"
# The question: hourly bars held eight hours. It is the one question of the training run of 9 December 2026 on which every model
# moved the right way before costs, and it was picked for that. Its result carries that selection.
PLAN = (("H1", 480),)
# A bar may be decided on when it closes at or after FIRST_HOUR:00 and no later than LAST_HOUR:59, UTC.
FIRST_HOUR, LAST_HOUR = 6, 12
# A position opened on the last such bar has to be closed before this hour, UTC: the hour of the widest spread and, in summer, the rollover.
FLAT_BEFORE_HOUR = 21


def yearly_refits(folds) -> tuple:
    """One training step for every calendar year the periods reach into: fitted on what had ended before 1 January, predicting that year."""
    first = min(fold.test_start for fold in folds).year
    last = max(fold.test_end for fold in folds).year
    return tuple(
        Fold(f"y{year}", datetime(year - 1, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(year, 1, 1, tzinfo=UTC), datetime(year, 12, 31, 23, 59, 59, tzinfo=UTC))
        for year in range(first, last + 1)
    )


def definition(kind: str, timeframe: str, hold_minutes: int, folds) -> dict:
    """Exactly what a decision model is: the model of V2.0.17, how often it is fitted again, and the rule that turns its forecast into a trade."""
    if LAST_HOUR * 60 + int(hold_minutes) > FLAT_BEFORE_HOUR * 60:
        raise ValueError(f"a hold of {hold_minutes} minutes from {LAST_HOUR:02d}:00 UTC is not flat before {FLAT_BEFORE_HOUR:02d}:00 UTC")
    model = learning.model_definition(kind, timeframe, hold_minutes, folds)
    return {
        **model,
        "kind": KIND,
        "refit": {"every": "calendar year", "window": "expanding",
                  "steps": [[fold.fold_id, fold.train_end.isoformat(), fold.test_start.isoformat(), fold.test_end.isoformat()] for fold in yearly_refits(folds)]},
        "forecast": "the model's prediction for the bar times atr(14) of the bar, in pips",
        "cost": {"spread": "spread() of the bar", "slippage_pips": SLIPPAGE_PIPS},
        "decision_hours_utc": {"first_close": f"{FIRST_HOUR:02d}:00", "last_close": f"{LAST_HOUR:02d}:59", "flat_before": f"{FLAT_BEFORE_HOUR:02d}:00"},
        "score": "the forecast in pips divided by the cost in pips, on bars that close inside the decision hours; no score on any other bar",
        "signal": "pred, k = 10: a buy where the score is at least 1, a sell where it is at most -1",
    }


def forecast_walk(kind: str, features: pd.DataFrame, labels: dict, refits, *, device: str = "cuda", train_start=None, inside: np.ndarray | None = None) -> tuple:
    """Out-of-sample forecasts in the label's own units, multiples of atr(14), and what each refit step did.

    For each step the model is fitted on rows decided from `train_start` on
    whose labels had ended before the step's year begins, and predicts the
    rows decided inside that year. `inside` marks the rows a forecast is
    wanted for, the bars of the periods; a year none of them falls in is not
    fitted at all. The label and the features of every row are held inside
    limits taken from the training rows of that step alone, as in V2.0.17.
    """
    from atlas.ml_research import predictor

    if kind not in learning.MODELS:
        raise ValueError(f"a model is one of {learning.MODELS}")
    train_start = train_start or datetime(learning.TRAIN_START_YEAR, 1, 1, tzinfo=UTC)
    names = [name for name in features.columns if name != "close_time"]
    matrix = features[names].to_numpy(dtype=np.float32)
    decision_ns, target = labels["decision_ns"], np.asarray(labels["target"], dtype=np.float64)
    forecast = np.full(len(features), np.nan)
    steps = []
    for fold in refits:
        fit, stop, predict = predictor.fold_rows(decision_ns, labels["label_end_ns"], target, fold.train_end, fold.test_start, fold.test_end, train_start)
        if inside is not None:
            predict = predict & np.asarray(inside, dtype=bool)
        if not predict.any():
            continue
        if fit.sum() < 1000 or stop.sum() < 200:
            raise ValueError(f"too few resolved rows to train on before {fold.test_start.year}")
        rows = fit | stop
        held, _ = learning._limited(matrix, rows)
        held = held.astype(np.float32)
        aim, (low, high) = learning._limited(target, rows)
        if kind == "ridge":
            got, details = learning._ridge(held, aim, fit, stop, predict)
        else:
            got, details = predictor.fit_predict(held, aim, fit, stop, predict, device=device)
            top = sorted(details.pop("gain").items(), key=lambda item: -item[1])[:8]
            details["top_features"] = [names[int(key[1:])] if key.startswith("f") and key[1:].isdigit() and int(key[1:]) < len(names) else key for key, _ in top]
        forecast[predict] = got
        steps.append({"step": fold.fold_id, "trained_to": fold.train_end.isoformat(), **details, "label_limits": [float(low), float(high)]})
    if not steps:
        raise ValueError("no refit step predicts a bar inside the periods")
    return forecast, steps


def decision_hours(frame: pd.DataFrame) -> np.ndarray:
    """True for the bars a decision may be taken on: those that close from FIRST_HOUR:00 to LAST_HOUR:59 UTC."""
    hour = pd.to_datetime(pd.Series(frame["close_time"]).reset_index(drop=True), utc=True).dt.hour.to_numpy()
    return (hour >= FIRST_HOUR) & (hour <= LAST_HOUR)


def scores(frame: pd.DataFrame, forecast: np.ndarray) -> np.ndarray:
    """For each bar of `frame`: the forecast move in pips over the cost quoted at that bar. NaN outside the decision hours.

    `forecast` is in multiples of atr(14), one value a bar, NaN where there is
    none. The range and the spread are those of the bar itself, so a score
    uses nothing later than its own bar.
    """
    pips = np.asarray(forecast, dtype=float) * evaluate("atr(14)", frame)
    cost = evaluate("spread()", frame) + SLIPPAGE_PIPS
    usable = decision_hours(frame) & np.isfinite(pips) & np.isfinite(cost) & (cost > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(usable, pips / cost, np.nan)


def information(forecast: np.ndarray, score: np.ndarray, target: np.ndarray, decision_ns: np.ndarray, periods) -> dict:
    """Rank correlation between the forecast and what happened, on the bars that have a score, in each period. None where it cannot be measured."""
    out = {}
    for name, start, end in periods:
        rows = np.isfinite(score) & (decision_ns >= start) & (decision_ns <= end)
        out[name] = learning._information(np.asarray(forecast, dtype=float)[rows], np.asarray(target, dtype=float)[rows])
    return out
