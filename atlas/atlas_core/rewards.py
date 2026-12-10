"""Execution templates: stop distance, target distance, and for ML the hold.

Distances are price units. On these USD pairs, 0.0001 is one pip.

A template is the single definition of an order's exit. The local search and
the ML engine both build their orders from one, and ML builds its labels from
the same one, so a model can never be trained on one exit and ordered at another.

The four named templates are the original 1.0, 1.5, 2.0 and 3.0 reward-to-risk
shapes. The V1.3 search also varies the stop distance and the hold; those grids
are below and are part of the documented search policy.
"""

from __future__ import annotations

from decimal import Decimal

PIP = Decimal("0.0001")

TEMPLATES = (
    {"id": "rr_1_0", "stop": "0.0010", "target": "0.0010", "reward_risk": "1.0"},
    {"id": "rr_1_5", "stop": "0.0010", "target": "0.0015", "reward_risk": "1.5"},
    {"id": "rr_2_0", "stop": "0.0010", "target": "0.0020", "reward_risk": "2.0"},
    {"id": "rr_3_0", "stop": "0.0008", "target": "0.0024", "reward_risk": "3.0"},
)

# Search grids (ATLAS_MASTER_SPEC.md V1.3). Stops in pips, holds in minutes.
# V2.0.10 and V2.0.16 (longer horizons): holds of five and ten days (7,200 and 14,400 minutes) and
# stops of 180, 240 and 360 pips were added. Every earlier value is still here, so every earlier
# candidate has the id and the exit it always had.
STOP_PIPS = (5, 8, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360)
REWARD_RISKS = ("1.0", "1.5", "2.0", "3.0")
HOLD_MINUTES = (30, 60, 120, 240, 480, 960, 1440, 2880, 5760, 7200, 14400)

# Stops sized to the recent range (ATLAS_MASTER_SPEC.md V1.5.14). A range stop is this many tenths of the
# average true range of the last RANGE_PERIOD completed bars of the strategy timeframe; 0 means a fixed stop.
RANGE_STOPS = (0, 10, 15, 20, 30)

# Direct barrier research (ATLAS_MASTER_SPEC.md V2.0.24): values a variant may also take, so that the stop, the
# reward-to-risk and the hold can each be set on their own. The grids above stay what the search, the idea loop and
# their samplers use; nothing above is changed, so every earlier variant keeps its id and its exit.
# 10,080 and 20,160 minutes are one and two calendar weeks: exactly 5 and 10 trading days of market time.
BARRIER_STOP_PIPS = (50, 75, 100, 150, 200)
BARRIER_REWARD_RISKS = ("2.5", "4.0", "5.0")
BARRIER_HOLD_MINUTES = (4320, 10080, 20160)
BARRIER_RANGE_STOPS = (5,)
ALLOWED_STOP_PIPS = tuple(sorted(set(STOP_PIPS) | set(BARRIER_STOP_PIPS)))
ALLOWED_REWARD_RISKS = tuple(sorted(set(REWARD_RISKS) | set(BARRIER_REWARD_RISKS), key=float))
ALLOWED_HOLD_MINUTES = tuple(sorted(set(HOLD_MINUTES) | set(BARRIER_HOLD_MINUTES)))
ALLOWED_RANGE_STOPS = tuple(sorted(set(RANGE_STOPS) | set(BARRIER_RANGE_STOPS)))
RANGE_PERIOD = 14
RANGE_MIN_PIPS = 5
RANGE_MAX_PIPS = 120
# The fixed stop recorded with a range-stop variant, so that one variant has one id. Used only until 14 bars exist.
RANGE_FIXED_PIPS = 30

# Every ML order and every ML label uses this hold with the model's template.
MODEL_HOLD_MINUTES = 60

FAMILY_TEMPLATE = {
    "mean_reversion": "rr_1_0",
    "rsi": "rr_1_0",
    "ma_trend": "rr_1_5",
    "momentum": "rr_1_5",
    "mtf": "rr_1_5",
    "time_of_day": "rr_1_5",
    "breakout": "rr_2_0",
    "vol_bands": "rr_2_0",
    "candle_stats": "rr_2_0",
    "smt": "rr_3_0",
    "triangle": "rr_3_0",
}

MODEL_TEMPLATE = {
    "ridge": "rr_1_5",
    "logistic": "rr_1_0",
    "lightgbm": "rr_2_0",
    "xgboost": "rr_1_0",
    "catboost": "rr_3_0",
    "double_ensemble": "rr_2_0",
    "tcn": "rr_1_5",
    "alstm": "rr_2_0",
    "tft": "rr_3_0",
}

_BY_ID = {item["id"]: item for item in TEMPLATES}


def template_by_id(template_id: str) -> dict:
    try:
        return _BY_ID[template_id]
    except KeyError as exc:
        raise KeyError(f"unknown risk-reward template {template_id}") from exc


def template_for_family(family: str) -> dict:
    try:
        return template_by_id(FAMILY_TEMPLATE[family])
    except KeyError as exc:
        raise KeyError(f"no risk-reward template for family {family}") from exc


def template_for_model(model: str) -> dict:
    """Stop, target and hold for one ML model. Labels and orders both read this."""
    try:
        template = dict(template_by_id(MODEL_TEMPLATE[model]))
    except KeyError as exc:
        raise KeyError(f"no risk-reward template for model {model}") from exc
    template["hold_minutes"] = MODEL_HOLD_MINUTES
    return template


def execution_template(stop_pips: int, reward_risk: str) -> dict:
    """Build a stop/target pair from a stop in pips and a reward-to-risk ratio."""
    if int(stop_pips) <= 0:
        raise ValueError("stop must be a positive number of pips")
    ratio = Decimal(str(reward_risk))
    if ratio <= 0:
        raise ValueError("reward-to-risk must be positive")
    stop = Decimal(int(stop_pips)) * PIP
    target = stop * ratio
    return {
        "id": f"s{int(stop_pips)}_rr{reward_risk}",
        "stop": format(stop.normalize(), "f"),
        "target": format(target.normalize(), "f"),
        "reward_risk": str(reward_risk),
        "stop_pips": int(stop_pips),
    }
