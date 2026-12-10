"""Declarative strategy families with bounded parameters.

A signal is formed on the close of a completed bar of the strategy timeframe.
The order is filled by the shared simulator at the first execution-tape open at
or after that close. Nothing here computes a price or a profit.
"""

from __future__ import annotations

import itertools
from datetime import timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from atlas.atlas_core.calendar import CalendarEligibility
from atlas.atlas_core.instruments import assert_research_timeframe
from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.timealign import from_ns
from atlas.hashing import content_hash
from atlas.local_research.operators import ema, rolling_zscore, sma, wilder_rsi

FAMILIES = {
    "ma_trend": {"fast": (2, 48), "slow": (10, 120)},
    "breakout": {"lookback": (5, 96)},
    "momentum": {"lookback": (2, 96), "threshold_pips": (0, 20)},
    "mean_reversion": {"lookback": (5, 40), "z": (1, 3)},
    "rsi": {"period": (2, 20), "low": (20, 40), "high": (60, 80)},
    "vol_bands": {"period": (5, 40), "k": (1, 3)},
    "candle_stats": {"lookback": (1, 5)},
    "time_of_day": {"hour": (0, 23)},
    "mtf": {"confirm": (1, 5)},
    "smt": {"lookback": (2, 20)},
    "triangle": {"lag": (0, 3), "threshold": (0, 5)},
}

# Families used only by the idea screen (spec V1.5.6 and V1.5.7). The continuous
# search never proposes them and they are not part of its ledger identity.
#   clock: the same side on every bar that closes in one UTC hour. side 1 is long, 0 is short.
#   prev_day_break: close beyond the previous UTC day's bid high or low by a buffer.
#       follow 1 trades with the break, follow 0 against it.
#   session_range_break: close beyond the bid high or low of a window of UTC hours of
#       the same day, on bars after that window has ended. follow as above.
#   hours (filter): on while the decision hour is in [start, start + length) UTC, wrapping at midnight.
#   turn_of_month (filter): on in the last `last` and the first `first` weekdays of a calendar month.
SCREEN_FAMILIES = {
    "clock": {"hour": (0, 23), "side": (0, 1)},
    "prev_day_break": {"buffer_pips": (0, 20), "follow": (0, 1)},
    "session_range_break": {"start_hour": (0, 23), "length": (1, 12), "buffer_pips": (0, 20), "follow": (0, 1)},
    "hours": {"start": (0, 23), "length": (1, 12)},
    "turn_of_month": {"last": (0, 5), "first": (0, 5)},
    # Price structure (spec V1.5.12, atlas/local_research/structure.py):
    #   swing_break: close crosses the last confirmed swing high or low; follow 1 with it, 0 against it.
    #   liquidity_sweep: trade beyond the last swing and close back inside it; sell above a high, buy below a low.
    #   fvg: fair value gap of at least min_gap_pips; retest 0 trades when it forms, 1 when price first returns to it.
    #   order_block: the last opposite candle before a break of structure, traded when price first returns to it.
    "swing_break": {"width": (2, 10), "follow": (0, 1)},
    "liquidity_sweep": {"width": (2, 10)},
    "fvg": {"min_gap_pips": (0, 15), "max_age": (1, 100), "retest": (0, 1)},
    "order_block": {"width": (2, 10), "max_age": (5, 200)},
    # Cost and information (spec V1.5.13):
    #   tight_spread (filter): the signal bar's quoted spread at its close is at most max_tenths tenths of a pip.
    #   no_rollover (filter): off from 21:00 to 23:00 UTC widened by `margin` hours each side.
    #   nth_weekday (filter): the nth occurrence of a weekday in its month, e.g. the first Friday.
    #   turn_of_quarter (filter): the last and first weekdays of a calendar quarter.
    #   partner_move: the other dollar pair moved more than threshold_pips over lookback bars; follow 1 the same way.
    #   prev_week_break: close beyond the previous trading week's bid high or low.
    #   weekend_gap: the week opens at least min_gap_pips from the previous week's last close; follow 1 with the gap.
    "tight_spread": {"max_tenths": (5, 30)},
    "no_rollover": {"margin": (0, 3)},
    "nth_weekday": {"weekday": (0, 4), "nth": (1, 5)},
    "turn_of_quarter": {"last": (0, 5), "first": (0, 5)},
    "partner_move": {"lookback": (1, 48), "threshold_pips": (0, 30), "follow": (0, 1)},
    "prev_week_break": {"buffer_pips": (0, 30), "follow": (0, 1)},
    "weekend_gap": {"min_gap_pips": (1, 50), "follow": (0, 1)},
    # Barrier Batch A (spec V2.0.25):
    #   month_end_displace: one side at a fixed UTC hour on the last `last` and first `first`
    #       weekdays of a calendar month, only when |close − prior trading day's mid| / atr(14)
    #       is at least displace_tenths/10. displace_tenths 0 is the unfiltered calendar signal.
    #   z_fade: fade a close whose rolling z-score has absolute value at least z_tenths/10
    #       (same rule as mean_reversion; tenths allow a band of 2.5).
    "month_end_displace": {"hour": (0, 23), "side": (0, 1), "last": (0, 5), "first": (0, 5), "displace_tenths": (0, 30)},
    "z_fade": {"lookback": (5, 40), "z_tenths": (10, 40)},
}
# A filter has no direction of its own. Paired with a directional family it lets
# that family's signal through while the filter is on. Alone, or paired with
# another filter, it gives no orders.
FILTER_FAMILIES = ("hours", "turn_of_month", "tight_spread", "no_rollover", "nth_weekday", "turn_of_quarter")
# Signals from a trained prediction model (spec V1.5.11). `model` is the model's number; a signal is given where
# its prediction, a column the screen attaches to the bars, is at least `threshold` hundredths of R from zero.
# Neither the continuous search nor the idea loop proposes it: it only means something where predictions exist.
#   model_z: the same, with the prediction measured in units of its own typical size (column z_<n>); `sigmas` is in tenths.
MODEL_FAMILIES = {
    "model": {"model": (0, 9), "threshold": (1, 60)},
    "model_z": {"model": (0, 9), "sigmas": (5, 40)},
}
# A registered mathematical expression (spec V2.0.16, atlas/research_engine/expressions.py). `id` is the
# first forty bits of the hash of the expression's canonical text, so the same expression has the same id
# everywhere; the text itself is in the expression registry. The value is standardized over the last 500
# completed bars and a signal is given where it is at least `k` tenths of a standard deviation from its
# mean: with it when `follow` is 1, against it when 0. Only the research engine proposes it, and only for
# an expression it has registered.
#   pred: the stored out-of-sample predictions of a model trained by the research engine (spec V2.0.17,
#   atlas/research_engine/learning.py). `id` is the first forty bits of the hash of the model's definition.
#   A signal is given where the prediction is at least `k` tenths of its typical size from zero.
EXPRESSION_FAMILIES = {
    "expr": {"id": (0, 2**40 - 1), "k": (5, 40), "follow": (0, 1)},
    "pred": {"id": (0, 2**40 - 1), "k": (5, 40), "follow": (0, 1)},
}
ALL_FAMILIES = {**FAMILIES, **SCREEN_FAMILIES, **MODEL_FAMILIES, **EXPRESSION_FAMILIES}

# "both" takes longs and shorts. "long" and "short" drop the other side before
# orders are thinned. Direction is a search dimension in section 7 of the spec.
DIRECTION_MODES = ("both", "long", "short")

# A combined family is two different families joined by "+", written in
# alphabetical order: "breakout+rsi". It trades only when both signals point the
# same way on the same bar. Its parameters are those of both parts, each named
# "<family>.<parameter>".
COMBINE = "+"


class SpecError(ValueError):
    pass


def family_parts(family: str) -> tuple[str, ...]:
    """The single families a family name is made of, in canonical order."""
    parts = tuple(str(family).split(COMBINE))
    if any(part not in ALL_FAMILIES for part in parts):
        raise SpecError(f"unknown family {family}")
    if len(parts) == 1:
        return parts
    if len(parts) != 2 or parts[0] == parts[1]:
        raise SpecError("a combined family is two different families")
    return tuple(sorted(parts))


def canonical_family(family: str) -> str:
    """The one spelling of a family name: 'rsi+breakout' and 'breakout+rsi' are 'breakout+rsi'."""
    return COMBINE.join(family_parts(family))


def family_bounds(family: str) -> dict:
    """Parameter bounds of a single or a combined family."""
    parts = family_parts(family)
    if len(parts) == 1:
        return ALL_FAMILIES[parts[0]]
    return {f"{part}.{name}": bounds for part in parts for name, bounds in ALL_FAMILIES[part].items()}


def split_params(family: str, params: dict) -> list[tuple[str, dict]]:
    """Parameters of each part of a family, without the part prefix."""
    parts = family_parts(family)
    if len(parts) == 1:
        return [(parts[0], dict(params))]
    return [(part, {name: params[f"{part}.{name}"] for name in ALL_FAMILIES[part]}) for part in parts]


def join_params(pieces: list[tuple[str, dict]]) -> dict:
    """Inverse of `split_params`."""
    if len(pieces) == 1:
        return dict(pieces[0][1])
    return {f"{part}.{name}": value for part, values in pieces for name, value in values.items()}


SINGLE_FAMILIES = tuple(FAMILIES)
COMBINED_FAMILIES = tuple(COMBINE.join(pair) for pair in itertools.combinations(sorted(FAMILIES), 2))
# Everything the search may propose: the 11 single families and their 55 pairs.
SEARCH_FAMILIES = SINGLE_FAMILIES + COMBINED_FAMILIES


def validate_params(family: str, params: dict, allow_combinations: bool = False, calendar: dict | None = None) -> None:
    bounds = family_bounds(family)
    if set(params) - set(bounds):
        raise SpecError("parameter outside the declared family")
    for name, (low, high) in bounds.items():
        if name not in params:
            raise SpecError(f"missing {name}")
        value = params[name]
        if not low <= value <= high:
            raise SpecError(f"{name} out of bounds")
    try:
        eligibility = CalendarEligibility(**(calendar or {}))
        eligibility.validate(allow_combinations=allow_combinations)
    except ValueError as exc:
        raise SpecError(str(exc)) from exc


def candidate_id(
    family: str,
    timeframe: str,
    params: dict,
    calendar: dict | None,
    execution: dict | None = None,
    entry_policy: str | None = None,
    hold_minutes: int | None = None,
    direction_mode: str | None = None,
    instrument: str | None = None,
    range_stop: int | None = None,
) -> str:
    """Content hash of a strategy definition. The timeframe is always part of it.

    The pair is part of it for any pair but EUR_USD, so every id written before V1.5.8 is unchanged.
    """
    if COMBINE in str(family):
        family = canonical_family(family)
    payload = {"family": family, "timeframe": timeframe, "params": params, "calendar": calendar or {}}
    if execution is not None and not (Decimal(execution["stop"]) == Decimal("0.0010") and Decimal(execution["target"]) == Decimal("0.0015")):
        payload["stop"] = format(Decimal(execution["stop"]).normalize(), "f")
        payload["target"] = format(Decimal(execution["target"]).normalize(), "f")
    if entry_policy:
        payload["entry_policy"] = entry_policy
    if hold_minutes is not None:
        payload["hold"] = int(hold_minutes)
    if direction_mode is not None and direction_mode != "both":
        if direction_mode not in DIRECTION_MODES:
            raise SpecError(f"unknown direction mode {direction_mode}")
        payload["direction"] = direction_mode
    if instrument is not None and instrument != "EUR_USD":
        payload["instrument"] = instrument
    if range_stop:
        payload["range_stop"] = int(range_stop)
    return content_hash(payload)


def _decision_hours(frame: pd.DataFrame | None) -> np.ndarray | None:
    """UTC hour of each bar's decision time. A bar is decided at its close."""
    if frame is None:
        return None
    for column in ("decision_time", "close_time"):
        if column in frame.columns:
            return pd.to_datetime(frame[column], utc=True).dt.hour.to_numpy()
    return None


def _bar_stamps(frame: pd.DataFrame | None):
    """The last instant inside each bar: its close less one microsecond. A bar that closes at 00:00 belongs to the day before."""
    if frame is None:
        return None
    for column in ("decision_time", "close_time"):
        if column in frame.columns:
            return pd.to_datetime(frame[column], utc=True) - pd.Timedelta(microseconds=1)
    return None


def _bar_days(frame: pd.DataFrame | None):
    """UTC date each bar belongs to."""
    stamps = _bar_stamps(frame)
    return None if stamps is None else stamps.dt.tz_localize(None).dt.floor("D")


def _bar_hours(frame: pd.DataFrame | None):
    """UTC hour each bar belongs to: 6 for a bar that closes anywhere in 06:00:01 to 07:00:00."""
    stamps = _bar_stamps(frame)
    return None if stamps is None else stamps.dt.hour.to_numpy()


def _directions(close: np.ndarray, family: str, params: dict, frame: pd.DataFrame | None) -> np.ndarray:
    if COMBINE in str(family):
        # A combined family trades only where both parts agree on the same bar.
        pieces = split_params(family, params)
        first, second = (_directions(close, part, values, frame) for part, values in pieces)
        filters = [part in FILTER_FAMILIES for part, _ in pieces]
        if all(filters):
            return np.zeros(len(close), dtype=int)
        if filters[0]:
            return np.where(first != 0, second, 0).astype(int)
        if filters[1]:
            return np.where(second != 0, first, 0).astype(int)
        return np.where(first == second, first, 0).astype(int)
    n = len(close)
    out = np.zeros(n, dtype=int)
    if family == "ma_trend":
        fast = sma(close, int(params["fast"]))
        slow = sma(close, int(params["slow"]))
        out[(fast > slow) & np.isfinite(fast) & np.isfinite(slow)] = 1
        out[(fast < slow) & np.isfinite(fast) & np.isfinite(slow)] = -1
    elif family == "breakout":
        look = int(params["lookback"])
        upper = pd.Series(close).shift(1).rolling(look, min_periods=look).max().to_numpy()
        lower = pd.Series(close).shift(1).rolling(look, min_periods=look).min().to_numpy()
        out[close > upper] = 1
        out[close < lower] = -1
    elif family == "momentum":
        look = int(params["lookback"])
        previous = pd.Series(close).shift(look).to_numpy()
        change = close - previous
        threshold = float(params["threshold_pips"]) * 0.0001
        out[change > threshold] = 1
        out[change < -threshold] = -1
    elif family in ("mean_reversion", "z_fade"):
        z = rolling_zscore(close, int(params["lookback"]))
        limit = float(params["z"]) if family == "mean_reversion" else float(params["z_tenths"]) / 10.0
        out[z > limit] = -1
        out[z < -limit] = 1
    elif family == "rsi":
        rsi = wilder_rsi(close, int(params["period"]))
        out[rsi < float(params["low"])] = 1
        out[rsi > float(params["high"])] = -1
    elif family == "vol_bands":
        period = int(params["period"])
        mid = sma(close, period)
        std = pd.Series(close).rolling(period, min_periods=period).std(ddof=0).to_numpy()
        upper = mid + float(params["k"]) * std
        lower = mid - float(params["k"]) * std
        out[close > upper] = -1
        out[close < lower] = 1
    elif family == "candle_stats":
        look = int(params["lookback"])
        ret = pd.Series(close).diff(look).to_numpy()
        out[ret > 0] = 1
        out[ret < 0] = -1
    elif family == "time_of_day":
        # The decision time of a bar is its close. Frames built for discovery
        # carry close_time; research frames carry decision_time.
        hours = _decision_hours(frame)
        if hours is None:
            return out
        move = pd.Series(close).diff().to_numpy()
        mask = hours == int(params["hour"])
        out[mask & (move > 0)] = 1
        out[mask & (move < 0)] = -1
    elif family == "clock":
        hours = _decision_hours(frame)
        if hours is None:
            return out
        out[hours == int(params["hour"])] = 1 if int(params["side"]) == 1 else -1
    elif family in ("swing_break", "liquidity_sweep", "fvg", "order_block"):
        from atlas.local_research import structure

        data = structure.bars(frame)
        if data is None:
            return out
        open_, high, low, bid_close = data
        if family == "swing_break":
            out = structure.swing_break(high, low, bid_close, int(params["width"]), int(params["follow"]))
        elif family == "liquidity_sweep":
            out = structure.liquidity_sweep(high, low, bid_close, int(params["width"]))
        elif family == "fvg":
            out = structure.fair_value_gap(high, low, bid_close, float(params["min_gap_pips"]) * 0.0001, int(params["max_age"]), int(params["retest"]))
        else:
            out = structure.order_block(open_, high, low, bid_close, int(params["width"]), int(params["max_age"]))
        out = np.asarray(out, dtype=int)
    elif family == "hours":
        hours = _decision_hours(frame)
        if hours is None:
            return out
        out[((hours - int(params["start"])) % 24) < int(params["length"])] = 1
    elif family == "turn_of_month":
        days = _bar_days(frame)
        if days is None:
            return out
        dates = days.to_numpy(dtype="datetime64[D]")
        months = dates.astype("datetime64[M]")
        weekday = np.is_busday(dates)
        # Weekdays from the start of the month up to this date, and from this date to the end of the month.
        # Both come from the calendar alone, so they are known before the day begins.
        from_start = np.busday_count(months.astype("datetime64[D]"), dates) + 1
        to_end = np.busday_count(dates, (months + 1).astype("datetime64[D]"))
        out[weekday & ((to_end <= int(params["last"])) | (from_start <= int(params["first"])))] = 1
    elif family == "month_end_displace":
        days = _bar_days(frame)
        hours = _decision_hours(frame)
        if days is None or hours is None or not {"bid_h", "bid_l"} <= set(frame.columns):
            return out
        dates = days.to_numpy(dtype="datetime64[D]")
        months = dates.astype("datetime64[M]")
        weekday = np.is_busday(dates)
        from_start = np.busday_count(months.astype("datetime64[D]"), dates) + 1
        to_end = np.busday_count(dates, (months + 1).astype("datetime64[D]"))
        calendar = weekday & ((to_end <= int(params["last"])) | (from_start <= int(params["first"])))
        on_hour = hours == int(params["hour"])
        # Prior trading day's mid from its completed bid high and low; Sunday evening belongs to Monday.
        keys = np.busday_offset(dates, 0, roll="forward")
        ranges = pd.DataFrame({"day": keys, "high": frame["bid_h"].to_numpy(dtype=float), "low": frame["bid_l"].to_numpy(dtype=float)}).groupby("day").agg(high=("high", "max"), low=("low", "min"))
        prior_mid = ((ranges["high"] + ranges["low"]) / 2).shift(1).reindex(keys).to_numpy()
        before = np.concatenate([[close[0]], close[:-1]])
        true_range = np.maximum(frame["bid_h"].to_numpy(dtype=float) - frame["bid_l"].to_numpy(dtype=float),
                                np.maximum(np.abs(frame["bid_h"].to_numpy(dtype=float) - before), np.abs(frame["bid_l"].to_numpy(dtype=float) - before)))
        atr = pd.Series(true_range).rolling(14, min_periods=14).mean().to_numpy()
        limit = float(params["displace_tenths"]) / 10.0
        mask = calendar & on_hour
        if limit > 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                displaced = np.isfinite(prior_mid) & np.isfinite(atr) & (atr > 0) & (np.abs(close - prior_mid) / atr >= limit)
            mask = mask & displaced
        out[mask] = 1 if int(params["side"]) == 1 else -1
    elif family in ("model", "model_z"):
        column = f"pred_{int(params['model'])}" if family == "model" else f"z_{int(params['model'])}"
        if frame is None or column not in frame.columns:
            return out
        predicted = frame[column].to_numpy(dtype=float)
        level = float(params["threshold"]) / 100.0 if family == "model" else float(params["sigmas"]) / 10.0
        out[predicted >= level] = 1          # a bar with no prediction compares false and gives no signal
        out[predicted <= -level] = -1
    elif family == "tight_spread":
        if frame is None or not {"bid_c", "ask_c"} <= set(frame.columns):
            return out
        spread = frame["ask_c"].to_numpy(dtype=float) - frame["bid_c"].to_numpy(dtype=float)
        out[spread <= float(params["max_tenths"]) * 0.00001 + 1e-12] = 1
    elif family == "no_rollover":
        hours = _decision_hours(frame)
        if hours is None:
            return out
        margin = int(params["margin"])
        out[((hours - (21 - margin)) % 24) >= 2 + 2 * margin] = 1
    elif family in ("nth_weekday", "turn_of_quarter"):
        days = _bar_days(frame)
        if days is None:
            return out
        dates = days.to_numpy(dtype="datetime64[D]")
        months = dates.astype("datetime64[M]")
        month_number = months.astype(int) % 12 + 1
        if family == "nth_weekday":
            weekday = (dates.astype(int) + 3) % 7          # 1970-01-01 was a Thursday; Monday is 0
            day_of_month = (dates - months.astype("datetime64[D]")).astype(int) + 1
            out[(weekday == int(params["weekday"])) & ((day_of_month - 1) // 7 + 1 == int(params["nth"]))] = 1
        else:
            working = np.is_busday(dates)
            from_start = np.busday_count(months.astype("datetime64[D]"), dates) + 1
            to_end = np.busday_count(dates, (months + 1).astype("datetime64[D]"))
            closing = np.isin(month_number, (3, 6, 9, 12)) & (to_end <= int(params["last"]))
            opening = np.isin(month_number, (1, 4, 7, 10)) & (from_start <= int(params["first"]))
            out[working & (closing | opening)] = 1
    elif family == "partner_move":
        if frame is None or "gu_mid" not in frame.columns:
            return out
        other = pd.Series(frame["gu_mid"].to_numpy(dtype=float))
        move = (other - other.shift(int(params["lookback"]))).to_numpy()
        limit = float(params["threshold_pips"]) * 0.0001
        side = 1 if int(params["follow"]) == 1 else -1
        out[move > limit] = side
        out[move < -limit] = -side
    elif family in ("prev_week_break", "weekend_gap"):
        days = _bar_days(frame)
        if days is None or not {"bid_o", "bid_h", "bid_l"} <= set(frame.columns):
            return out
        # Sunday evening belongs to Monday; a trading week is named by its Monday.
        trading = np.busday_offset(days.to_numpy(dtype="datetime64[D]"), 0, roll="forward")
        weeks = trading - ((trading.astype(int) + 3) % 7).astype("timedelta64[D]")
        side = 1 if int(params["follow"]) == 1 else -1
        if family == "prev_week_break":
            ranges = pd.DataFrame({"week": weeks, "high": frame["bid_h"].to_numpy(dtype=float), "low": frame["bid_l"].to_numpy(dtype=float)}).groupby("week").agg(high=("high", "max"), low=("low", "min"))
            previous = ranges.shift(1)
            high = previous["high"].reindex(weeks).to_numpy()
            low = previous["low"].reindex(weeks).to_numpy()
            buffer = float(params["buffer_pips"]) * 0.0001
            out[close > high + buffer] = side
            out[close < low - buffer] = -side
        else:
            first = np.zeros(n, dtype=bool)
            first[1:] = weeks[1:] != weeks[:-1]
            gap = np.zeros(n)
            gap[1:] = frame["bid_o"].to_numpy(dtype=float)[1:] - close[:-1]
            limit = float(params["min_gap_pips"]) * 0.0001
            out[first & (gap >= limit)] = side
            out[first & (gap <= -limit)] = -side
    elif family == "prev_day_break":
        days = _bar_days(frame)
        if days is None or not {"bid_h", "bid_l"} <= set(frame.columns):
            return out
        # Sunday evening belongs to Monday's trading day, so Monday is compared with Friday and not with two hours of Sunday.
        keys = np.busday_offset(days.to_numpy(dtype="datetime64[D]"), 0, roll="forward")
        ranges = pd.DataFrame({"day": keys, "high": frame["bid_h"].to_numpy(dtype=float), "low": frame["bid_l"].to_numpy(dtype=float)}).groupby("day").agg(high=("high", "max"), low=("low", "min"))
        # The trading day before in the tape. Its range is complete before today's first bar.
        previous = ranges.shift(1)
        high = previous["high"].reindex(keys).to_numpy()
        low = previous["low"].reindex(keys).to_numpy()
        buffer = float(params["buffer_pips"]) * 0.0001
        side = 1 if int(params["follow"]) == 1 else -1
        out[close > high + buffer] = side
        out[close < low - buffer] = -side
    elif family == "session_range_break":
        days = _bar_days(frame)
        hours = _bar_hours(frame)
        start, length = int(params["start_hour"]), int(params["length"])
        if days is None or hours is None or start + length > 24 or not {"bid_h", "bid_l"} <= set(frame.columns):
            return out
        keys = days.to_numpy()
        inside = (hours >= start) & (hours < start + length)
        window = pd.DataFrame({"day": keys[inside], "high": frame["bid_h"].to_numpy(dtype=float)[inside], "low": frame["bid_l"].to_numpy(dtype=float)[inside]}).groupby("day").agg(high=("high", "max"), low=("low", "min"))
        high = window["high"].reindex(keys).to_numpy()
        low = window["low"].reindex(keys).to_numpy()
        # Only bars of the same day that closed after the window ended may act on its range.
        after = hours >= start + length
        buffer = float(params["buffer_pips"]) * 0.0001
        side = 1 if int(params["follow"]) == 1 else -1
        out[after & (close > high + buffer)] = side
        out[after & (close < low - buffer)] = -side
    elif family == "mtf":
        confirm = int(params["confirm"])
        slow = ema(close, max(confirm * 3, 2))
        fast = ema(close, confirm)
        out[(fast > slow) & np.isfinite(fast)] = 1
        out[(fast < slow) & np.isfinite(fast)] = -1
    elif family == "smt":
        if frame is None:
            return out
        if {"bid_l", "bid_h", "gu_low", "gu_high"} <= set(frame.columns):
            # The lookback parameter is the SMT window. It is computed here so
            # that two different lookbacks are two different signals.
            from atlas.atlas_core.features import range_break_smt_fast

            smt = range_break_smt_fast(
                frame["bid_l"].to_numpy(dtype=float),
                frame["gu_low"].to_numpy(dtype=float),
                frame["bid_h"].to_numpy(dtype=float),
                frame["gu_high"].to_numpy(dtype=float),
                int(params["lookback"]),
            )
            bull = smt["bull_a"].to_numpy(dtype=float)
            bear = smt["bear_a"].to_numpy(dtype=float)
        elif "smt_bull_a" in frame.columns:
            bull = frame["smt_bull_a"].to_numpy(dtype=float)
            bear = frame["smt_bear_a"].to_numpy(dtype=float)
        else:
            return out
        out[bull == 1] = 1
        out[bear == 1] = -1
    elif family == "triangle":
        if frame is None or "triangle_residual" not in frame.columns:
            return out
        lag = int(params["lag"])
        residual = pd.Series(frame["triangle_residual"].to_numpy(dtype=float)).shift(lag).to_numpy(dtype=float)
        limit = float(params["threshold"]) * 1e-5
        out[residual > limit] = -1
        out[residual < -limit] = 1
    elif family == "expr":
        if frame is None:
            return out
        from atlas.research_engine.expressions import registered_signal

        out = registered_signal(int(params["id"]), int(params["k"]), int(params["follow"]), frame)
    elif family == "pred":
        if frame is None or "close_time" not in frame.columns:
            return out
        from atlas.research_engine.learning import prediction_signal

        out = prediction_signal(int(params["id"]), int(params["k"]), int(params["follow"]), frame)
    else:
        raise SpecError(family)
    return out


def signal_directions(family: str, params: dict, frame: pd.DataFrame) -> np.ndarray:
    """Direction (-1, 0, +1) decided at the close of every bar of `frame`."""
    family_parts(family)
    return _directions(frame["bid_c"].to_numpy(dtype=float), family, params, frame)


def compile_intents(
    family: str,
    params: dict,
    close,
    times,
    *,
    calendar: dict | None = None,
    timeframe: str = "M5",
    frame: pd.DataFrame | None = None,
    stop_distance: str = "0.001",
    target_distance: str = "0.002",
    hold_minutes: int = 30,
    allow_combinations: bool = False,
) -> list[OrderIntent]:
    timeframe = assert_research_timeframe(timeframe)
    validate_params(family, params, allow_combinations=allow_combinations, calendar=calendar)
    eligibility = CalendarEligibility(**(calendar or {}))
    directions = _directions(np.asarray(close, dtype=float), family, params, frame)
    strategy_id = candidate_id(family, timeframe, params, calendar)
    intents = []
    for stamp, direction in zip(times, directions):
        when = stamp.to_pydatetime() if hasattr(stamp, "to_pydatetime") else stamp
        allowed = eligibility.allows(when)
        emitted = int(direction) if allowed else 0
        if emitted == 0:
            continue
        intents.append(
            OrderIntent(
                decision_time=when,
                instrument="EUR_USD",
                direction=emitted,
                stop_distance=Decimal(stop_distance),
                target_distance=Decimal(target_distance),
                max_holding=timedelta(minutes=hold_minutes),
                strategy_id=strategy_id,
                model_id=family,
                timeframe=timeframe,
            )
        )
    return intents


def _calendar_mask(times, calendar: dict | None) -> np.ndarray:
    count = len(times)
    if not calendar:
        return np.ones(count, dtype=bool)
    eligibility = CalendarEligibility(**calendar)
    stamps = pd.to_datetime(pd.Series(list(times) if not isinstance(times, pd.Series) else times), utc=True)
    mask = np.ones(count, dtype=bool)
    if eligibility.month is not None:
        mask &= stamps.dt.month.to_numpy() == eligibility.month
    if eligibility.weekday is not None:
        mask &= stamps.dt.day_of_week.to_numpy() == eligibility.weekday
    if eligibility.hour is not None:
        mask &= stamps.dt.hour.to_numpy() == eligibility.hour
    if eligibility.session is not None:
        from atlas.atlas_core.calendar import SESSIONS

        tz_name, start_hour, end_hour = SESSIONS[eligibility.session]
        local_hour = stamps.dt.tz_convert(tz_name).dt.hour.to_numpy()
        mask &= (local_hour >= start_hour) & (local_hour < end_hour)
    return mask


def apply_direction_mode(directions: np.ndarray, direction_mode: str | None) -> np.ndarray:
    """Drop the side a long-only or short-only candidate does not trade."""
    mode = direction_mode or "both"
    if mode not in DIRECTION_MODES:
        raise SpecError(f"unknown direction mode {mode}")
    out = np.array(directions, dtype=int, copy=True)
    if mode == "long":
        out[out < 0] = 0
    elif mode == "short":
        out[out > 0] = 0
    return out


def thin_entries(directions: np.ndarray, stamp_ns: np.ndarray, hold_minutes: int) -> np.ndarray:
    """Indices that become orders.

    A new order is kept when the direction changes or when the previous order is
    old enough to have exited on time. This is the entry rule of every family.
    """
    hold_ns = int(hold_minutes) * 60 * 1_000_000_000
    kept = []
    last_direction = 0
    last_ns = None
    for index in np.flatnonzero(directions).tolist():
        direction = int(directions[index])
        instant = int(stamp_ns[index])
        if direction != last_direction or last_ns is None or instant >= last_ns + hold_ns:
            kept.append(index)
            last_direction = direction
            last_ns = instant
    return np.asarray(kept, dtype=np.int64)


def intents_at(
    indices,
    directions: np.ndarray,
    stamp_ns: np.ndarray,
    *,
    execution: dict,
    hold_minutes: int,
    strategy_id: str,
    model_id: str,
    timeframe: str,
    instrument: str = "EUR_USD",
    stop_prices=None,
) -> list[OrderIntent]:
    """Orders for the kept indices. Stop and target come from one execution template.

    `stop_prices`, when given, holds a stop distance in price units for every bar
    (a stop sized to the recent range). The target is then the template's
    reward-to-risk multiple of that bar's stop.
    """
    timeframe = assert_research_timeframe(timeframe)
    stop = Decimal(execution["stop"])
    target = Decimal(execution["target"])
    hold = timedelta(minutes=int(hold_minutes))
    if stop_prices is not None:
        ratio = Decimal(str(execution["reward_risk"]))
        tick = Decimal("0.00001")
        orders = []
        for index in np.asarray(indices, dtype=np.int64).tolist():
            distance = Decimal(f"{float(stop_prices[index]):.5f}")
            orders.append(
                OrderIntent(
                    decision_time=from_ns(int(stamp_ns[index])),
                    instrument=instrument,
                    direction=int(directions[index]),
                    stop_distance=distance,
                    target_distance=(distance * ratio).quantize(tick),
                    max_holding=hold,
                    strategy_id=strategy_id,
                    model_id=model_id,
                    timeframe=timeframe,
                )
            )
        return orders
    return [
        OrderIntent(
            decision_time=from_ns(int(stamp_ns[index])),
            instrument=instrument,
            direction=int(directions[index]),
            stop_distance=stop,
            target_distance=target,
            max_holding=hold,
            strategy_id=strategy_id,
            model_id=model_id,
            timeframe=timeframe,
        )
        for index in np.asarray(indices, dtype=np.int64).tolist()
    ]


def stamps_to_ns(times) -> np.ndarray:
    """Decision times as integer nanoseconds since the epoch, at microsecond precision."""
    stamps = pd.to_datetime(times if isinstance(times, pd.Series) else pd.Series(list(times)), utc=True)
    values = stamps.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return (values // 1000) * 1000


def fold_intents(
    family: str,
    params: dict,
    close,
    times,
    *,
    test_start,
    test_end,
    calendar: dict | None = None,
    timeframe: str = "M5",
    frame: pd.DataFrame | None = None,
    stop_distance: str = "0.001",
    target_distance: str = "0.002",
    hold_minutes: int = 30,
    execution: dict | None = None,
    direction_mode: str | None = None,
    strategy_id: str | None = None,
) -> list[OrderIntent]:
    """Orders of one family inside one test window.

    `times` are the decision times (bar closes) of the strategy timeframe. When
    `execution` is given it is the only source of the stop and the target.
    """
    timeframe = assert_research_timeframe(timeframe)
    validate_params(family, params, calendar=calendar)
    if execution is None:
        execution = {"stop": stop_distance, "target": target_distance}
    directions = _directions(np.asarray(close, dtype=float), family, params, frame)
    directions = apply_direction_mode(directions, direction_mode)
    directions[~_calendar_mask(times, calendar)] = 0
    stamp_ns = stamps_to_ns(times)
    inside = (stamp_ns >= stamps_to_ns([test_start])[0]) & (stamp_ns <= stamps_to_ns([test_end])[0])
    directions[~inside] = 0
    if strategy_id is None:
        strategy_id = candidate_id(family, timeframe, params, calendar, execution=execution, direction_mode=direction_mode)
    kept = thin_entries(directions, stamp_ns, hold_minutes)
    return intents_at(
        kept,
        directions,
        stamp_ns,
        execution=execution,
        hold_minutes=hold_minutes,
        strategy_id=strategy_id,
        model_id=family,
        timeframe=timeframe,
    )
