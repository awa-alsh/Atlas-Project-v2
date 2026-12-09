"""Causal single-target features shared by both research engines.

Inputs are joined on availability time. A higher-timeframe bar is visible only
after it closes. Auxiliary values are backward-as-of joins with an explicit
freshness bound. Missing required inputs abstain; they are not zero-filled.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from atlas.atlas_core.calendar import SESSIONS, in_session
from atlas.atlas_core.instruments import EXECUTION_INSTRUMENT, RESEARCH_INSTRUMENTS

INSTRUMENT_ORDER = RESEARCH_INSTRUMENTS


def log_return(close, periods: int = 1) -> np.ndarray:
    values = np.asarray(close, dtype=float)
    out = np.full(values.shape[0], np.nan)
    if periods < 1:
        raise ValueError("return periods must be positive")
    if values.shape[0] <= periods:
        return out
    previous = values[:-periods]
    current = values[periods:]
    good = np.isfinite(previous) & np.isfinite(current) & (previous > 0) & (current > 0)
    computed = np.log(current) - np.log(previous)
    out[periods:] = np.where(good, computed, np.nan)
    return out


def rolling_stat(values, window: int, kind: str) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    rolled = series.rolling(window, min_periods=window)
    if kind == "mean":
        return rolled.mean().to_numpy()
    if kind == "std":
        return rolled.std(ddof=0).to_numpy()
    if kind == "max":
        return rolled.max().to_numpy()
    if kind == "min":
        return rolled.min().to_numpy()
    raise ValueError(kind)


def range_break_smt(low_a, low_b, high_a, high_b, lookback: int, tolerance: float = 0.0) -> pd.DataFrame:
    """Mechanical SMT. The current bar is excluded from its own prior extreme.

    Bullish: one series breaks its prior low and the other does not.
    Bearish: one series breaks its prior high and the other does not.
    Ties are not breaks. Missing lookback bars leave a null, not a false.
    """
    if lookback < 1:
        raise ValueError("lookback must be positive")
    low_a = np.asarray(low_a, dtype=float)
    low_b = np.asarray(low_b, dtype=float)
    high_a = np.asarray(high_a, dtype=float)
    high_b = np.asarray(high_b, dtype=float)
    n = len(low_a)
    columns = {
        "valid": np.zeros(n, dtype=bool),
        "bull_a": np.full(n, np.nan),
        "bull_b": np.full(n, np.nan),
        "bear_a": np.full(n, np.nan),
        "bear_b": np.full(n, np.nan),
    }
    for i in range(lookback, n):
        window = slice(i - lookback, i)
        pack = (low_a[window], low_b[window], high_a[window], high_b[window], low_a[i : i + 1], low_b[i : i + 1], high_a[i : i + 1], high_b[i : i + 1])
        if any(not np.isfinite(chunk).all() for chunk in pack):
            continue
        columns["valid"][i] = True
        a_low = low_a[i] < np.min(low_a[window]) - tolerance
        b_low = low_b[i] < np.min(low_b[window]) - tolerance
        a_high = high_a[i] > np.max(high_a[window]) + tolerance
        b_high = high_b[i] > np.max(high_b[window]) + tolerance
        columns["bull_a"][i] = float(a_low and not b_low)
        columns["bull_b"][i] = float(b_low and not a_low)
        columns["bear_a"][i] = float(a_high and not b_high)
        columns["bear_b"][i] = float(b_high and not a_high)
    return pd.DataFrame(columns)


def range_break_smt_fast(low_a, low_b, high_a, high_b, lookback: int, tolerance: float = 0.0) -> pd.DataFrame:
    """Vectorised `range_break_smt`. Same columns and the same values, bar for bar.

    The prior extreme of bar i is taken over bars i-lookback .. i-1, so the
    current bar is still excluded. A window with a missing bar stays null.
    """
    if lookback < 1:
        raise ValueError("lookback must be positive")
    def clean(values) -> pd.Series:
        array = np.asarray(values, dtype=float).copy()
        array[~np.isfinite(array)] = np.nan
        return pd.Series(array)

    series = {"low_a": clean(low_a), "low_b": clean(low_b), "high_a": clean(high_a), "high_b": clean(high_b)}
    prior = {}
    for name, values in series.items():
        window = values.shift(1).rolling(lookback, min_periods=lookback)
        prior[name] = (window.min() if name.startswith("low") else window.max()).to_numpy()
    current = {name: values.to_numpy() for name, values in series.items()}
    valid = np.ones(len(current["low_a"]), dtype=bool)
    for name in series:
        valid &= np.isfinite(prior[name]) & np.isfinite(current[name])
    with np.errstate(invalid="ignore"):
        a_low = current["low_a"] < prior["low_a"] - tolerance
        b_low = current["low_b"] < prior["low_b"] - tolerance
        a_high = current["high_a"] > prior["high_a"] + tolerance
        b_high = current["high_b"] > prior["high_b"] + tolerance

    def flag(mask: np.ndarray) -> np.ndarray:
        return np.where(valid, mask.astype(float), np.nan)

    return pd.DataFrame(
        {
            "valid": valid,
            "bull_a": flag(a_low & ~b_low),
            "bull_b": flag(b_low & ~a_low),
            "bear_a": flag(a_high & ~b_high),
            "bear_b": flag(b_high & ~a_high),
        }
    )


def confirmed_pivot_low(lows, k: int) -> tuple[np.ndarray, np.ndarray]:
    """A k-bar pivot is stored at the confirmation bar i+k, never at i."""
    values = np.asarray(lows, dtype=float)
    confirmed = np.full(values.shape[0], np.nan)
    origin = np.full(values.shape[0], -1, dtype=int)
    if k < 1:
        raise ValueError("pivot width must be positive")
    for i in range(k, len(values) - k):
        left = values[i - k : i]
        right = values[i + 1 : i + k + 1]
        if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(values[i])):
            continue
        if np.all(values[i] < left) and np.all(values[i] < right):
            confirmed[i + k] = values[i]
            origin[i + k] = i
    return confirmed, origin


def pivot_smt_bullish(lows_a, lows_b, k: int) -> np.ndarray:
    """1 when A's confirmed pivot low is lower than its previous and B's is not.

    The flag is written on the later of the two confirmation bars.
    """
    conf_a, _ = confirmed_pivot_low(lows_a, k)
    conf_b, _ = confirmed_pivot_low(lows_b, k)
    n = len(conf_a)
    signal = np.full(n, np.nan)
    last_a = []
    last_b = []
    for i in range(n):
        if np.isfinite(conf_a[i]):
            last_a.append(conf_a[i])
        if np.isfinite(conf_b[i]):
            last_b.append(conf_b[i])
        if len(last_a) >= 2 and len(last_b) >= 2 and (np.isfinite(conf_a[i]) or np.isfinite(conf_b[i])):
            a_lower = last_a[-1] < last_a[-2]
            b_lower = last_b[-1] < last_b[-2]
            signal[i] = float(a_lower and not b_lower)
    return signal


def triangle_residual(eur_usd, gbp_usd, eur_gbp) -> np.ndarray:
    """log(EUR_USD) - log(GBP_USD) - log(EUR_GBP) from aligned completed mids.

    Exact crossed quotes produce a numerical zero. A nonzero residual is a
    diagnostic of asynchronous quotes, spread or rounding, not an arbitrage.
    """
    eu = np.asarray(eur_usd, dtype=float)
    gu = np.asarray(gbp_usd, dtype=float)
    eg = np.asarray(eur_gbp, dtype=float)
    out = np.full(eu.shape[0], np.nan)
    good = np.isfinite(eu) & np.isfinite(gu) & np.isfinite(eg) & (eu > 0) & (gu > 0) & (eg > 0)
    out[good] = np.log(eu[good]) - np.log(gu[good]) - np.log(eg[good])
    return out


def _completed(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "complete" in out.columns:
        out = out[out["complete"].astype(bool)]
    out["close_time"] = pd.to_datetime(out["close_time"], utc=True)
    out = out.sort_values("close_time").drop_duplicates("close_time", keep="last")
    return out.reset_index(drop=True)


def _asof_column(decisions: pd.Series, other: pd.DataFrame, column: str, freshness: pd.Timedelta, name: str) -> pd.Series:
    if other is None or other.empty or column not in other.columns:
        return pd.Series(np.nan, index=decisions.index, name=name)
    right = other[["close_time"]].copy()
    right[name] = other[column].to_numpy()
    right = right.sort_values("close_time")
    left = pd.DataFrame({"close_time": decisions.to_numpy()})
    merged = pd.merge_asof(left, right, on="close_time", direction="backward", tolerance=freshness)
    return merged[name]


def build_windows(values: np.ndarray, lookback: int) -> np.ndarray:
    """Window ending at t uses rows [t-lookback+1, t] only."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    n, width = array.shape
    out = np.full((n, lookback, width), np.nan)
    if lookback < 1:
        raise ValueError("lookback must be positive")
    for i in range(lookback - 1, n):
        out[i] = array[i - lookback + 1 : i + 1]
    return out


def build_research_frame(
    candles: dict[str, pd.DataFrame],
    *,
    higher: dict | None = None,
    required_instruments: tuple[str, ...] = (EXECUTION_INSTRUMENT,),
    freshness: timedelta | pd.Timedelta = timedelta(minutes=2),
    include_smt: bool = False,
    include_triangle: bool = False,
    smt_lookback: int = 5,
    smt_tolerance: float = 0.0,
    corr_window: int = 8,
    return_periods: int = 1,
    signal_instrument: str = EXECUTION_INSTRUMENT,
) -> pd.DataFrame:
    if signal_instrument not in candles:
        raise KeyError(f"missing signal instrument {signal_instrument}")
    fresh = pd.Timedelta(freshness)
    primary = _completed(candles[signal_instrument])
    frame = pd.DataFrame({"decision_time": primary["close_time"].to_numpy()})
    frame["instrument_order"] = ",".join(INSTRUMENT_ORDER)
    mid = primary["mid_c"].astype(float) if "mid_c" in primary.columns else (primary["bid_c"].astype(float) + primary["ask_c"].astype(float)) / 2
    frame["ret"] = log_return(mid.to_numpy(), return_periods)
    frame["spread"] = (primary["ask_c"].astype(float) - primary["bid_c"].astype(float)).to_numpy()
    frame["volume"] = primary["volume"].astype(float).to_numpy() if "volume" in primary.columns else np.nan
    frame["eu_low"] = primary["bid_l"].astype(float).to_numpy() if "bid_l" in primary.columns else mid.to_numpy()
    frame["eu_high"] = primary["bid_h"].astype(float).to_numpy() if "bid_h" in primary.columns else mid.to_numpy()
    frame["eu_mid"] = mid.to_numpy()
    gap = primary["unexpected_gap"].astype(bool).to_numpy() if "unexpected_gap" in primary.columns else np.zeros(len(primary), dtype=bool)
    blocked = pd.Series(gap).rolling(max(return_periods, smt_lookback, corr_window), min_periods=1).max().fillna(0).to_numpy() > 0
    frame["window_blocked"] = blocked

    prepared = {name: _completed(data) for name, data in candles.items()}
    for instrument in INSTRUMENT_ORDER:
        prefix = {"EUR_USD": "eu", "GBP_USD": "gu", "EUR_GBP": "eg"}[instrument]
        other = prepared.get(instrument)
        if instrument == signal_instrument:
            frame[f"avail_{instrument}"] = 1
            continue
        if other is None:
            frame[f"{prefix}_mid"] = np.nan
            frame[f"{prefix}_low"] = np.nan
            frame[f"{prefix}_high"] = np.nan
            frame[f"{prefix}_ret"] = np.nan
            frame[f"avail_{instrument}"] = 0
            frame[f"src_close_{instrument}"] = pd.NaT
            continue
        mid_col = "mid_c" if "mid_c" in other.columns else None
        work = other.copy()
        if mid_col is None:
            work["mid_c"] = (work["bid_c"].astype(float) + work["ask_c"].astype(float)) / 2
        else:
            work["mid_c"] = work["mid_c"].astype(float)
        work["low_c"] = work["bid_l"].astype(float) if "bid_l" in work.columns else work["mid_c"]
        work["high_c"] = work["bid_h"].astype(float) if "bid_h" in work.columns else work["mid_c"]
        frame[f"{prefix}_mid"] = _asof_column(frame["decision_time"], work, "mid_c", fresh, f"{prefix}_mid").to_numpy()
        frame[f"{prefix}_low"] = _asof_column(frame["decision_time"], work, "low_c", fresh, f"{prefix}_low").to_numpy()
        frame[f"{prefix}_high"] = _asof_column(frame["decision_time"], work, "high_c", fresh, f"{prefix}_high").to_numpy()
        frame[f"src_close_{instrument}"] = _asof_column(frame["decision_time"], work, "close_time", fresh, "src").to_numpy()
        frame[f"avail_{instrument}"] = frame[f"{prefix}_mid"].notna().astype(int)
        frame[f"{prefix}_ret"] = log_return(frame[f"{prefix}_mid"].to_numpy(), return_periods)

    if "gu_ret" in frame.columns:
        frame["rel_mom_eu_gu"] = frame["ret"] - frame["gu_ret"]
        vol_eu = pd.Series(frame["ret"]).rolling(corr_window, min_periods=corr_window).std(ddof=0)
        vol_gu = pd.Series(frame["gu_ret"]).rolling(corr_window, min_periods=corr_window).std(ddof=0)
        frame["vol_ratio_eu_gu"] = (vol_eu / vol_gu.replace(0, np.nan)).to_numpy()
        frame["corr_eu_gu"] = pd.Series(frame["ret"]).rolling(corr_window, min_periods=corr_window).corr(pd.Series(frame["gu_ret"])).to_numpy()
    else:
        frame["rel_mom_eu_gu"] = np.nan
        frame["vol_ratio_eu_gu"] = np.nan
        frame["corr_eu_gu"] = np.nan

    if include_triangle:
        def _series(name):
            if name not in frame.columns:
                return np.full(len(frame), np.nan)
            return frame[name].to_numpy(dtype=float)

        residual = triangle_residual(_series("eu_mid"), _series("gu_mid"), _series("eg_mid"))
        frame["triangle_residual"] = residual
        frame["triangle_residual_lag1"] = pd.Series(residual).shift(1).to_numpy()
    else:
        frame["triangle_residual"] = np.nan
        frame["triangle_residual_lag1"] = np.nan

    if include_smt:
        smt = range_break_smt(
            frame["eu_low"].to_numpy(),
            frame["gu_low"].to_numpy() if "gu_low" in frame.columns else np.full(len(frame), np.nan),
            frame["eu_high"].to_numpy(),
            frame["gu_high"].to_numpy() if "gu_high" in frame.columns else np.full(len(frame), np.nan),
            smt_lookback,
            smt_tolerance,
        )
        for column in ("bull_a", "bull_b", "bear_a", "bear_b"):
            frame[f"smt_{column}"] = smt[column].to_numpy()
        frame["smt_valid"] = smt["valid"].to_numpy()
    else:
        for column in ("bull_a", "bull_b", "bear_a", "bear_b"):
            frame[f"smt_{column}"] = np.nan
        frame["smt_valid"] = False

    if higher:
        for (instrument, granularity), bars in higher.items():
            done = _completed(bars)
            if "mid_c" not in done.columns:
                done["mid_c"] = (done["bid_c"].astype(float) + done["ask_c"].astype(float)) / 2
            else:
                done["mid_c"] = done["mid_c"].astype(float)
            done["htf_ret"] = log_return(done["mid_c"].to_numpy(), 1)
            name = f"htf_{instrument}_{granularity}_ret"
            # No freshness cap beyond "already closed": tolerance is omitted by using a wide bound
            # equal to the caller's freshness only when it is long enough for that bar.
            wide = pd.Timedelta(days=14)
            frame[name] = _asof_column(frame["decision_time"], done, "htf_ret", wide, name).to_numpy()
            frame[f"htf_{instrument}_{granularity}_src"] = _asof_column(frame["decision_time"], done, "close_time", wide, "src").to_numpy()

    decisions = pd.to_datetime(frame["decision_time"], utc=True)
    frame["utc_month"] = decisions.dt.month
    frame["utc_weekday"] = decisions.dt.day_of_week
    frame["utc_hour"] = decisions.dt.hour
    for session in SESSIONS:
        frame[f"session_{session}"] = [int(in_session(ts.to_pydatetime(), session)) for ts in decisions]

    reasons = []
    abstain = []
    for i, row in frame.iterrows():
        reason = []
        if bool(row["window_blocked"]):
            reason.append("blocked_window")
        for instrument in required_instruments:
            if int(row.get(f"avail_{instrument}", 0)) != 1:
                reason.append(f"missing:{instrument}")
        if include_smt and not bool(row["smt_valid"]):
            reason.append("smt_unavailable")
        if include_triangle and not np.isfinite(row["triangle_residual"]):
            reason.append("triangle_unavailable")
        abstain.append(bool(reason))
        reasons.append("|".join(reason))
    frame["abstain"] = abstain
    frame["abstain_reason"] = reasons
    frame.attrs["instrument_order"] = INSTRUMENT_ORDER
    frame.attrs["signal_instrument"] = signal_instrument
    return frame
