"""Causal indicator operators. Windows end at the current completed bar."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(values, window: int) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=float)).rolling(window, min_periods=window).mean().to_numpy()


def ema(values, window: int) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=float)).ewm(span=window, adjust=False, min_periods=window).mean().to_numpy()


def _wilder_tail_python(gain, loss, period, avg_gain, avg_loss, out):
    for i in range(period + 1, len(gain)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
        if avg_loss == 0:
            out[i] = 100.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


try:  # The recursion is the same arithmetic in the same order; numba only removes the interpreter.
    from numba import njit

    _wilder_tail = njit(cache=True)(_wilder_tail_python)
except Exception:  # pragma: no cover - numba is a pinned dependency
    _wilder_tail = _wilder_tail_python


def wilder_rsi(close, period: int, *, reference: bool = False) -> np.ndarray:
    """Wilder RSI. `reference=True` runs the plain Python recursion for parity tests."""
    values = np.asarray(close, dtype=float)
    out = np.full(len(values), np.nan)
    if period < 1 or len(values) <= period:
        return out
    delta = np.diff(values, prepend=values[0])
    delta[0] = 0.0
    gain = np.clip(delta, 0, None)
    loss = np.clip(-delta, 0, None)
    avg_gain = float(gain[1 : period + 1].mean())
    avg_loss = float(loss[1 : period + 1].mean())
    if avg_loss == 0:
        out[period] = 100.0
    else:
        out[period] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    tail = _wilder_tail_python if reference else _wilder_tail
    return tail(gain, loss, int(period), avg_gain, avg_loss, out)


def rolling_zscore(values, window: int) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0).replace(0, np.nan)
    return ((series - mean) / std).to_numpy()
