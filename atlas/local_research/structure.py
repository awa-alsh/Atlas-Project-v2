"""Price-structure signals: swings, sweeps, fair value gaps, order blocks (ATLAS_MASTER_SPEC.md V1.5.12).

Every function reads completed bars only and decides at bar i from bars up to
and including i. A swing is only known `width` bars after it happened, and it
is used only from then on. A zone (a gap or a block) can be entered only on a
bar after the one that created it, and only once.

Prices are bid prices. Distances are given in price units.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def swing_levels(high, low, width):
    """The most recent confirmed swing high and swing low at every bar.

    Bar j is a swing high when its high is above the highs of the `width` bars
    before it and not below the highs of the `width` bars after it. It is
    confirmed, and first used, at bar j + width. NaN until the first one.
    """
    n = len(high)
    last_high = np.full(n, np.nan)
    last_low = np.full(n, np.nan)
    current_high = np.nan
    current_low = np.nan
    for i in range(n):
        j = i - width
        if j >= width:
            is_high = True
            is_low = True
            for k in range(1, width + 1):
                if not (high[j] > high[j - k] and high[j] >= high[j + k]):
                    is_high = False
                if not (low[j] < low[j - k] and low[j] <= low[j + k]):
                    is_low = False
            if is_high:
                current_high = high[j]
            if is_low:
                current_low = low[j]
        last_high[i] = current_high
        last_low[i] = current_low
    return last_high, last_low


@njit(cache=True)
def swing_break(high, low, close, width, follow):
    """Break of structure: the close crosses beyond the last confirmed swing high or low.

    `follow` 1 trades with the break, 0 against it. One signal on the bar of the cross.
    """
    n = len(close)
    out = np.zeros(n, dtype=np.int64)
    last_high, last_low = swing_levels(high, low, width)
    side = 1 if follow == 1 else -1
    for i in range(1, n):
        level = last_high[i]
        if level == level and close[i] > level and close[i - 1] <= level:
            out[i] = side
        level = last_low[i]
        if level == level and close[i] < level and close[i - 1] >= level:
            out[i] = -side if out[i] == 0 else 0
    return out


@njit(cache=True)
def liquidity_sweep(high, low, close, width):
    """A sweep: the bar trades beyond the last confirmed swing and closes back inside it.

    Above a swing high and back below it: sell. Below a swing low and back above it: buy.
    """
    n = len(close)
    out = np.zeros(n, dtype=np.int64)
    last_high, last_low = swing_levels(high, low, width)
    for i in range(n):
        up = last_high[i] == last_high[i] and high[i] > last_high[i] and close[i] < last_high[i]
        down = last_low[i] == last_low[i] and low[i] < last_low[i] and close[i] > last_low[i]
        if up and not down:
            out[i] = -1
        elif down and not up:
            out[i] = 1
    return out


@njit(cache=True)
def fair_value_gap(high, low, close, min_gap, max_age, retest):
    """Fair value gap: three bars where the third does not overlap the first.

    Rising gap: low[i] is above high[i-2] by at least `min_gap`. The gap is the
    space between them. Falling gap: the mirror image.

    `retest` 0: trade with the gap on the bar that completes it.
    `retest` 1: trade with the gap the first time a later bar comes back into
    it, within `max_age` bars. A gap that a bar closes through is dropped.
    Only the latest gap of each side is kept.
    """
    n = len(close)
    out = np.zeros(n, dtype=np.int64)
    bull_top = 0.0
    bull_bottom = 0.0
    bull_at = -1
    bear_top = 0.0
    bear_bottom = 0.0
    bear_at = -1
    for i in range(2, n):
        if retest == 1:
            buy = False
            sell = False
            if bull_at >= 0:
                if i - bull_at > max_age or close[i] < bull_bottom:
                    bull_at = -1
                elif low[i] <= bull_top:
                    buy = True
                    bull_at = -1
            if bear_at >= 0:
                if i - bear_at > max_age or close[i] > bear_top:
                    bear_at = -1
                elif high[i] >= bear_bottom:
                    sell = True
                    bear_at = -1
            if buy and not sell:
                out[i] = 1
            elif sell and not buy:
                out[i] = -1
        rising = low[i] - high[i - 2] >= min_gap and low[i] > high[i - 2]
        falling = low[i - 2] - high[i] >= min_gap and low[i - 2] > high[i]
        if rising:
            if retest == 1:
                bull_top = low[i]
                bull_bottom = high[i - 2]
                bull_at = i
            else:
                out[i] = 1
        if falling:
            if retest == 1:
                bear_top = low[i - 2]
                bear_bottom = high[i]
                bear_at = i
            else:
                out[i] = -1 if out[i] == 0 else 0
    return out


@njit(cache=True)
def order_block(open_, high, low, close, width, max_age):
    """Order block: the last opposite candle before a break of structure, traded when price returns to it.

    When the close breaks above the last confirmed swing high, the most recent
    down candle before that bar becomes a buy zone (its low to its high). The
    first later bar that trades back into the zone, within `max_age` bars, is a
    buy. A close below the zone drops it. Sell zones are the mirror image. Only
    the latest zone of each side is kept.
    """
    n = len(close)
    out = np.zeros(n, dtype=np.int64)
    last_high, last_low = swing_levels(high, low, width)
    last_down = -1
    last_up = -1
    bull_top = 0.0
    bull_bottom = 0.0
    bull_at = -1
    bear_top = 0.0
    bear_bottom = 0.0
    bear_at = -1
    for i in range(1, n):
        buy = False
        sell = False
        if bull_at >= 0:
            if i - bull_at > max_age or close[i] < bull_bottom:
                bull_at = -1
            elif low[i] <= bull_top:
                buy = True
                bull_at = -1
        if bear_at >= 0:
            if i - bear_at > max_age or close[i] > bear_top:
                bear_at = -1
            elif high[i] >= bear_bottom:
                sell = True
                bear_at = -1
        if buy and not sell:
            out[i] = 1
        elif sell and not buy:
            out[i] = -1
        level = last_high[i]
        if level == level and close[i] > level and close[i - 1] <= level and last_down >= 0:
            bull_top = high[last_down]
            bull_bottom = low[last_down]
            bull_at = i
        level = last_low[i]
        if level == level and close[i] < level and close[i - 1] >= level and last_up >= 0:
            bear_top = high[last_up]
            bear_bottom = low[last_up]
            bear_at = i
        if close[i] < open_[i]:
            last_down = i
        elif close[i] > open_[i]:
            last_up = i
    return out


def bars(frame):
    """Bid open, high, low and close of a frame as float arrays, or None when a column is missing."""
    if frame is None or not {"bid_o", "bid_h", "bid_l", "bid_c"} <= set(frame.columns):
        return None
    return tuple(np.ascontiguousarray(frame[name].to_numpy(dtype=np.float64)) for name in ("bid_o", "bid_h", "bid_l", "bid_c"))
