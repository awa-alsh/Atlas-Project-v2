"""V1.5.12: swings, break of structure, liquidity sweeps, fair value gaps and order blocks.

Hand-built bars with known answers, and a check that no signal uses a later bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from atlas.local_research import structure
from atlas.local_research.autoscreen import FOCI, backlog_ideas, building_blocks, parse_idea
from atlas.local_research.dsl import FILTER_FAMILIES, SCREEN_FAMILIES, SEARCH_FAMILIES, signal_directions
from atlas.local_research.evaluate import make_candidate

BLOCKS = ("swing_break", "liquidity_sweep", "fvg", "order_block")


def _a(*values):
    return np.asarray(values, dtype=np.float64)


def test_a_swing_is_known_only_after_the_bars_that_confirm_it():
    high = _a(1, 2, 5, 3, 2, 4, 6, 3, 2, 1)
    low = _a(5, 4, 1, 3, 4, 3, 2, 4, 5, 6)
    last_high, last_low = structure.swing_levels(high, low, 2)
    # The swing high of 5 at bar 2 needs bars 3 and 4 to confirm it: first known at bar 4. The 6 at bar 6: at bar 8.
    assert np.isnan(last_high[:4]).all() and last_high[4:8].tolist() == [5, 5, 5, 5] and last_high[8:].tolist() == [6, 6]
    assert np.isnan(last_low[:4]).all() and last_low[4:8].tolist() == [1, 1, 1, 1] and last_low[8:].tolist() == [2, 2]
    # A wider swing needs more bars on each side: nothing qualifies here with five.
    assert np.isnan(structure.swing_levels(high, low, 5)[0]).all()


def test_break_of_structure_and_liquidity_sweep():
    high = _a(10.0, 12.0, 11.0, 11.5, 13.0, 12.5)
    low = high - 1.5
    close = _a(9.5, 11.5, 10.5, 11.2, 12.8, 12.2)
    # The swing high of 12 (bar 1) is known from bar 2. Bar 4 closes above it: the break.
    assert structure.swing_break(high, low, close, 1, 1).tolist() == [0, 0, 0, 0, 1, 0]
    assert structure.swing_break(high, low, close, 1, 0).tolist() == [0, 0, 0, 0, -1, 0]
    assert structure.liquidity_sweep(high, low, close, 1).tolist() == [0, 0, 0, 0, 0, 0]      # it closed above: a break, not a sweep
    # The same bar trading above 12 but closing back below it is a sweep: sell.
    swept = _a(9.5, 11.5, 10.5, 11.2, 11.8, 11.6)
    assert structure.liquidity_sweep(high, low, swept, 1).tolist() == [0, 0, 0, 0, -1, 0]
    assert structure.swing_break(high, low, swept, 1, 1).tolist() == [0, 0, 0, 0, 0, 0]
    # Mirror image: below a swing low and back above it is a buy.
    assert structure.liquidity_sweep(-low, -high, -swept, 1).tolist() == [0, 0, 0, 0, 1, 0]
    assert structure.swing_break(-low, -high, -close, 1, 1).tolist() == [0, 0, 0, 0, -1, 0]


def test_fair_value_gap_forms_and_is_retested_once():
    pip = 0.0001
    high = _a(1.1000, 1.1020, 1.1030, 1.1035, 1.1015, 1.1012)
    low = _a(1.0990, 1.0995, 1.1008, 1.1012, 1.1005, 1.1003)
    close = _a(1.0995, 1.1015, 1.1025, 1.1030, 1.1010, 1.1008)
    # Bar 2's low (1.1008) is 8 pips above bar 0's high (1.1000): a rising gap from 1.1000 to 1.1008.
    assert structure.fair_value_gap(high, low, close, 5 * pip, 50, 0).tolist() == [0, 0, 1, 0, 0, 0]
    assert structure.fair_value_gap(high, low, close, 10 * pip, 50, 0).tolist() == [0, 0, 0, 0, 0, 0]      # too small a gap
    # Retest: bar 3 stays above the gap; bar 4 comes back into it: buy, once. Bar 5 dips in again: nothing.
    assert structure.fair_value_gap(high, low, close, 5 * pip, 50, 1).tolist() == [0, 0, 0, 0, 1, 0]
    # Too old by the time price returns.
    assert structure.fair_value_gap(high, low, close, 5 * pip, 1, 1).tolist() == [0, 0, 0, 0, 0, 0]
    # A bar that closes through the gap drops it; the later return is not a buy.
    through = close.copy()
    through[3] = 1.0995
    low_through = low.copy()
    low_through[3] = 1.0993
    assert structure.fair_value_gap(high, low_through, through, 5 * pip, 50, 1).tolist() == [0, 0, 0, 0, 0, 0]
    # Mirror image: a falling gap is a sell.
    assert structure.fair_value_gap(-low, -high, -close, 5 * pip, 50, 0).tolist() == [0, 0, -1, 0, 0, 0]
    assert structure.fair_value_gap(-low, -high, -close, 5 * pip, 50, 1).tolist() == [0, 0, 0, 0, -1, 0]


def test_order_block_is_the_last_opposite_candle_before_the_break_and_is_entered_on_the_return():
    open_ = _a(1.1000, 1.1005, 1.1015, 1.1004, 1.1028, 1.1030, 1.1020)
    high = _a(1.1010, 1.1020, 1.1018, 1.1030, 1.1035, 1.1031, 1.1024)
    low = _a(1.0995, 1.1000, 1.1002, 1.1003, 1.1022, 1.1015, 1.1012)
    close = _a(1.1005, 1.1015, 1.1004, 1.1028, 1.1030, 1.1020, 1.1016)
    # Bar 1 is a swing high (1.1020), known from bar 2. Bar 2 is a down candle. Bar 3 closes above 1.1020:
    # bar 2 (1.1002 to 1.1018) becomes a buy zone. Bar 4 stays above it. Bar 5 trades back into it: buy, once.
    assert structure.order_block(open_, high, low, close, 1, 50).tolist() == [0, 0, 0, 0, 0, 1, 0]
    assert structure.order_block(open_, high, low, close, 1, 1).tolist() == [0, 0, 0, 0, 0, 0, 0]          # the zone was two bars old
    # No break of structure, no zone.
    flat = close.copy()
    flat[3], flat[4] = 1.1019, 1.1018
    assert not structure.order_block(open_, high, low, flat, 1, 50).any()
    # A break one bar later still uses the same down candle, and the return on bar 5 is still the entry.
    late = close.copy()
    late[3] = 1.1019
    assert structure.order_block(open_, high, low, late, 1, 50).tolist() == [0, 0, 0, 0, 0, 1, 0]
    # Mirror image: sell zone.
    assert structure.order_block(-open_, -low, -high, -close, 1, 50).tolist() == [0, 0, 0, 0, 0, -1, 0]


def _random_frame(seed: int, bars: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1.15 + np.cumsum(rng.normal(0, 0.0004, bars))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.0003, bars))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.0003, bars))
    return pd.DataFrame({"close_time": pd.date_range("2021-01-04", periods=bars, freq="15min", tz="UTC"), "bid_o": open_, "bid_h": high, "bid_l": low, "bid_c": close})


@pytest.mark.parametrize(
    "family, params",
    [
        ("swing_break", {"width": 3, "follow": 1}),
        ("swing_break", {"width": 7, "follow": 0}),
        ("liquidity_sweep", {"width": 4}),
        ("fvg", {"min_gap_pips": 1, "max_age": 20, "retest": 0}),
        ("fvg", {"min_gap_pips": 1, "max_age": 20, "retest": 1}),
        ("order_block", {"width": 3, "max_age": 60}),
    ],
)
def test_no_structure_signal_uses_a_later_bar(family, params):
    frame = _random_frame(11, 2500)
    full = signal_directions(family, params, frame)
    assert (full == 1).sum() > 20 and (full == -1).sum() > 20 and set(np.unique(full)) <= {-1, 0, 1}
    # What was decided by bar k must be the same whether or not the later bars exist.
    for cut in (400, 1111, 2000, 2499):
        part = signal_directions(family, params, frame.iloc[:cut].reset_index(drop=True))
        assert np.array_equal(part, full[:cut]), (family, cut)


def test_structure_blocks_belong_to_the_screen_and_the_model_knows_them():
    assert set(BLOCKS) <= set(SCREEN_FAMILIES) and not set(BLOCKS) & set(FILTER_FAMILIES)
    assert not any(part in BLOCKS for name in SEARCH_FAMILIES for part in name.split("+"))     # the stopped search is untouched
    blocks = building_blocks()["directional_families"]
    listed = " ".join(FOCI)
    for name in BLOCKS:
        assert name in blocks and f"'{name}'" in listed
    # They combine with a filter like any other block, and without price bars they give nothing.
    candidate = make_candidate("hours+liquidity_sweep", "M15", {"hours.start": 7, "hours.length": 4, "liquidity_sweep.width": 5}, None, stop_pips=30, reward_risk="2.0", hold=240)
    assert candidate["family"] == "hours+liquidity_sweep"
    assert not signal_directions("order_block", {"width": 3, "max_age": 60}, pd.DataFrame({"close_time": pd.date_range("2021-01-04", periods=5, freq="h", tz="UTC"), "bid_c": [1.1] * 5})).any()
    # The model may propose them; out-of-range numbers are held inside the declared bounds.
    reply = '{"name": "sweep_then_gap", "reason": "A sweep of a swing high followed by a return into a gap.", "variants": [{"family": "fvg", "timeframe": "M15", "params": {"min_gap_pips": 3, "max_age": 500, "retest": 1}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240}]}'
    idea = parse_idea(reply)
    assert idea["candidates"][0]["params"] == {"min_gap_pips": 3, "max_age": 100, "retest": 1}
    names = [name for name, _, _ in backlog_ideas()]
    assert {"liquidity_sweep_reversal", "fair_value_gap", "order_block_retest", "break_of_structure"} <= set(names)
