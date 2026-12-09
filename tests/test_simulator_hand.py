"""Hand-calculated execution fixtures. Expected money is literal, not copied from a prior run."""

from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.money import MONEY_SCALE, PRICE_SCALE, annual_rate_ratio, decimal_to_ticks, financing_ticks
from atlas.atlas_core.timealign import UTC
from atlas.execution import SimConfig, simulate

ZERO = dict(slippage_pips=Decimal("0"), adverse_cost_pips=Decimal("0"), fee_per_unit_side=Decimal("0"))


def _bar(open_time, bid, ask, *, high_bid=None, low_bid=None, high_ask=None, low_ask=None, minutes=1, **flags):
    close = open_time + timedelta(minutes=minutes)
    bid_o = Decimal(bid)
    ask_o = Decimal(ask)
    row = {
        "open_time": open_time,
        "close_time": close,
        "bid_o": bid_o,
        "bid_h": Decimal(high_bid if high_bid is not None else bid),
        "bid_l": Decimal(low_bid if low_bid is not None else bid),
        "bid_c": bid_o,
        "ask_o": ask_o,
        "ask_h": Decimal(high_ask if high_ask is not None else ask),
        "ask_l": Decimal(low_ask if low_ask is not None else ask),
        "ask_c": ask_o,
        "complete": True,
        "quarantine": False,
        "hole_after": False,
    }
    row.update(flags)
    return row


def _tape(rows):
    return pd.DataFrame(rows)


def _intent(when, direction, stop, target=None, hold_minutes=1440, instrument="EUR_USD", strategy="s"):
    return OrderIntent(
        decision_time=when,
        instrument=instrument,
        direction=direction,
        stop_distance=None if stop is None else Decimal(stop),
        target_distance=None if target is None else Decimal(target),
        max_holding=timedelta(minutes=hold_minutes),
        strategy_id=strategy,
        model_id="m",
        timeframe="M1",
    )


def test_long_target_hand_pnl_and_compounding():
    t0 = datetime(2024, 1, 8, 14, 59, tzinfo=UTC)
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    t3 = datetime(2024, 1, 8, 15, 2, tzinfo=UTC)
    t4 = datetime(2024, 1, 8, 15, 3, tzinfo=UTC)
    tape = _tape([
        _bar(t0, "1.0990", "1.0500", high_bid="1.0992", low_bid="1.0988", high_ask="1.0502", low_ask="1.0498"),
        _bar(t1, "1.0996", "1.1000", high_bid="1.1005", low_bid="1.0996", high_ask="1.1007", low_ask="1.0998"),
        _bar(t2, "1.1010", "1.1012", high_bid="1.1040", low_bid="1.1010", high_ask="1.1042", low_ask="1.1012"),
        _bar(t3, "1.0996", "1.1000", high_bid="1.1005", low_bid="1.0996", high_ask="1.1007", low_ask="1.0998"),
        _bar(t4, "1.1010", "1.1012", high_bid="1.1040", low_bid="1.1010", high_ask="1.1042", low_ask="1.1012"),
    ])
    intents = [
        _intent(t1, 1, "0.001", "0.003"),
        _intent(t3, 1, "0.001", "0.003"),
    ]
    result = simulate(tape, intents, SimConfig(**ZERO))
    assert len(result.trades) == 2
    assert result.trades[0].units == 25000
    assert result.trades[0].entry_price == Decimal("1.1000")
    assert result.trades[0].exit_price == Decimal("1.1030")
    assert result.trades[0].pnl == Decimal("75")
    assert result.trades[0].fees == 0
    assert result.trades[0].financing == 0
    assert result.trades[0].exit_reason == "target"
    assert result.trades[0].entry_time == t1
    assert result.trades[1].units == 25187
    assert result.trades[1].pnl == Decimal("75.561")
    assert result.realized_equity == Decimal("10150.561")
    assert result.final_equity == Decimal("10150.561")
    assert result.ruin is False


def test_short_stop_uses_ask_and_positive_units():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.2000", "1.2002", high_bid="1.2001", low_bid="1.1999", high_ask="1.2003", low_ask="1.2001"),
        _bar(t2, "1.2010", "1.2012", high_bid="1.2026", low_bid="1.2010", high_ask="1.2025", low_ask="1.2010"),
    ])
    result = simulate(tape, [_intent(t1, -1, "0.002", "0.002")], SimConfig(**ZERO))
    trade = result.trades[0]
    assert trade.units == 12500
    assert trade.units > 0
    assert trade.entry_price == Decimal("1.2000")
    assert trade.exit_price == Decimal("1.2020")
    assert trade.pnl == Decimal("-25")
    assert trade.exit_reason == "stop"
    assert result.realized_equity == Decimal("9975")


def test_spread_is_charged_once():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.1000", "1.1002"),
        _bar(t2, "1.1000", "1.1002"),
    ])
    result = simulate(tape, [_intent(t1, 1, "0.001", "0.01", hold_minutes=1)], SimConfig(**ZERO))
    assert result.trades[0].exit_reason == "time"
    assert result.trades[0].pnl == Decimal("-5")


def test_slippage_is_adverse_on_entry_and_exit():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.0998", "1.1000", high_bid="1.1002", low_bid="1.0998"),
        _bar(t2, "1.1000", "1.1002", high_bid="1.1030", low_bid="1.1000", high_ask="1.1032", low_ask="1.1002"),
    ])
    cfg = SimConfig(slippage_pips=Decimal("1"), adverse_cost_pips=Decimal("0"), fee_per_unit_side=Decimal("0"))
    result = simulate(tape, [_intent(t1, 1, "0.001", "0.002")], cfg)
    trade = result.trades[0]
    assert trade.units == 25000
    assert trade.entry_price == Decimal("1.1001")
    assert trade.exit_price == Decimal("1.1020")
    assert trade.pnl == Decimal("47.5")


def test_gap_stop_fills_at_open_and_can_exceed_drawdown_cap():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.0999", "1.1000", high_bid="1.1000", low_bid="1.0999"),
        _bar(t2, "1.0600", "1.0602", high_bid="1.0600", low_bid="1.0590", high_ask="1.0602", low_ask="1.0592"),
    ])
    result = simulate(tape, [_intent(t1, 1, "0.001", "0.01")], SimConfig(**ZERO, max_drawdown=Decimal("0.08")))
    trade = result.trades[0]
    assert trade.exit_reason == "gap_stop"
    assert trade.exit_price == Decimal("1.0600")
    assert trade.pnl == Decimal("-1000")
    assert result.realized_equity == Decimal("9000")
    assert result.max_drawdown == Decimal("0.1")


def test_ambiguous_stop_and_target_takes_stop():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.0998", "1.1000", high_bid="1.1004", low_bid="1.0998"),
        _bar(t2, "1.1000", "1.1002", high_bid="1.1020", low_bid="1.0980", high_ask="1.1022", low_ask="1.0982"),
    ])
    result = simulate(tape, [_intent(t1, 1, "0.001", "0.001")], SimConfig(**ZERO))
    assert result.trades[0].exit_reason == "stop"
    assert result.trades[0].exit_price == Decimal("1.0990")
    assert result.trades[0].pnl == Decimal("-25")


def test_fee_and_wednesday_financing():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.0996", "1.1000", high_bid="1.1005", low_bid="1.0996"),
        _bar(t2, "1.1010", "1.1012", high_bid="1.1040", low_bid="1.1010"),
    ])
    cfg = SimConfig(slippage_pips=Decimal("0"), adverse_cost_pips=Decimal("0"), fee_per_unit_side=Decimal("0.00001"))
    result = simulate(tape, [_intent(t1, 1, "0.001", "0.003")], cfg)
    assert result.trades[0].fees == Decimal("0.5")
    assert result.trades[0].pnl == Decimal("74.5")

    entry = datetime(2024, 1, 10, 21, 0, tzinfo=UTC)
    mid = datetime(2024, 1, 10, 22, 0, tzinfo=UTC)
    exit_at = datetime(2024, 1, 10, 23, 0, tzinfo=UTC)
    flat = _tape([
        _bar(entry, "1.1000", "1.1000", minutes=60),
        _bar(mid, "1.1000", "1.1000", minutes=60),
        _bar(exit_at, "1.1000", "1.1000", minutes=60),
    ])
    financed = simulate(flat, [_intent(entry, 1, "0.001", None, hold_minutes=120)], SimConfig(**ZERO))
    trade = financed.trades[0]
    assert trade.exit_reason == "time"
    assert trade.pnl == -trade.financing
    long_num, long_den = annual_rate_ratio(Decimal("0.06"))
    expected = financing_ticks(
        25000,
        decimal_to_ticks("1.1000"),
        long_num,
        long_den,
        3,
        1,
        1,
    )
    assert trade.financing == Decimal(expected) / Decimal(MONEY_SCALE)
    monday = datetime(2024, 1, 8, 21, 0, tzinfo=UTC)
    monday_tape = _tape([
        _bar(monday, "1.1000", "1.1000", minutes=60),
        _bar(monday + timedelta(hours=1), "1.1000", "1.1000", minutes=60),
        _bar(monday + timedelta(hours=2), "1.1000", "1.1000", minutes=60),
    ])
    monday_result = simulate(monday_tape, [_intent(monday, 1, "0.001", None, hold_minutes=120)], SimConfig(**ZERO))
    once = financing_ticks(25000, decimal_to_ticks("1.1000"), long_num, long_den, 1, 1, 1)
    assert monday_result.trades[0].financing == Decimal(once) / Decimal(MONEY_SCALE)
    assert trade.financing > monday_result.trades[0].financing


def test_margin_binds_and_zero_size_is_rejected():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.0998", "1.1000", high_bid="1.1004", low_bid="1.0998"),
        _bar(t2, "1.1010", "1.1012", high_bid="1.1040", low_bid="1.1010"),
    ])
    margined = simulate(
        tape,
        [_intent(t1, 1, "0.001", "0.003")],
        SimConfig(**ZERO, margin_rate=Decimal("0.5")),
    )
    assert margined.trades[0].units == 18181
    assert margined.trades[0].pnl == Decimal("54.543")
    rejected = simulate(tape, [_intent(t1, 1, "100", "1")], SimConfig(**ZERO))
    assert rejected.trades == []
    assert rejected.rejections[0].reason == "ZERO_SIZE"
    assert rejected.realized_equity == Decimal("10000")


def test_overlap_risk_limit_abstain_and_non_eurusd():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    t3 = datetime(2024, 1, 8, 15, 2, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.2000", "1.2002"),
        _bar(t2, "1.2010", "1.2012", high_bid="1.2026", low_bid="1.2010", high_ask="1.2025", low_ask="1.2010"),
        _bar(t3, "1.2000", "1.2002"),
    ])
    intents = [
        _intent(t1, -1, "0.002", "0.002", strategy="first"),
        _intent(t1, -1, "0.002", "0.002", strategy="same-bar"),
        _intent(t2, 0, "0.002", strategy="flat"),
        _intent(t3, 1, "0.001", "0.001", strategy="later", instrument="GBP_USD"),
        _intent(t3, 1, "0.001", "0.001", strategy="blocked"),
    ]
    result = simulate(tape, intents, SimConfig(**ZERO, max_drawdown=Decimal("0.002")))
    assert len(result.trades) == 1
    assert result.trades[0].pnl == Decimal("-25")
    reasons = {item.strategy_id: item.reason for item in result.rejections}
    assert reasons["same-bar"] == "OVERLAP"
    assert reasons["flat"] == "ABSTAIN"
    assert reasons["later"] == "NON_EXECUTION_INSTRUMENT"
    assert reasons["blocked"] == "RISK_LIMIT"
    assert all(trade.units > 0 for trade in result.trades)


def test_no_fill_before_signal_quarantine_and_missing_path():
    signal = datetime(2024, 1, 8, 14, 59, tzinfo=UTC)
    entry = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    nxt = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(signal, "1.0000", "1.0500"),
        _bar(entry, "1.0996", "1.1000", high_bid="1.1005", low_bid="1.0996"),
        _bar(nxt, "1.1010", "1.1012", high_bid="1.1040", low_bid="1.1010"),
    ])
    result = simulate(tape, [_intent(entry, 1, "0.001", "0.003")], SimConfig(**ZERO))
    assert result.trades[0].entry_time >= entry
    assert result.trades[0].entry_price == Decimal("1.1000")
    assert result.trades[0].entry_price != Decimal("1.0500")

    late = simulate(
        tape,
        [_intent(signal, 1, "0.001", "0.003")],
        SimConfig(**ZERO, latency=timedelta(minutes=1)),
    )
    assert late.trades[0].entry_time == entry

    quarantined = tape.copy()
    quarantined.loc[1, "quarantine"] = True
    blocked = simulate(quarantined, [_intent(entry, 1, "0.001", "0.003")], SimConfig(**ZERO))
    assert blocked.trades == []
    assert blocked.rejections[0].reason == "QUARANTINE"

    holed = tape.copy()
    holed.loc[1, "hole_after"] = True
    missing = simulate(holed, [_intent(entry, 1, "0.001", "0.01", hold_minutes=10)], SimConfig(**ZERO))
    assert missing.trades == []
    assert missing.rejections[0].reason == "INCOMPLETE_DATA"

    only = _tape([_bar(entry, "1.1000", "1.1002")])
    only.loc[0, "complete"] = False
    unfinished = simulate(only, [_intent(entry, 1, "0.001", "0.003")], SimConfig(**ZERO))
    assert unfinished.trades == []
    assert unfinished.rejections[0].reason == "MISSED_BAR"


def test_loss_does_not_martingale_and_zero_trades_stay_flat():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    t3 = datetime(2024, 1, 8, 15, 2, tzinfo=UTC)
    t4 = datetime(2024, 1, 8, 15, 3, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.2000", "1.2002"),
        _bar(t2, "1.2010", "1.2012", high_bid="1.2026", low_bid="1.2010", high_ask="1.2025", low_ask="1.2010"),
        _bar(t3, "1.1998", "1.2000", high_bid="1.2004", low_bid="1.1998"),
        _bar(t4, "1.2020", "1.2022", high_bid="1.2030", low_bid="1.2020"),
    ])
    result = simulate(
        tape,
        [_intent(t1, -1, "0.002", "0.002", strategy="loss"), _intent(t3, 1, "0.001", "0.003", strategy="next")],
        SimConfig(**ZERO, max_drawdown=Decimal("0.5")),
    )
    assert result.trades[0].units == 12500
    assert result.trades[1].units == 24937
    assert result.trades[1].units < 25000
    assert result.trades[1].units != 25000 * 2
    flat = simulate(tape, [_intent(t1, 0, None)], SimConfig(**ZERO))
    assert flat.trades == []
    assert flat.final_equity == Decimal("10000")
    assert flat.max_drawdown == 0


def test_widen_quotes_does_not_subtract_spread_twice():
    t1 = datetime(2024, 1, 8, 15, 0, tzinfo=UTC)
    t2 = datetime(2024, 1, 8, 15, 1, tzinfo=UTC)
    tape = _tape([
        _bar(t1, "1.1000", "1.1002"),
        _bar(t2, "1.1000", "1.1002"),
    ])
    from atlas.execution import widen_quotes

    wide = widen_quotes(tape, Decimal("2"))
    assert wide.loc[0, "ask_o"] - wide.loc[0, "bid_o"] == Decimal("0.0004")
    base = simulate(tape, [_intent(t1, 1, "0.001", None, hold_minutes=1)], SimConfig(**ZERO))
    stressed = simulate(wide, [_intent(t1, 1, "0.001", None, hold_minutes=1)], SimConfig(**ZERO))
    assert base.trades[0].pnl == Decimal("-5")
    assert stressed.trades[0].pnl == Decimal("-10")


def test_financing_helper_matches_ceiling_of_decimal_charge():
    from decimal import ROUND_CEILING

    units = 25000
    price = decimal_to_ticks("1.1000")
    num, den = annual_rate_ratio("0.06")
    got = financing_ticks(units, price, num, den, 3, 1, 1)
    exact = Decimal(units * price) * Decimal("0.06") * Decimal(3) / Decimal(365)
    assert got == int(exact.to_integral_value(rounding=ROUND_CEILING))
    assert ticks_ok(got)


def ticks_ok(got: int) -> bool:
    return got == (Decimal(got) / Decimal(PRICE_SCALE)) * Decimal(PRICE_SCALE)


def test_property_no_future_fill_no_overlap_no_negative_units():
    import random

    rng = random.Random(17)
    start = datetime(2023, 6, 5, 12, 0, tzinfo=UTC)
    rows = []
    price = Decimal("1.1000")
    for i in range(40):
        step = Decimal(rng.choice(["-0.0002", "-0.0001", "0", "0.0001", "0.0002"]))
        price = max(Decimal("1.0500"), min(Decimal("1.1500"), price + step))
        ask = price + Decimal("0.0002")
        rows.append(_bar(
            start + timedelta(minutes=i),
            price,
            ask,
            high_bid=price + Decimal("0.0003"),
            low_bid=price - Decimal("0.0003"),
            high_ask=ask + Decimal("0.0003"),
            low_ask=ask - Decimal("0.0003"),
        ))
    tape = _tape(rows)
    intents = []
    for i in range(12):
        when = start + timedelta(minutes=rng.randrange(0, 30))
        direction = rng.choice([-1, 1])
        intents.append(_intent(when, direction, "0.002", "0.003", hold_minutes=rng.randint(2, 8), strategy=f"p{i}"))
    result = simulate(tape, intents, SimConfig(**ZERO, max_drawdown=Decimal("0.5")))
    for trade in result.trades:
        assert trade.units > 0
        assert trade.entry_time >= next(item.decision_time for item in intents if item.strategy_id == trade.strategy_id)
    intervals = sorted((trade.entry_time, trade.exit_time) for trade in result.trades)
    for earlier, later in zip(intervals, intervals[1:]):
        assert earlier[1] <= later[0]
