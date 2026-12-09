"""Integer-tick execution kernel.

Stop and target prices are on the executable side. Long positions buy the ask and
sell the bid. Short positions sell the bid and buy the ask. Slippage worsens both
fills. The spread is not subtracted again. If stop and target are both touched in
a bar, the stop is filled. A gap through the stop fills at the adverse open.
A gap through the target fills at the target, which is worse than the favorable open.
Costs that do not land on a tick are rounded up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas.atlas_core.money import FRAC_SCALE, ceil_div

REASON_STOP = 1
REASON_GAP_STOP = 2
REASON_TARGET = 3
REASON_TIME = 4
REASON_LIQUIDATION = 5

REJECT_ABSTAIN = 1
REJECT_NON_EXECUTION = 2
REJECT_OVERLAP = 3
REJECT_QUARANTINE = 4
REJECT_INCOMPLETE_CANDLE = 5
REJECT_INCOMPLETE_DATA = 6
REJECT_RISK_LIMIT = 7
REJECT_ZERO_SIZE = 8
REJECT_INVALID_STOP = 9
REJECT_INVALID_PRICE = 10
REJECT_RUIN = 11
REJECT_MISSED = 12
REJECT_MARGIN = 13

REJECT_NAMES = {
    REJECT_ABSTAIN: "ABSTAIN",
    REJECT_NON_EXECUTION: "NON_EXECUTION_INSTRUMENT",
    REJECT_OVERLAP: "OVERLAP",
    REJECT_QUARANTINE: "QUARANTINE",
    REJECT_INCOMPLETE_CANDLE: "INCOMPLETE_CANDLE",
    REJECT_INCOMPLETE_DATA: "INCOMPLETE_DATA",
    REJECT_RISK_LIMIT: "RISK_LIMIT",
    REJECT_ZERO_SIZE: "ZERO_SIZE",
    REJECT_INVALID_STOP: "INVALID_STOP",
    REJECT_INVALID_PRICE: "INVALID_PRICE",
    REJECT_RUIN: "RUIN",
    REJECT_MISSED: "MISSED_BAR",
    REJECT_MARGIN: "MARGIN",
}

REASON_NAMES = {
    REASON_STOP: "stop",
    REASON_GAP_STOP: "gap_stop",
    REASON_TARGET: "target",
    REASON_TIME: "time",
    REASON_LIQUIDATION: "liquidation",
}


@dataclass
class RawTrade:
    intent_index: int
    strategy_code: int
    direction: int
    units: int
    entry_ns: int
    exit_ns: int
    entry_idx: int
    exit_idx: int
    entry_price: int
    exit_price: int
    pnl: int
    fees: int
    financing: int
    reason: int
    # The stop and target the position actually carried, in price ticks.
    # target is -1 when the order had no target.
    stop: int = 0
    target: int = -1


@dataclass
class RawReject:
    intent_index: int
    code: int


@dataclass
class KernelResult:
    trades: list[RawTrade]
    rejections: list[RawReject]
    equity_ns: list[int]
    equity_ticks: list[int]
    cash_ticks: int
    peak_ticks: int
    ruin: bool
    open_trade: RawTrade | None


def in_drawdown(peak: int, equity: int, max_dd_micros: int) -> bool:
    if peak <= 0:
        return True
    return (peak - equity) * FRAC_SCALE >= peak * max_dd_micros


def size_units(
    equity: int,
    entry_price: int,
    stop_distance: int,
    adverse: int,
    risk_micros: int,
    margin_micros: int,
    max_margin_micros: int,
    min_units: int,
) -> tuple[int, int]:
    if equity <= 0 or entry_price <= 0 or stop_distance <= 0:
        return 0, REJECT_INVALID_PRICE if entry_price <= 0 else REJECT_INVALID_STOP
    per_unit = stop_distance + adverse
    risk_cash = (equity * risk_micros) // FRAC_SCALE
    risk_units = risk_cash // per_unit
    if risk_units < min_units:
        return 0, REJECT_ZERO_SIZE
    if margin_micros <= 0:
        return risk_units, 0
    margin_units = (equity * max_margin_micros) // (entry_price * margin_micros)
    units = risk_units if risk_units < margin_units else margin_units
    if units < min_units:
        return 0, REJECT_MARGIN
    return units, 0


def _accrue(
    entry_ns: int,
    until_ns: int,
    units: int,
    entry_price: int,
    direction: int,
    roll_ns: np.ndarray,
    roll_mult: np.ndarray,
    roll_long: np.ndarray,
    roll_short: np.ndarray,
    rate_den: int,
    cost_num: int,
    cost_den: int,
) -> int:
    """Financing for every rollover in (entry, until]: units x entry price x that rollover's rate x its days.

    `roll_long` and `roll_short` hold the annual rate charged at each rollover
    in millionths; `rate_den` turns a rate into one day's share of it. Each
    rollover's charge is rounded up to a tick on its own.
    """
    rates = roll_long if direction == 1 else roll_short
    charge = 0
    for i in range(len(roll_ns)):
        instant = int(roll_ns[i])
        if entry_ns < instant <= until_ns:
            charge += ceil_div(
                units * entry_price * int(rates[i]) * int(roll_mult[i]) * cost_num,
                rate_den * cost_den,
            )
    return charge


def _range_exit(direction, o, h, l, stop, target, slip):
    if direction == 1:
        if o <= stop or l <= stop:
            raw = o if o <= stop else stop
            reason = REASON_GAP_STOP if o <= stop else REASON_STOP
            return raw - slip, reason
        if target >= 0 and (o >= target or h >= target):
            return target - slip, REASON_TARGET
        return None
    if o >= stop or h >= stop:
        raw = o if o >= stop else stop
        reason = REASON_GAP_STOP if o >= stop else REASON_STOP
        return raw + slip, reason
    if target >= 0 and (o <= target or l <= target):
        return target + slip, REASON_TARGET
    return None


def _open_exit(direction, o, stop, slip, scheduled_reason):
    if direction == 1:
        if o <= stop:
            return o - slip, REASON_GAP_STOP
        return o - slip, scheduled_reason
    if o >= stop:
        return o + slip, REASON_GAP_STOP
    return o + slip, scheduled_reason


def _window_blocked(i, hold_ns, open_ns, hole_after, quarantine, complete) -> bool:
    n = len(open_ns)
    deadline = int(open_ns[i]) + hold_ns
    j = i
    while j + 1 < n and int(open_ns[j + 1]) <= deadline:
        if int(hole_after[j]) or int(quarantine[j + 1]) or not int(complete[j + 1]):
            return True
        j += 1
    return False


class _Pos:
    __slots__ = (
        "direction",
        "units",
        "entry",
        "entry_ns",
        "entry_idx",
        "stop",
        "target",
        "deadline",
        "strategy",
        "intent_index",
        "fees_rate",
    )

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def walk_reference(
    open_ns,
    close_ns,
    bid_o,
    bid_h,
    bid_l,
    bid_c,
    ask_o,
    ask_h,
    ask_l,
    ask_c,
    quarantine,
    hole_after,
    complete,
    fill_idx,
    direction,
    stop_dist,
    target_dist,
    hold_ns,
    strategy_code,
    origin_index,
    roll_ns,
    roll_mult,
    roll_long,
    roll_short,
    cfg: dict,
) -> KernelResult:
    cash = int(cfg["starting_equity"])
    peak = int(cfg["starting_peak"] or cash)
    slip = int(cfg["slippage"])
    adverse = int(cfg["adverse"])
    fee_side = int(cfg["fee_side"])
    trades: list[RawTrade] = []
    rejects: list[RawReject] = []
    curve_ns: list[int] = []
    curve_eq: list[int] = []
    position: _Pos | None = None
    liquidate_next = False
    ruin = False
    k = 0
    n_intents = len(fill_idx)
    n = len(open_ns)

    def realize(pos: _Pos, exit_price: int, exit_ns: int, exit_idx: int, reason: int, finance_until: int) -> None:
        nonlocal cash, position
        fees = pos.units * fee_side * 2
        # Range fills have no intra-bar timestamp. Charge financing through the
        # bar close so a rollover inside that bar is not omitted.
        financing = _accrue(
            pos.entry_ns,
            finance_until,
            pos.units,
            pos.entry,
            pos.direction,
            roll_ns,
            roll_mult,
            roll_long,
            roll_short,
            cfg["rate_den"],
            cfg["cost_num"],
            cfg["cost_den"],
        )
        pnl = pos.direction * (exit_price - pos.entry) * pos.units - fees - financing
        cash += pnl
        trades.append(
            RawTrade(
                pos.intent_index,
                pos.strategy,
                pos.direction,
                pos.units,
                pos.entry_ns,
                exit_ns,
                pos.entry_idx,
                exit_idx,
                pos.entry,
                exit_price,
                pnl,
                fees,
                financing,
                reason,
                pos.stop,
                pos.target,
            )
        )
        curve_ns.append(exit_ns)
        curve_eq.append(cash)
        position = None

    def mark(close_bid, close_ask, close_stamp) -> int:
        if position is None:
            return cash
        exec_close = close_bid if position.direction == 1 else close_ask
        unreal = position.direction * (exec_close - position.entry) * position.units
        accrued = _accrue(
            position.entry_ns,
            close_stamp,
            position.units,
            position.entry,
            position.direction,
            roll_ns,
            roll_mult,
            roll_long,
            roll_short,
            cfg["rate_den"],
            cfg["cost_num"],
            cfg["cost_den"],
        )
        return cash + unreal - accrued

    for i in range(n):
        if position is not None and liquidate_next:
            price, reason = _open_exit(position.direction, int(bid_o[i] if position.direction == 1 else ask_o[i]), position.stop, slip, REASON_LIQUIDATION)
            realize(position, price, int(open_ns[i]), i, reason, int(open_ns[i]))
            liquidate_next = False
        elif position is not None and int(open_ns[i]) >= position.deadline:
            price, reason = _open_exit(position.direction, int(bid_o[i] if position.direction == 1 else ask_o[i]), position.stop, slip, REASON_TIME)
            realize(position, price, int(open_ns[i]), i, reason, int(open_ns[i]))
        elif position is not None:
            o = int(bid_o[i] if position.direction == 1 else ask_o[i])
            h = int(bid_h[i] if position.direction == 1 else ask_h[i])
            l = int(bid_l[i] if position.direction == 1 else ask_l[i])
            found = _range_exit(position.direction, o, h, l, position.stop, position.target, slip)
            if found is not None:
                price, reason = found
                finance_until = int(open_ns[i]) if reason == REASON_GAP_STOP else int(close_ns[i])
                realize(position, price, int(open_ns[i]), i, reason, finance_until)

        entered = False
        while k < n_intents and int(fill_idx[k]) < i:
            rejects.append(RawReject(int(origin_index[k]), REJECT_MISSED))
            k += 1
        while k < n_intents and int(fill_idx[k]) == i:
            origin = int(origin_index[k])
            direc = int(direction[k])
            stop_d = int(stop_dist[k])
            target_d = int(target_dist[k])
            hold = int(hold_ns[k])
            code = int(strategy_code[k])
            k += 1
            if position is not None or entered:
                rejects.append(RawReject(origin, REJECT_OVERLAP))
                continue
            if not int(complete[i]):
                rejects.append(RawReject(origin, REJECT_INCOMPLETE_CANDLE))
                continue
            if int(quarantine[i]):
                rejects.append(RawReject(origin, REJECT_QUARANTINE))
                continue
            if cash <= 0:
                ruin = True
                rejects.append(RawReject(origin, REJECT_RUIN))
                continue
            if in_drawdown(peak, cash, int(cfg["max_dd_micros"])):
                rejects.append(RawReject(origin, REJECT_RISK_LIMIT))
                continue
            if stop_d <= 0 or target_d == 0:
                rejects.append(RawReject(origin, REJECT_INVALID_STOP))
                continue
            if hold < 0:
                rejects.append(RawReject(origin, REJECT_INVALID_STOP))
                continue
            if _window_blocked(i, hold, open_ns, hole_after, quarantine, complete):
                rejects.append(RawReject(origin, REJECT_INCOMPLETE_DATA))
                continue
            ask = int(ask_o[i])
            bid = int(bid_o[i])
            if ask <= 0 or bid <= 0:
                rejects.append(RawReject(origin, REJECT_INVALID_PRICE))
                continue
            entry = ask + slip if direc == 1 else bid - slip
            if entry <= 0:
                rejects.append(RawReject(origin, REJECT_INVALID_PRICE))
                continue
            units, reject_code = size_units(
                cash,
                entry,
                stop_d,
                adverse,
                int(cfg["risk_micros"]),
                int(cfg["margin_micros"]),
                int(cfg["max_margin_micros"]),
                int(cfg["min_units"]),
            )
            if units <= 0:
                rejects.append(RawReject(origin, reject_code))
                continue
            if direc == 1:
                stop = entry - stop_d
                target = entry + target_d if target_d > 0 else -1
            else:
                stop = entry + stop_d
                target = entry - target_d if target_d > 0 else -1
            position = _Pos(
                direction=direc,
                units=units,
                entry=entry,
                entry_ns=int(open_ns[i]),
                entry_idx=i,
                stop=stop,
                target=target,
                deadline=int(open_ns[i]) + hold,
                strategy=code,
                intent_index=origin,
            )
            entered = True
            if int(open_ns[i]) >= position.deadline:
                price, reason = _open_exit(direc, bid if direc == 1 else ask, position.stop, slip, REASON_TIME)
                realize(position, price, int(open_ns[i]), i, reason, int(open_ns[i]))
            else:
                o = int(bid_o[i] if direc == 1 else ask_o[i])
                h = int(bid_h[i] if direc == 1 else ask_h[i])
                l = int(bid_l[i] if direc == 1 else ask_l[i])
                found = _range_exit(direc, o, h, l, stop, target, slip)
                if found is not None:
                    price, reason = found
                    finance_until = int(open_ns[i]) if reason == REASON_GAP_STOP else int(close_ns[i])
                    realize(position, price, int(open_ns[i]), i, reason, finance_until)

        equity_mark = mark(int(bid_c[i]), int(ask_c[i]), int(close_ns[i]))
        if equity_mark > peak:
            peak = equity_mark
        curve_ns.append(int(close_ns[i]))
        curve_eq.append(equity_mark)
        if position is not None and in_drawdown(peak, equity_mark, int(cfg["max_dd_micros"])):
            liquidate_next = True
        if cash <= 0 and position is None:
            ruin = True

    open_trade = None
    if position is not None:
        open_trade = RawTrade(
            position.intent_index,
            position.strategy,
            position.direction,
            position.units,
            position.entry_ns,
            0,
            position.entry_idx,
            -1,
            position.entry,
            0,
            0,
            0,
            0,
            0,
            position.stop,
            position.target,
        )
    return KernelResult(trades, rejects, curve_ns, curve_eq, cash, peak, ruin, open_trade)
