"""Numba transcription of the integer execution kernel.

The reference kernel in kernel.py is the readable implementation. This module
must match its closed trades, rejections and cash on the same arrays.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from atlas.atlas_core.kernel import (
    REASON_GAP_STOP,
    REASON_LIQUIDATION,
    REASON_STOP,
    REASON_TARGET,
    REASON_TIME,
    REJECT_INCOMPLETE_CANDLE,
    REJECT_INCOMPLETE_DATA,
    REJECT_INVALID_PRICE,
    REJECT_INVALID_STOP,
    REJECT_MARGIN,
    REJECT_MISSED,
    REJECT_OVERLAP,
    REJECT_QUARANTINE,
    REJECT_RISK_LIMIT,
    REJECT_RUIN,
    REJECT_ZERO_SIZE,
    KernelResult,
    RawReject,
    RawTrade,
)
from atlas.atlas_core.money import FRAC_SCALE

_NONE = -1


@njit(cache=True)
def _ceil_div(numerator, denominator):
    if numerator <= 0:
        return 0
    return (numerator + denominator - 1) // denominator


@njit(cache=True)
def _in_drawdown(peak, equity, max_dd_micros):
    if peak <= 0:
        return True
    return (peak - equity) * FRAC_SCALE >= peak * max_dd_micros


@njit(cache=True)
def _size_units(equity, entry_price, stop_distance, adverse, risk_micros, margin_micros, max_margin_micros, min_units):
    if equity <= 0 or entry_price <= 0 or stop_distance <= 0:
        code = REJECT_INVALID_PRICE if entry_price <= 0 else REJECT_INVALID_STOP
        return 0, code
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


@njit(cache=True)
def _accrue(entry_ns, until_ns, units, entry_price, direction, roll_ns, roll_mult, roll_long, roll_short, rate_den, cost_num, cost_den):
    # The same value as kernel._accrue: ceil(units * entry_price * rate * days * cost_num / (rate_den * cost_den))
    # for each rollover. A rate in millionths would overflow 64 bits in that product, so the notional is split
    # into whole multiples of the denominator and a remainder first. The result is identical, to the tick.
    # `roll_ns` is in time order, so the rollovers in (entry, until] are one run of it, found by bisection.
    if until_ns <= entry_ns:
        return 0
    rates = roll_long if direction == 1 else roll_short
    denominator = rate_den * cost_den
    notional = units * entry_price
    whole = notional // denominator
    rest = notional - whole * denominator
    charge = 0
    first = np.searchsorted(roll_ns, entry_ns, side="right")
    last = np.searchsorted(roll_ns, until_ns, side="right")
    for i in range(first, last):
        factor = rates[i] * roll_mult[i] * cost_num
        if factor > 0:
            charge += whole * factor + _ceil_div(rest * factor, denominator)
    return charge


@njit(cache=True)
def _range_exit(direction, o, h, l, stop, target, slip):
    if direction == 1:
        if o <= stop or l <= stop:
            raw = o if o <= stop else stop
            reason = REASON_GAP_STOP if o <= stop else REASON_STOP
            return 1, raw - slip, reason
        if target >= 0 and (o >= target or h >= target):
            return 1, target - slip, REASON_TARGET
        return 0, 0, 0
    if o >= stop or h >= stop:
        raw = o if o >= stop else stop
        reason = REASON_GAP_STOP if o >= stop else REASON_STOP
        return 1, raw + slip, reason
    if target >= 0 and (o <= target or l <= target):
        return 1, target + slip, REASON_TARGET
    return 0, 0, 0


@njit(cache=True)
def _open_exit(direction, o, stop, slip, scheduled):
    if direction == 1:
        if o <= stop:
            return o - slip, REASON_GAP_STOP
        return o - slip, scheduled
    if o >= stop:
        return o + slip, REASON_GAP_STOP
    return o + slip, scheduled


@njit(cache=True)
def _blocked(i, hold_ns, open_ns, hole_after, quarantine, complete):
    n = len(open_ns)
    deadline = open_ns[i] + hold_ns
    j = i
    while j + 1 < n and open_ns[j + 1] <= deadline:
        if hole_after[j] != 0 or quarantine[j + 1] != 0 or complete[j + 1] == 0:
            return True
        j += 1
    return False


@njit(cache=True)
def _walk(
    open_ns, close_ns, bid_o, bid_h, bid_l, bid_c, ask_o, ask_h, ask_l, ask_c,
    quarantine, hole_after, complete, fill_idx, direction, stop_dist, target_dist,
    hold_ns, strategy_code, origin_index, roll_ns, roll_mult, roll_long, roll_short,
    starting_equity, starting_peak, slippage, adverse, fee_side,
    rate_den, margin_micros, max_margin_micros,
    cost_num, cost_den, min_units, risk_micros, max_dd_micros,
):
    n = len(open_ns)
    n_intents = len(fill_idx)
    cash = starting_equity
    peak = starting_peak
    slip = slippage
    liquidate_next = False
    ruin = 0
    active = False
    pos_dir = 0
    pos_units = 0
    pos_entry = 0
    pos_entry_ns = 0
    pos_entry_idx = 0
    pos_stop = 0
    pos_target = _NONE
    pos_deadline = 0
    pos_strategy = 0
    pos_intent = 0

    cap_t = n_intents + 1
    cap_c = n * 2 + 2
    t_intent = np.empty(cap_t, np.int64)
    t_strategy = np.empty(cap_t, np.int64)
    t_dir = np.empty(cap_t, np.int64)
    t_units = np.empty(cap_t, np.int64)
    t_entry_ns = np.empty(cap_t, np.int64)
    t_exit_ns = np.empty(cap_t, np.int64)
    t_entry_idx = np.empty(cap_t, np.int64)
    t_exit_idx = np.empty(cap_t, np.int64)
    t_entry_px = np.empty(cap_t, np.int64)
    t_exit_px = np.empty(cap_t, np.int64)
    t_pnl = np.empty(cap_t, np.int64)
    t_fees = np.empty(cap_t, np.int64)
    t_fin = np.empty(cap_t, np.int64)
    t_reason = np.empty(cap_t, np.int64)
    t_stop = np.empty(cap_t, np.int64)
    t_target = np.empty(cap_t, np.int64)
    r_intent = np.empty(cap_t, np.int64)
    r_code = np.empty(cap_t, np.int64)
    c_ns = np.empty(cap_c, np.int64)
    c_eq = np.empty(cap_c, np.int64)
    nt = 0
    nr = 0
    nc = 0
    k = 0

    for i in range(n):
        if active and liquidate_next:
            quote = bid_o[i] if pos_dir == 1 else ask_o[i]
            price, reason = _open_exit(pos_dir, quote, pos_stop, slip, REASON_LIQUIDATION)
            fees = pos_units * fee_side * 2
            financing = _accrue(pos_entry_ns, open_ns[i], pos_units, pos_entry, pos_dir, roll_ns, roll_mult, roll_long, roll_short, rate_den, cost_num, cost_den)
            pnl = pos_dir * (price - pos_entry) * pos_units - fees - financing
            cash += pnl
            t_intent[nt] = pos_intent
            t_strategy[nt] = pos_strategy
            t_dir[nt] = pos_dir
            t_units[nt] = pos_units
            t_entry_ns[nt] = pos_entry_ns
            t_exit_ns[nt] = open_ns[i]
            t_entry_idx[nt] = pos_entry_idx
            t_exit_idx[nt] = i
            t_entry_px[nt] = pos_entry
            t_exit_px[nt] = price
            t_pnl[nt] = pnl
            t_fees[nt] = fees
            t_fin[nt] = financing
            t_reason[nt] = reason
            t_stop[nt] = pos_stop
            t_target[nt] = pos_target
            nt += 1
            if nc < cap_c:
                c_ns[nc] = open_ns[i]
                c_eq[nc] = cash
                nc += 1
            active = False
            liquidate_next = False
        elif active and open_ns[i] >= pos_deadline:
            quote = bid_o[i] if pos_dir == 1 else ask_o[i]
            price, reason = _open_exit(pos_dir, quote, pos_stop, slip, REASON_TIME)
            fees = pos_units * fee_side * 2
            financing = _accrue(pos_entry_ns, open_ns[i], pos_units, pos_entry, pos_dir, roll_ns, roll_mult, roll_long, roll_short, rate_den, cost_num, cost_den)
            pnl = pos_dir * (price - pos_entry) * pos_units - fees - financing
            cash += pnl
            t_intent[nt] = pos_intent
            t_strategy[nt] = pos_strategy
            t_dir[nt] = pos_dir
            t_units[nt] = pos_units
            t_entry_ns[nt] = pos_entry_ns
            t_exit_ns[nt] = open_ns[i]
            t_entry_idx[nt] = pos_entry_idx
            t_exit_idx[nt] = i
            t_entry_px[nt] = pos_entry
            t_exit_px[nt] = price
            t_pnl[nt] = pnl
            t_fees[nt] = fees
            t_fin[nt] = financing
            t_reason[nt] = reason
            t_stop[nt] = pos_stop
            t_target[nt] = pos_target
            nt += 1
            if nc < cap_c:
                c_ns[nc] = open_ns[i]
                c_eq[nc] = cash
                nc += 1
            active = False
        elif active:
            o = bid_o[i] if pos_dir == 1 else ask_o[i]
            h = bid_h[i] if pos_dir == 1 else ask_h[i]
            l = bid_l[i] if pos_dir == 1 else ask_l[i]
            hit, price, reason = _range_exit(pos_dir, o, h, l, pos_stop, pos_target, slip)
            if hit == 1:
                finance_until = open_ns[i] if reason == REASON_GAP_STOP else close_ns[i]
                fees = pos_units * fee_side * 2
                financing = _accrue(pos_entry_ns, finance_until, pos_units, pos_entry, pos_dir, roll_ns, roll_mult, roll_long, roll_short, rate_den, cost_num, cost_den)
                pnl = pos_dir * (price - pos_entry) * pos_units - fees - financing
                cash += pnl
                t_intent[nt] = pos_intent
                t_strategy[nt] = pos_strategy
                t_dir[nt] = pos_dir
                t_units[nt] = pos_units
                t_entry_ns[nt] = pos_entry_ns
                t_exit_ns[nt] = open_ns[i]
                t_entry_idx[nt] = pos_entry_idx
                t_exit_idx[nt] = i
                t_entry_px[nt] = pos_entry
                t_exit_px[nt] = price
                t_pnl[nt] = pnl
                t_fees[nt] = fees
                t_fin[nt] = financing
                t_reason[nt] = reason
                t_stop[nt] = pos_stop
                t_target[nt] = pos_target
                nt += 1
                if nc < cap_c:
                    c_ns[nc] = open_ns[i]
                    c_eq[nc] = cash
                    nc += 1
                active = False

        entered = False
        while k < n_intents and fill_idx[k] < i:
            r_intent[nr] = origin_index[k]
            r_code[nr] = REJECT_MISSED
            nr += 1
            k += 1
        while k < n_intents and fill_idx[k] == i:
            origin = origin_index[k]
            direc = direction[k]
            stop_d = stop_dist[k]
            target_d = target_dist[k]
            hold = hold_ns[k]
            code = strategy_code[k]
            k += 1
            if active or entered:
                r_intent[nr] = origin
                r_code[nr] = REJECT_OVERLAP
                nr += 1
                continue
            if complete[i] == 0:
                r_intent[nr] = origin
                r_code[nr] = REJECT_INCOMPLETE_CANDLE
                nr += 1
                continue
            if quarantine[i] != 0:
                r_intent[nr] = origin
                r_code[nr] = REJECT_QUARANTINE
                nr += 1
                continue
            if cash <= 0:
                ruin = 1
                r_intent[nr] = origin
                r_code[nr] = REJECT_RUIN
                nr += 1
                continue
            if _in_drawdown(peak, cash, max_dd_micros):
                r_intent[nr] = origin
                r_code[nr] = REJECT_RISK_LIMIT
                nr += 1
                continue
            if stop_d <= 0 or target_d == 0 or hold < 0:
                r_intent[nr] = origin
                r_code[nr] = REJECT_INVALID_STOP
                nr += 1
                continue
            if _blocked(i, hold, open_ns, hole_after, quarantine, complete):
                r_intent[nr] = origin
                r_code[nr] = REJECT_INCOMPLETE_DATA
                nr += 1
                continue
            ask = ask_o[i]
            bid = bid_o[i]
            if ask <= 0 or bid <= 0:
                r_intent[nr] = origin
                r_code[nr] = REJECT_INVALID_PRICE
                nr += 1
                continue
            entry = ask + slip if direc == 1 else bid - slip
            if entry <= 0:
                r_intent[nr] = origin
                r_code[nr] = REJECT_INVALID_PRICE
                nr += 1
                continue
            units, reject_code = _size_units(cash, entry, stop_d, adverse, risk_micros, margin_micros, max_margin_micros, min_units)
            if units <= 0:
                r_intent[nr] = origin
                r_code[nr] = reject_code
                nr += 1
                continue
            if direc == 1:
                stop = entry - stop_d
                target = entry + target_d if target_d > 0 else _NONE
            else:
                stop = entry + stop_d
                target = entry - target_d if target_d > 0 else _NONE
            active = True
            pos_dir = direc
            pos_units = units
            pos_entry = entry
            pos_entry_ns = open_ns[i]
            pos_entry_idx = i
            pos_stop = stop
            pos_target = target
            pos_deadline = open_ns[i] + hold
            pos_strategy = code
            pos_intent = origin
            entered = True
            if open_ns[i] >= pos_deadline:
                price, reason = _open_exit(direc, bid if direc == 1 else ask, pos_stop, slip, REASON_TIME)
                fees = pos_units * fee_side * 2
                financing = _accrue(pos_entry_ns, open_ns[i], pos_units, pos_entry, pos_dir, roll_ns, roll_mult, roll_long, roll_short, rate_den, cost_num, cost_den)
                pnl = pos_dir * (price - pos_entry) * pos_units - fees - financing
                cash += pnl
                t_intent[nt] = pos_intent
                t_strategy[nt] = pos_strategy
                t_dir[nt] = pos_dir
                t_units[nt] = pos_units
                t_entry_ns[nt] = pos_entry_ns
                t_exit_ns[nt] = open_ns[i]
                t_entry_idx[nt] = pos_entry_idx
                t_exit_idx[nt] = i
                t_entry_px[nt] = pos_entry
                t_exit_px[nt] = price
                t_pnl[nt] = pnl
                t_fees[nt] = fees
                t_fin[nt] = financing
                t_reason[nt] = reason
                t_stop[nt] = pos_stop
                t_target[nt] = pos_target
                nt += 1
                if nc < cap_c:
                    c_ns[nc] = open_ns[i]
                    c_eq[nc] = cash
                    nc += 1
                active = False
            else:
                o = bid_o[i] if direc == 1 else ask_o[i]
                h = bid_h[i] if direc == 1 else ask_h[i]
                l = bid_l[i] if direc == 1 else ask_l[i]
                hit, price, reason = _range_exit(direc, o, h, l, stop, target, slip)
                if hit == 1:
                    finance_until = open_ns[i] if reason == REASON_GAP_STOP else close_ns[i]
                    fees = pos_units * fee_side * 2
                    financing = _accrue(pos_entry_ns, finance_until, pos_units, pos_entry, pos_dir, roll_ns, roll_mult, roll_long, roll_short, rate_den, cost_num, cost_den)
                    pnl = pos_dir * (price - pos_entry) * pos_units - fees - financing
                    cash += pnl
                    t_intent[nt] = pos_intent
                    t_strategy[nt] = pos_strategy
                    t_dir[nt] = pos_dir
                    t_units[nt] = pos_units
                    t_entry_ns[nt] = pos_entry_ns
                    t_exit_ns[nt] = open_ns[i]
                    t_entry_idx[nt] = pos_entry_idx
                    t_exit_idx[nt] = i
                    t_entry_px[nt] = pos_entry
                    t_exit_px[nt] = price
                    t_pnl[nt] = pnl
                    t_fees[nt] = fees
                    t_fin[nt] = financing
                    t_reason[nt] = reason
                    t_stop[nt] = pos_stop
                    t_target[nt] = pos_target
                    nt += 1
                    if nc < cap_c:
                        c_ns[nc] = open_ns[i]
                        c_eq[nc] = cash
                        nc += 1
                    active = False

        if active:
            exec_close = bid_c[i] if pos_dir == 1 else ask_c[i]
            unreal = pos_dir * (exec_close - pos_entry) * pos_units
            accrued = _accrue(pos_entry_ns, close_ns[i], pos_units, pos_entry, pos_dir, roll_ns, roll_mult, roll_long, roll_short, rate_den, cost_num, cost_den)
            equity_mark = cash + unreal - accrued
        else:
            equity_mark = cash
        if equity_mark > peak:
            peak = equity_mark
        if nc < cap_c:
            c_ns[nc] = close_ns[i]
            c_eq[nc] = equity_mark
            nc += 1
        if active and _in_drawdown(peak, equity_mark, max_dd_micros):
            liquidate_next = True
        if cash <= 0 and not active:
            ruin = 1

    open_flag = 1 if active else 0
    return (
        nt, t_intent, t_strategy, t_dir, t_units, t_entry_ns, t_exit_ns, t_entry_idx, t_exit_idx,
        t_entry_px, t_exit_px, t_pnl, t_fees, t_fin, t_reason, t_stop, t_target,
        nr, r_intent, r_code, nc, c_ns, c_eq, cash, peak, ruin, open_flag,
        pos_intent, pos_strategy, pos_dir, pos_units, pos_entry_ns, pos_entry_idx, pos_entry,
        pos_stop, pos_target,
    )


def walk_numba(
    open_ns, close_ns, bid_o, bid_h, bid_l, bid_c, ask_o, ask_h, ask_l, ask_c,
    quarantine, hole_after, complete, fill_idx, direction, stop_dist, target_dist,
    hold_ns, strategy_code, origin_index, roll_ns, roll_mult, roll_long, roll_short, cfg,
) -> KernelResult:
    packed = _walk(
        open_ns.astype(np.int64), close_ns.astype(np.int64),
        bid_o, bid_h, bid_l, bid_c, ask_o, ask_h, ask_l, ask_c,
        quarantine.astype(np.int64), hole_after.astype(np.int64), complete.astype(np.int64),
        fill_idx.astype(np.int64), direction.astype(np.int64), stop_dist.astype(np.int64),
        target_dist.astype(np.int64), hold_ns.astype(np.int64), strategy_code.astype(np.int64),
        origin_index.astype(np.int64), roll_ns.astype(np.int64), roll_mult.astype(np.int64),
        np.asarray(roll_long).astype(np.int64), np.asarray(roll_short).astype(np.int64),
        int(cfg["starting_equity"]), int(cfg["starting_peak"]), int(cfg["slippage"]), int(cfg["adverse"]),
        int(cfg["fee_side"]), int(cfg["rate_den"]),
        int(cfg["margin_micros"]), int(cfg["max_margin_micros"]), int(cfg["cost_num"]), int(cfg["cost_den"]),
        int(cfg["min_units"]), int(cfg["risk_micros"]), int(cfg["max_dd_micros"]),
    )
    (
        nt, t_intent, t_strategy, t_dir, t_units, t_entry_ns, t_exit_ns, t_entry_idx, t_exit_idx,
        t_entry_px, t_exit_px, t_pnl, t_fees, t_fin, t_reason, t_stop, t_target,
        nr, r_intent, r_code, nc, c_ns, c_eq, cash, peak, ruin, open_flag,
        pos_intent, pos_strategy, pos_dir, pos_units, pos_entry_ns, pos_entry_idx, pos_entry,
        pos_stop, pos_target,
    ) = packed
    count = int(nt)
    columns = [
        column[:count].tolist()
        for column in (
            t_intent, t_strategy, t_dir, t_units, t_entry_ns, t_exit_ns, t_entry_idx, t_exit_idx,
            t_entry_px, t_exit_px, t_pnl, t_fees, t_fin, t_reason, t_stop, t_target,
        )
    ]
    trades = [RawTrade(*row) for row in zip(*columns)]
    rejects = [RawReject(a, b) for a, b in zip(r_intent[: int(nr)].tolist(), r_code[: int(nr)].tolist())]
    open_trade = None
    if int(open_flag) == 1:
        open_trade = RawTrade(
            int(pos_intent), int(pos_strategy), int(pos_dir), int(pos_units),
            int(pos_entry_ns), 0, int(pos_entry_idx), -1, int(pos_entry), 0, 0, 0, 0, 0,
            int(pos_stop), int(pos_target),
        )
    # The curve stays in integer arrays. Lists of Python ints for every bar were
    # the slowest part of a long fold and carried no extra information.
    return KernelResult(
        trades, rejects, c_ns[: int(nc)].copy(), c_eq[: int(nc)].copy(),
        int(cash), int(peak), bool(ruin), open_trade,
    )
