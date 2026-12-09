"""Does a relationship exist, and is it larger than its costs? (spec V2.0.6 steps 4 to 7, built as V2.0.16)

A relationship test takes a signal, a side for every completed bar, and a
holding time, and measures what the mid price did over that time after each
signal. It answers four questions before any strategy is built:

- is there an effect at all (the mean move in the signal's direction, and its t);
- how large and how uncertain is it;
- does it have the same sign in each of the three research periods;
- is it larger than what a round trip of that hold at those hours costs.

It is not a simulation and its numbers are not profit. There is no stop, no
target, no sizing and no equity. The move is mid to mid on the M5 tape, from
the first M5 open at or after the signal bar's close to the first M5 open at
or after the hold has passed, which are the times the simulator would fill a
time exit. The cost is an estimate from the same tape: half the quoted spread
at each end, 0.1 pip slippage a fill, and the financing schedule's charge for
every rollover in between. A relationship that looks worth trading still has
to go through `atlas.execution.simulate` and the screen.

Every call is one experiment and is counted by the caller (V2.0.7).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from atlas.atlas_core.financing import FinancingSchedule, day_number
from atlas.atlas_core.timealign import DEFAULT_ALIGNMENT_TZ, iter_rollovers, ns, zone

PIP = 1e-4
SLIPPAGE_PIPS = 0.2  # 0.1 pip on each of the two fills, as in the discovery cost model
# Promotion to a strategy (V2.0.16). Low bars on purpose: the screen is the judge, this only stops
# strategies being built on nothing.
MIN_EVENTS_PER_PERIOD = 30
MIN_NET_T = 2.0


@dataclass(frozen=True)
class MoveTape:
    """What a relationship test needs of the M5 tape: opens, mid and spread at the open, and financing by rollover."""

    open_ns: np.ndarray
    mid_open: np.ndarray
    spread_open_pips: np.ndarray
    roll_ns: np.ndarray
    long_cumulative: np.ndarray   # percent-days charged to a long up to and including each rollover
    short_cumulative: np.ndarray


def build_move_tape(m5: pd.DataFrame, financing: FinancingSchedule | None, instrument: str = "EUR_USD") -> MoveTape:
    """Arrays for relationship tests from an M5 frame of completed candles. Without a schedule financing is zero."""
    frame = m5.sort_values("open_time").reset_index(drop=True)
    open_ns = pd.to_datetime(frame["open_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    bid, ask = frame["bid_o"].to_numpy(dtype=float), frame["ask_o"].to_numpy(dtype=float)
    start = pd.Timestamp(frame["open_time"].iloc[0]).to_pydatetime()
    end = pd.Timestamp(frame["open_time"].iloc[-1]).to_pydatetime()
    rolls = list(iter_rollovers(start, end))
    roll_ns = np.asarray([ns(instant) for instant, _ in rolls], dtype=np.int64)
    days = np.asarray([count for _, count in rolls], dtype=float)
    if financing is None or not rolls:
        long_rate = short_rate = np.zeros(len(rolls))
    else:
        new_york = zone(DEFAULT_ALIGNMENT_TZ)
        long_millionths, short_millionths = financing.rates_at([day_number(instant.astimezone(new_york).date()) for instant, _ in rolls], instrument)
        long_rate, short_rate = long_millionths / 1e4, short_millionths / 1e4   # percent a year
    return MoveTape(open_ns, (bid + ask) / 2, (ask - bid) / PIP, roll_ns, np.concatenate([[0.0], np.cumsum(long_rate * days)]), np.concatenate([[0.0], np.cumsum(short_rate * days)]))


def _t(values: np.ndarray) -> float | None:
    if values.size < 3:
        return None
    spread = float(values.std(ddof=1))
    return None if spread == 0.0 else float(values.mean() / spread * np.sqrt(values.size))


def _summary(gross: np.ndarray, cost: np.ndarray) -> dict:
    if gross.size == 0:
        return {"events": 0, "gross_pips": None, "cost_pips": None, "net_pips": None, "gross_t": None, "net_t": None, "share_right": None}
    net = gross - cost
    return {
        "events": int(gross.size),
        "gross_pips": float(gross.mean()),
        "cost_pips": float(cost.mean()),
        "net_pips": float(net.mean()),
        "gross_t": _t(gross),
        "net_t": _t(net),
        "share_right": float((gross > 0).mean()),
    }


def relationship_test(directions: np.ndarray, decision_ns: np.ndarray, tape: MoveTape, hold_minutes: int, periods) -> dict:
    """Mid move in the signal's direction over `hold_minutes` after each signal, by period and pooled.

    `directions` is -1, 0 or +1 at each bar close in `decision_ns`. `periods` is
    a list of (name, start_ns, end_ns); a signal belongs to the period its
    decision falls in, and signals outside every period are not used. Signals
    are taken in order and one at a time: a signal that comes while an earlier
    one is still inside its hold is skipped, as a second order would be.
    """
    directions = np.asarray(directions)
    decision_ns = np.asarray(decision_ns, dtype=np.int64)
    hold_ns = int(hold_minutes) * 60 * 1_000_000_000
    inside = np.zeros(len(directions), dtype=bool)
    for _, start, end in periods:
        inside |= (decision_ns >= start) & (decision_ns <= end)
    index = np.flatnonzero((directions != 0) & inside)
    count = len(tape.open_ns)
    entry = np.searchsorted(tape.open_ns, decision_ns[index], side="left")
    reachable = entry < count
    index, entry = index[reachable], entry[reachable]
    exit_ = np.searchsorted(tape.open_ns, tape.open_ns[entry] + hold_ns, side="left")
    reachable = exit_ < count
    index, entry, exit_ = index[reachable], entry[reachable], exit_[reachable]

    kept = []
    free_from = -1
    entry_times, exit_times = tape.open_ns[entry], tape.open_ns[exit_]
    for position in range(len(index)):
        if entry_times[position] >= free_from:
            kept.append(position)
            free_from = exit_times[position]
    kept = np.asarray(kept, dtype=np.int64)
    index, entry, exit_ = index[kept], entry[kept], exit_[kept]
    side = directions[index].astype(float)

    gross = side * (tape.mid_open[exit_] - tape.mid_open[entry]) / PIP
    first = np.searchsorted(tape.roll_ns, tape.open_ns[entry], side="right")
    last = np.searchsorted(tape.roll_ns, tape.open_ns[exit_], side="right")
    percent_days = np.where(side > 0, tape.long_cumulative[last] - tape.long_cumulative[first], tape.short_cumulative[last] - tape.short_cumulative[first])
    financing = percent_days / 100.0 * tape.mid_open[entry] / 365.0 / PIP
    cost = (tape.spread_open_pips[entry] + tape.spread_open_pips[exit_]) / 2 + SLIPPAGE_PIPS + financing

    stamps = decision_ns[index]
    by_period = {}
    for name, start, end in periods:
        mask = (stamps >= start) & (stamps <= end)
        by_period[name] = _summary(gross[mask], cost[mask])
    pooled = _summary(gross, cost)
    pooled["financing_pips"] = float(financing.mean()) if financing.size else None
    pooled["longs"] = int((side > 0).sum())
    pooled["shorts"] = int((side < 0).sum())
    return {"hold_minutes": int(hold_minutes), "pooled": pooled, "periods": by_period}


def verdict(result: dict) -> dict:
    """What a relationship test says, in the words research memory uses (V2.0.6).

    `promote` is True when the relationship may be built into a strategy: enough
    signals in every period, a positive move after costs in every period, and a
    pooled t of the move after costs of at least MIN_NET_T. `reverse` is True
    when the opposite side would meet the same conditions; taking it is a new
    hypothesis and a new experiment.
    """
    pooled, periods = result["pooled"], list(result["periods"].values())
    enough = all(period["events"] >= MIN_EVENTS_PER_PERIOD for period in periods)
    if not enough:
        return {"promote": False, "reverse": False, "status": "too_little_data", "why": f"fewer than {MIN_EVENTS_PER_PERIOD} signals in a period"}
    gross_signs = {np.sign(period["gross_pips"]) for period in periods}
    net_up = all(period["net_pips"] > 0 for period in periods)
    if net_up and pooled["net_t"] is not None and pooled["net_t"] >= MIN_NET_T:
        return {"promote": True, "reverse": False, "status": "promoted", "why": "positive after costs in every period"}
    if net_up:
        return {"promote": False, "reverse": False, "status": "too_uncertain", "why": f"positive after costs in every period, but its t after costs is below {MIN_NET_T:g}"}
    # The opposite side earns the negative of the move and pays the same spread and slippage; its financing differs,
    # so this is only an indication. It is tested as its own hypothesis before anything is built on it.
    reverse_net = [-period["gross_pips"] - period["cost_pips"] for period in periods]
    reverse_pooled = -pooled["gross_pips"] - pooled["cost_pips"]
    if all(value > 0 for value in reverse_net) and reverse_pooled > 0 and pooled["gross_t"] is not None and pooled["gross_t"] <= -MIN_NET_T:
        return {"promote": False, "reverse": True, "status": "opposite_sign", "why": "the move is the other way in every period and larger than the costs"}
    if len(gross_signs) > 1:
        return {"promote": False, "reverse": False, "status": "unstable", "why": "the sign of the move differs between periods"}
    if pooled["gross_t"] is not None and pooled["gross_t"] <= -MIN_NET_T:
        return {"promote": False, "reverse": False, "status": "wrong_way", "why": "the move is the other way in every period, but not by more than the costs in each"}
    if pooled["gross_t"] is not None and pooled["gross_t"] >= MIN_NET_T:
        return {"promote": False, "reverse": False, "status": "weaker_than_costs", "why": "a consistent move that is smaller than the cost of taking it"}
    return {"promote": False, "reverse": False, "status": "no_information", "why": "no move that can be told from zero"}
