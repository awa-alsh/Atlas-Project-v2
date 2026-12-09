"""EUR_USD M1 is used only to verify whether a stop was touched.

Long stops are checked against M1 bid lows. Short stops are checked against
M1 ask highs. Entries, targets and time exits are never taken from M1.

The check reads the stop price the simulator stored on the position
(`Trade.stop_price`). It does not rebuild a stop from the entry price.

Window of M1 bars examined for one trade, by M1 open time t:

- stop, gap_stop and target exits happen inside the exit bar, so
  entry_time <= t < exit_bar_close;
- time and liquidation exits fill at the open of the exit bar, so the position
  no longer exists during that bar: entry_time <= t < exit_time.

Outcomes:

- confirmed stop:    the simulator booked a stop and M1 touches the stop price.
- confirmed clear:   the simulator booked no stop and M1 never touches it.
- unconfirmed stop:  the simulator booked a stop that M1 does not show. The loss
                     is already in the P&L, so this is counted and reported but
                     it is not a reason to disqualify.
- missed stop:       the simulator booked a target or time exit while M1 shows
                     the stop price was touched first. The booked result is too
                     good. Unresolved.
- unverified:        a non-stop exit whose window holds no M1 bar at all, so the
                     absence of a stop cannot be shown. Unresolved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from atlas.atlas_core.money import PRICE_SCALE, decimal_to_ticks
from atlas.atlas_core.timealign import ns

STOP_REASONS = frozenset({"stop", "gap_stop"})
# Exits that are resolved inside the exit bar rather than at its open.
IN_BAR_REASONS = frozenset({"stop", "gap_stop", "target"})


@dataclass(frozen=True)
class StopCheck:
    trades: int = 0
    confirmed_stops: int = 0
    confirmed_clear: int = 0
    unconfirmed_stops: int = 0
    missed_stops: int = 0
    unverified: int = 0

    @property
    def unresolved(self) -> int:
        """Disagreements that block qualification."""
        return self.missed_stops + self.unverified

    def __add__(self, other: "StopCheck") -> "StopCheck":
        return StopCheck(
            trades=self.trades + other.trades,
            confirmed_stops=self.confirmed_stops + other.confirmed_stops,
            confirmed_clear=self.confirmed_clear + other.confirmed_clear,
            unconfirmed_stops=self.unconfirmed_stops + other.unconfirmed_stops,
            missed_stops=self.missed_stops + other.missed_stops,
            unverified=self.unverified + other.unverified,
        )

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["unresolved"] = self.unresolved
        return payload


def price_ticks(values) -> np.ndarray:
    """Float prices to exact integer price ticks."""
    return np.rint(np.asarray(values, dtype=np.float64) * PRICE_SCALE).astype(np.int64)


def m1_stop_touched(direction: int, stop_price: float, bid_lows, ask_highs) -> bool:
    if direction not in (-1, 1):
        raise ValueError("stop verification requires a long or short position")
    if direction == 1:
        lows = np.asarray(bid_lows, dtype=float)
        return bool(lows.size and np.any(lows <= stop_price))
    highs = np.asarray(ask_highs, dtype=float)
    return bool(highs.size and np.any(highs >= stop_price))


def verify_stops(trades, m1_open_ns, m1_bid_low_ticks, m1_ask_high_ticks) -> StopCheck:
    """Compare every closed trade's exit with EUR_USD M1 lows and highs.

    `m1_open_ns` must be sorted. Prices are integer ticks, so equality at the
    stop price is exact.
    """
    trades = list(trades)
    if not trades:
        return StopCheck()
    times = np.asarray(m1_open_ns, dtype=np.int64)
    lows = np.asarray(m1_bid_low_ticks, dtype=np.int64)
    highs = np.asarray(m1_ask_high_ticks, dtype=np.int64)
    starts = np.empty(len(trades), dtype=np.int64)
    ends = np.empty(len(trades), dtype=np.int64)
    for index, trade in enumerate(trades):
        if trade.direction not in (-1, 1):
            raise ValueError("stop verification requires a long or short position")
        if trade.stop_price is None or trade.exit_bar_close is None:
            raise ValueError("trade does not carry the simulator's stop price and exit bar")
        starts[index] = ns(trade.entry_time)
        ends[index] = ns(trade.exit_bar_close) if trade.exit_reason in IN_BAR_REASONS else ns(trade.exit_time)
    first = np.searchsorted(times, starts, side="left")
    last = np.searchsorted(times, ends, side="left")
    confirmed_stops = confirmed_clear = unconfirmed_stops = missed_stops = unverified = 0
    for index, trade in enumerate(trades):
        booked_stop = trade.exit_reason in STOP_REASONS
        lo = int(first[index])
        hi = int(last[index])
        if hi <= lo:
            if ends[index] <= starts[index]:
                # The position never lived through a bar; there is nothing to verify.
                if booked_stop:
                    unconfirmed_stops += 1
                else:
                    confirmed_clear += 1
            elif booked_stop:
                unconfirmed_stops += 1
            else:
                unverified += 1
            continue
        stop = decimal_to_ticks(trade.stop_price)
        if trade.direction == 1:
            touched = bool(np.any(lows[lo:hi] <= stop))
        else:
            touched = bool(np.any(highs[lo:hi] >= stop))
        if booked_stop and touched:
            confirmed_stops += 1
        elif booked_stop:
            unconfirmed_stops += 1
        elif touched:
            missed_stops += 1
        else:
            confirmed_clear += 1
    return StopCheck(
        trades=len(trades),
        confirmed_stops=confirmed_stops,
        confirmed_clear=confirmed_clear,
        unconfirmed_stops=unconfirmed_stops,
        missed_stops=missed_stops,
        unverified=unverified,
    )
