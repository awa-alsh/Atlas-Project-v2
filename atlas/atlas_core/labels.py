"""Per-decision executable labels with the simulator's own execution rules.

Each side is an independent one-unit-of-risk counterfactual. Labels whose
outcome window crosses a fold or year boundary are purged. Nothing is filled
from the future.

A label is defined by an execution template: stop distance, target distance and
hold. The order that a model later sends must carry the same three values;
`assert_orders_match_labels` enforces it.

`outcome_table` runs the shared simulator once per decision and is the readable
reference. `template_outcomes` labels a whole tape at once. It calls the same
fill and exit primitives as the numba kernel (`_range_exit`, `_open_exit`), so a
label and a simulated trade resolve the same bar the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
from numba import njit

from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.kernel import REASON_TIME
from atlas.atlas_core.money import decimal_to_ticks, to_decimal
from atlas.atlas_core.simulator_numba import _blocked, _open_exit, _range_exit
from atlas.atlas_core.splits import HOLDOUT_START, VALIDATION_START, label_crosses, purge_mask
from atlas.atlas_core.timealign import ns
from atlas.execution import ExecutionTape, SimConfig, prepare_tape, simulate


class TemplateMismatch(ValueError):
    """An order does not carry the stop, target and hold its labels were built from."""


@dataclass(frozen=True)
class LabelSpec:
    """The exit a label describes. Orders built from the model must match it exactly."""

    stop: Decimal
    target: Decimal
    hold_minutes: int
    slippage_pips: Decimal = Decimal("0.1")

    @classmethod
    def from_template(cls, template: dict, slippage_pips: Decimal = Decimal("0.1")) -> "LabelSpec":
        if "hold_minutes" not in template:
            raise TemplateMismatch("execution template has no hold; a label needs stop, target and hold")
        return cls(Decimal(template["stop"]), Decimal(template["target"]), int(template["hold_minutes"]), Decimal(str(slippage_pips)))


def assert_orders_match_labels(spec: LabelSpec, intents) -> None:
    """Refuse orders whose exit differs from the exit the model was trained on."""
    hold = timedelta(minutes=spec.hold_minutes)
    for intent in intents:
        if intent.stop_distance is None or to_decimal(intent.stop_distance) != spec.stop:
            raise TemplateMismatch(f"order stop {intent.stop_distance} differs from the label stop {spec.stop}")
        if intent.target_distance is None or to_decimal(intent.target_distance) != spec.target:
            raise TemplateMismatch(f"order target {intent.target_distance} differs from the label target {spec.target}")
        if intent.max_holding != hold:
            raise TemplateMismatch(f"order hold {intent.max_holding} differs from the label hold {hold}")


def outcome_table(candles, decisions, *, stop_distance: str, target_distance: str | None, hold: timedelta, config: SimConfig | None = None) -> pd.DataFrame:
    config = config or SimConfig(slippage_pips=Decimal("0"), adverse_cost_pips=Decimal("0"), fee_per_unit_side=Decimal("0"))
    rows = []
    for decision in decisions:
        record = {"decision_time": decision}
        ends = []
        for direction, name in ((1, "long"), (-1, "short")):
            intent = OrderIntent(
                decision_time=decision,
                instrument="EUR_USD",
                direction=direction,
                stop_distance=Decimal(stop_distance),
                target_distance=None if target_distance is None else Decimal(target_distance),
                max_holding=hold,
                strategy_id=f"label-{name}",
                model_id="label",
                timeframe="M5",
            )
            result = simulate(candles, [intent], config, engine="reference")
            if len(result.trades) != 1:
                record[f"net_{name}"] = None
                record[f"end_{name}"] = None
            else:
                trade = result.trades[0]
                notional = trade.entry_price * Decimal(trade.units)
                record[f"net_{name}"] = None if notional == 0 else trade.pnl / notional
                record[f"end_{name}"] = trade.exit_time
                ends.append(trade.exit_time)
        record["label_end"] = max(ends) if ends else None
        rows.append(record)
    return pd.DataFrame(rows)


def training_rows(table: pd.DataFrame, train_end: datetime) -> pd.DataFrame:
    decisions = list(table["decision_time"])
    ends = []
    for value in table["label_end"]:
        if value is None or pd.isna(value):
            ends.append(train_end + timedelta(days=3650))
        else:
            ends.append(value)
    mask = purge_mask(decisions, ends, train_end)
    kept = table.iloc[[i for i, ok in enumerate(mask) if ok]].copy()
    if kept.empty:
        return kept
    cross_val = [label_crosses(d, e, VALIDATION_START) for d, e in zip(kept["decision_time"], kept["label_end"])]
    cross_hold = [label_crosses(d, e, HOLDOUT_START) for d, e in zip(kept["decision_time"], kept["label_end"])]
    return kept.loc[[not a and not b for a, b in zip(cross_val, cross_hold)]].reset_index(drop=True)


@njit(cache=True)
def _side_outcome(direction, fill, open_ns, close_ns, o, h, l, entry_quote, stop_d, target_d, hold_ns, slip):
    """Exit of one side entered at bar `fill`. Returns (found, exit_price, entry_price, end_ns)."""
    n = len(open_ns)
    entry = entry_quote + slip if direction == 1 else entry_quote - slip
    if direction == 1:
        stop = entry - stop_d
        target = entry + target_d
    else:
        stop = entry + stop_d
        target = entry - target_d
    deadline = open_ns[fill] + hold_ns
    if open_ns[fill] >= deadline:
        price, _reason = _open_exit(direction, o[fill], stop, slip, REASON_TIME)
        return 1, price, entry, open_ns[fill]
    hit, price, _reason = _range_exit(direction, o[fill], h[fill], l[fill], stop, target, slip)
    if hit == 1:
        return 1, price, entry, close_ns[fill]
    for bar in range(fill + 1, n):
        if open_ns[bar] >= deadline:
            price, _reason = _open_exit(direction, o[bar], stop, slip, REASON_TIME)
            return 1, price, entry, open_ns[bar]
        hit, price, _reason = _range_exit(direction, o[bar], h[bar], l[bar], stop, target, slip)
        if hit == 1:
            return 1, price, entry, close_ns[bar]
    return 0, 0, entry, 0


@njit(cache=True)
def _label_walk(open_ns, close_ns, bid_o, bid_h, bid_l, ask_o, ask_h, ask_l, complete, quarantine, hole_after, stop_d, target_d, hold_ns, slip):
    n = len(open_ns)
    long_r = np.full(n, np.nan)
    short_r = np.full(n, np.nan)
    end_ns = np.full(n, -1, np.int64)
    fill = 0
    for i in range(n):
        # The order is decided at the close of bar i and filled at the first
        # completed bar that opens at or after that close, as in simulate().
        stamp = close_ns[i]
        if fill < i + 1:
            fill = i + 1
        while fill < n and open_ns[fill] < stamp:
            fill += 1
        entry_bar = fill
        while entry_bar < n and complete[entry_bar] == 0:
            entry_bar += 1
        if entry_bar >= n or quarantine[entry_bar] != 0:
            continue
        if _blocked(entry_bar, hold_ns, open_ns, hole_after, quarantine, complete):
            continue
        found_long, exit_long, entry_long, end_long = _side_outcome(
            1, entry_bar, open_ns, close_ns, bid_o, bid_h, bid_l, ask_o[entry_bar], stop_d, target_d, hold_ns, slip
        )
        found_short, exit_short, entry_short, end_short = _side_outcome(
            -1, entry_bar, open_ns, close_ns, ask_o, ask_h, ask_l, bid_o[entry_bar], stop_d, target_d, hold_ns, slip
        )
        if found_long == 0 or found_short == 0:
            continue
        long_r[i] = (exit_long - entry_long) / stop_d
        short_r[i] = (entry_short - exit_short) / stop_d
        end_ns[i] = end_long if end_long > end_short else end_short
    return long_r, short_r, end_ns


def template_outcomes(candles, spec: LabelSpec, *, pip_size: Decimal = Decimal("0.0001")) -> dict:
    """Long and short outcome of an order decided at every bar close, in multiples of the stop.

    +1.5 is a 1.5R gain, -1 is a full stop. `label_end_ns` is when both sides
    were resolved: the close of the bar that touched a stop or target, or the
    open of the bar that reached the hold. A bar whose outcome is not resolved
    before the tape ends has no label. Financing is not part of a label.
    """
    tape = candles if isinstance(candles, ExecutionTape) else prepare_tape(candles)
    stop_d = decimal_to_ticks(spec.stop)
    target_d = decimal_to_ticks(spec.target)
    if stop_d <= 0 or target_d <= 0 or spec.hold_minutes < 0:
        raise TemplateMismatch("a label needs a positive stop, a positive target and a non-negative hold")
    slip = decimal_to_ticks(to_decimal(spec.slippage_pips) * to_decimal(pip_size))
    long_r, short_r, end_ns = _label_walk(
        tape.open_ns,
        tape.close_ns,
        tape.bid_o,
        tape.bid_h,
        tape.bid_l,
        tape.ask_o,
        tape.ask_h,
        tape.ask_l,
        tape.complete,
        tape.quarantine,
        tape.hole_after,
        stop_d,
        target_d,
        int(spec.hold_minutes) * 60 * 1_000_000_000,
        slip,
    )
    return {"long_r": long_r, "short_r": short_r, "label_end_ns": end_ns, "decision_ns": tape.close_ns.copy()}


def training_mask(decision_ns, label_end_ns, train_end: datetime) -> np.ndarray:
    """Rows a fold may train on: decided and fully resolved at or before `train_end`.

    The comparison uses the time the outcome was actually resolved. A hold that
    runs across a weekend ends after the weekend, so a Friday decision before a
    fold boundary is purged even though its nominal hold is one hour.
    """
    decisions = np.asarray(decision_ns, dtype=np.int64)
    ends = np.asarray(label_end_ns, dtype=np.int64)
    limit = ns(train_end)
    mask = (ends >= 0) & (decisions <= limit) & (ends <= limit)
    for boundary in (VALIDATION_START, HOLDOUT_START):
        edge = ns(boundary)
        mask &= ~((decisions < edge) & (ends >= edge))
    return mask
