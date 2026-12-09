"""Shared evaluator. Local and ML engines both call simulate(); neither computes P&L."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from atlas.atlas_core.financing import RATE_DEN, FinancingSchedule, annual_rate_millionths, day_number
from atlas.atlas_core.instruments import EXECUTION_INSTRUMENT, assert_simulated_instrument
from atlas.atlas_core.kernel import (
    REJECT_ABSTAIN,
    REJECT_INVALID_STOP,
    REJECT_MISSED,
    REJECT_NAMES,
    REJECT_NON_EXECUTION,
    REASON_NAMES,
    KernelResult,
    walk_reference,
)
from atlas.atlas_core.money import (
    MONEY_SCALE,
    PRICE_SCALE,
    decimal_to_ticks,
    fraction_micros,
    ratio,
    ticks_to_decimal,
    to_decimal,
)
from atlas.atlas_core.timealign import DEFAULT_ALIGNMENT_TZ, UTC, ensure_utc, from_ns, iter_rollovers, ns, zone
from atlas.atlas_core.version import EVALUATOR_VERSION


@dataclass(frozen=True)
class SimConfig:
    starting_equity: Decimal = Decimal("10000")
    risk_fraction: Decimal = Decimal("0.0025")
    max_drawdown: Decimal = Decimal("0.08")
    slippage_pips: Decimal = Decimal("0.1")
    adverse_cost_pips: Decimal | None = None
    fee_per_unit_side: Decimal = Decimal("0")
    # Constant annual financing rates. They apply only to a tape that carries no
    # financing schedule (hand-calculated fixtures). A tape prepared with the
    # schedule of spec V2.0.4 is charged the schedule's rate for each date instead.
    financing_long_annual: Decimal = Decimal("0.06")
    financing_short_annual: Decimal = Decimal("0.02")
    margin_rate: Decimal = Decimal("0.02")
    max_margin_fraction: Decimal = Decimal("1")
    pip_size: Decimal = Decimal("0.0001")
    latency: timedelta = timedelta(0)
    cost_multiplier: Decimal = Decimal("1")
    min_units: int = 1
    starting_peak: Decimal | None = None
    liquidation_policy: str = "next_open_after_mark_breach"

    def __post_init__(self) -> None:
        if self.liquidation_policy != "next_open_after_mark_breach":
            raise ValueError("unknown liquidation policy")
        if self.min_units < 1:
            raise ValueError("min_units must be positive")


@dataclass(frozen=True)
class Trade:
    strategy_id: str
    direction: int
    units: int
    entry_time: datetime
    exit_time: datetime
    entry_price: Decimal
    exit_price: Decimal
    pnl: Decimal
    fees: Decimal
    financing: Decimal
    exit_reason: str
    # The stop and target the position carried inside the kernel, and the close
    # of the bar in which the exit happened. M1 stop verification reads these
    # instead of rebuilding a stop from the entry price.
    stop_price: Decimal | None = None
    target_price: Decimal | None = None
    exit_bar_close: datetime | None = None
    # When the order was decided. Calendar eligibility and evidence years are
    # defined on the decision, which can precede the fill across a market close.
    decision_time: datetime | None = None


@dataclass(frozen=True)
class Rejection:
    strategy_id: str
    decision_time: datetime | None
    reason: str


@dataclass(frozen=True)
class ExecutionTape:
    """One candle tape converted to the integer arrays the kernel reads.

    Building this once per fold removes repeated conversion work from every
    candidate. It holds prices only; it cannot change what a fill costs.
    """

    open_ns: np.ndarray
    close_ns: np.ndarray
    bid_o: np.ndarray
    bid_h: np.ndarray
    bid_l: np.ndarray
    bid_c: np.ndarray
    ask_o: np.ndarray
    ask_h: np.ndarray
    ask_l: np.ndarray
    ask_c: np.ndarray
    quarantine: np.ndarray
    hole_after: np.ndarray
    complete: np.ndarray
    roll_ns: np.ndarray
    roll_mult: np.ndarray
    # Financing charged at each rollover, in millionths a year, for a long and
    # for a short (spec V2.0.4). None: the constant rates of SimConfig apply.
    roll_long: np.ndarray | None = None
    roll_short: np.ndarray | None = None
    financing_id: str | None = None

    def __len__(self) -> int:
        return int(len(self.open_ns))


@dataclass
class SimResult:
    trades: list[Trade]
    rejections: list[Rejection]
    # Marked equity after every bar close and realized cash at every exit, in
    # money ticks. The first point is the starting equity at the first bar open.
    curve_ns: np.ndarray
    curve_ticks: np.ndarray
    final_equity: Decimal
    realized_equity: Decimal
    max_drawdown: Decimal
    ruin: bool
    evaluator_version: str = EVALUATOR_VERSION
    open_position: bool = False
    engine: str = "reference"
    _equity_frame: pd.DataFrame | None = field(default=None, repr=False, compare=False)

    @property
    def equity_curve(self) -> pd.DataFrame:
        """The same curve as a frame of UTC times and Decimal equity. Built on first use."""
        if self._equity_frame is None:
            self._equity_frame = pd.DataFrame(
                {
                    "time": [from_ns(int(v)) for v in self.curve_ns.tolist()],
                    "equity": [ticks_to_decimal(v, MONEY_SCALE) for v in self.curve_ticks.tolist()],
                }
            )
        return self._equity_frame


def _price_array(frame: pd.DataFrame, column: str) -> np.ndarray:
    raw = frame[column]
    if pd.api.types.is_numeric_dtype(raw):
        values = raw.to_numpy(dtype=np.float64, copy=False)
        scaled = values * PRICE_SCALE
        ticks = np.rint(scaled)
        if np.isfinite(scaled).all() and np.max(np.abs(scaled - ticks), initial=0.0) <= 1e-4:
            return ticks.astype(np.int64)
    values = [decimal_to_ticks(to_decimal(item), PRICE_SCALE) for item in raw.tolist()]
    return np.asarray(values, dtype=np.int64)


def _ns_array(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(series):
        values = pd.to_datetime(series, utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        return (values // 1000) * 1000
    return np.asarray([ns(_as_utc(item)) for item in series.tolist()], dtype=np.int64)


def _flag(frame: pd.DataFrame, column: str, default: int) -> np.ndarray:
    if column not in frame.columns:
        return np.full(len(frame), default, dtype=np.int64)
    raw = frame[column]
    if raw.dtype == bool:
        return raw.to_numpy(dtype=bool).astype(np.int64)
    return np.asarray([1 if bool(v) else 0 for v in raw.tolist()], dtype=np.int64)


def _as_utc(value) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    return ensure_utc(value)


def widen_quotes(frame: pd.DataFrame, factor) -> pd.DataFrame:
    """Widen each bar's bid/ask by `factor` using that bar's open spread.

    The same extra is applied to open, high, low and close, so high/low order
    is unchanged. Spread stays inside the quotes and is not deducted again.
    """
    multiplier = to_decimal(factor)
    if multiplier < 1:
        raise ValueError("spread stress factor must be >= 1")
    out = frame.copy()
    if multiplier == 1:
        return out
    bid_cols = [c for c in ("bid_o", "bid_h", "bid_l", "bid_c") if c in out.columns]
    ask_cols = [c for c in ("ask_o", "ask_h", "ask_l", "ask_c") if c in out.columns]
    extras = []
    for bid_raw, ask_raw in zip(out["bid_o"].tolist(), out["ask_o"].tolist()):
        half = (to_decimal(ask_raw) - to_decimal(bid_raw)) / Decimal(2)
        extras.append((multiplier - 1) * half)
    for column in bid_cols:
        out[column] = [to_decimal(v) - extra for v, extra in zip(out[column].tolist(), extras)]
    for column in ask_cols:
        out[column] = [to_decimal(v) + extra for v, extra in zip(out[column].tolist(), extras)]
    return out


def _prepare_cfg(config: SimConfig) -> dict:
    cost_num, cost_den = ratio(config.cost_multiplier)
    slip_ticks = decimal_to_ticks(to_decimal(config.slippage_pips) * to_decimal(config.pip_size))
    slip = (slip_ticks * cost_num + cost_den - 1) // cost_den if slip_ticks else 0
    if config.adverse_cost_pips is None:
        adverse = slip * 2
    else:
        adverse_ticks = decimal_to_ticks(to_decimal(config.adverse_cost_pips) * to_decimal(config.pip_size))
        adverse = (adverse_ticks * cost_num + cost_den - 1) // cost_den if adverse_ticks else 0
    fee_ticks = decimal_to_ticks(config.fee_per_unit_side, MONEY_SCALE)
    fee_side = (fee_ticks * cost_num + cost_den - 1) // cost_den if fee_ticks else 0
    equity = decimal_to_ticks(config.starting_equity, MONEY_SCALE)
    peak = equity if config.starting_peak is None else decimal_to_ticks(config.starting_peak, MONEY_SCALE)
    return {
        "starting_equity": equity,
        "starting_peak": peak,
        "risk_micros": fraction_micros(config.risk_fraction),
        "max_dd_micros": fraction_micros(config.max_drawdown),
        "slippage": slip,
        "adverse": adverse,
        "fee_side": fee_side,
        # The annual rates themselves travel with the rollovers (`roll_long`, `roll_short`), in millionths.
        "rate_den": RATE_DEN,
        "margin_micros": fraction_micros(config.margin_rate),
        "max_margin_micros": fraction_micros(config.max_margin_fraction),
        "cost_num": cost_num,
        "cost_den": cost_den,
        "min_units": int(config.min_units),
    }


def _drawdown(equity_ticks, initial: int) -> Decimal:
    """Largest fall from the running peak, as an exact Decimal fraction.

    The running peak starts at `initial`. The search for the worst point runs on
    floats; the reported value is recomputed exactly from the integer ticks.
    """
    ticks = np.asarray(equity_ticks, dtype=np.int64)
    if ticks.size == 0:
        return Decimal(0)
    peak = np.maximum(np.maximum.accumulate(ticks), np.int64(initial))
    valid = peak > 0
    if not valid.any():
        return Decimal(0)
    fall = np.zeros(ticks.shape[0], dtype=np.float64)
    fall[valid] = (peak[valid] - ticks[valid]) / peak[valid]
    worst = float(fall.max())
    if worst <= 0.0:
        return Decimal(0)
    near = np.flatnonzero(fall >= worst - 1e-12)
    pairs = np.unique(np.stack([peak[near], ticks[near]], axis=1), axis=0)
    return max(Decimal(int(top) - int(low)) / Decimal(int(top)) for top, low in pairs.tolist())


def prepare_tape(candles: pd.DataFrame, financing: FinancingSchedule | None = None, instrument: str = EXECUTION_INSTRUMENT) -> ExecutionTape:
    """Validate a candle frame and convert it to kernel arrays.

    With a financing schedule, every rollover carries that pair's long and
    short rate for its New York date (spec V2.0.4). Without one the tape
    carries no rates and `simulate` charges the constant rates of its config.
    """
    frame = candles
    if frame.empty:
        raise ValueError("execution tape is empty")
    required = {"open_time", "close_time", "bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"execution tape missing {sorted(missing)}")
    frame = frame.sort_values("open_time").reset_index(drop=True)
    if frame["open_time"].duplicated().any():
        raise ValueError("execution tape has duplicate open times")
    start = frame["open_time"].iloc[0] - timedelta(days=3)
    end = frame["close_time"].iloc[-1] + timedelta(days=3)
    rolls = list(iter_rollovers(start, end))
    roll_long = roll_short = financing_id = None
    if financing is not None:
        new_york = zone(DEFAULT_ALIGNMENT_TZ)
        roll_days = [day_number(instant.astimezone(new_york).date()) for instant, _ in rolls]
        roll_long, roll_short = financing.rates_at(roll_days, instrument)
        financing_id = financing.identity
    return ExecutionTape(
        open_ns=_ns_array(frame["open_time"]),
        close_ns=_ns_array(frame["close_time"]),
        bid_o=_price_array(frame, "bid_o"),
        bid_h=_price_array(frame, "bid_h"),
        bid_l=_price_array(frame, "bid_l"),
        bid_c=_price_array(frame, "bid_c"),
        ask_o=_price_array(frame, "ask_o"),
        ask_h=_price_array(frame, "ask_h"),
        ask_l=_price_array(frame, "ask_l"),
        ask_c=_price_array(frame, "ask_c"),
        quarantine=_flag(frame, "quarantine", 0),
        hole_after=_flag(frame, "hole_after", 0),
        complete=_flag(frame, "complete", 1),
        roll_ns=np.asarray([ns(item[0]) for item in rolls], dtype=np.int64),
        roll_mult=np.asarray([item[1] for item in rolls], dtype=np.int64),
        roll_long=roll_long,
        roll_short=roll_short,
        financing_id=financing_id,
    )


def simulate(candles, intents, config: SimConfig | None = None, engine: str = "reference", instrument: str = EXECUTION_INSTRUMENT) -> SimResult:
    """Run ordered intents through the kernel. `candles` is a frame or a prepared ExecutionTape.

    `instrument` is the pair the candles belong to. An intent for any other pair
    is rejected. Without it the pair is EUR_USD, as before V1.5.8.
    """
    if engine not in {"reference", "numba"}:
        raise ValueError("engine must be reference or numba")
    assert_simulated_instrument(instrument)
    config = config or SimConfig()
    if config.liquidation_policy != "next_open_after_mark_breach":
        raise ValueError("unknown liquidation policy")
    tape = candles if isinstance(candles, ExecutionTape) else prepare_tape(candles)
    open_ns = tape.open_ns
    complete_flags = tape.complete
    n_bars = len(open_ns)
    prepared_rejects: list[Rejection] = []
    fill_idx = []
    direction = []
    stop_dist = []
    target_dist = []
    hold_ns = []
    strategy_code = []
    origin_index = []
    strategy_ids: list[str] = []
    decision_times: list[datetime | None] = []
    latency_ns = int(config.latency.total_seconds() * 1_000_000_000)

    ordered = sorted(list(intents), key=lambda item: (ensure_utc(item.decision_time), item.strategy_id))
    for intent in ordered:
        decision = ensure_utc(intent.decision_time)
        if intent.direction == 0:
            prepared_rejects.append(Rejection(intent.strategy_id, decision, "ABSTAIN"))
            continue
        if intent.instrument != instrument:
            prepared_rejects.append(Rejection(intent.strategy_id, decision, "NON_EXECUTION_INSTRUMENT"))
            continue
        if intent.stop_distance is None or to_decimal(intent.stop_distance) <= 0:
            prepared_rejects.append(Rejection(intent.strategy_id, decision, "INVALID_STOP"))
            continue
        if intent.max_holding is None:
            prepared_rejects.append(Rejection(intent.strategy_id, decision, "INVALID_STOP"))
            continue
        target = intent.target_distance
        if target is not None and to_decimal(target) <= 0:
            prepared_rejects.append(Rejection(intent.strategy_id, decision, "INVALID_STOP"))
            continue
        stamp = ns(decision) + latency_ns
        idx = int(np.searchsorted(open_ns, stamp, side="left"))
        while idx < n_bars and int(complete_flags[idx]) == 0:
            idx += 1
        if idx >= n_bars or int(open_ns[idx]) < stamp:
            prepared_rejects.append(Rejection(intent.strategy_id, decision, "MISSED_BAR"))
            continue
        fill_idx.append(idx)
        direction.append(int(intent.direction))
        stop_dist.append(decimal_to_ticks(intent.stop_distance))
        target_dist.append(-1 if target is None else decimal_to_ticks(target))
        hold_ns.append(int(intent.max_holding.total_seconds() * 1_000_000_000))
        strategy_code.append(len(strategy_ids))
        origin_index.append(len(strategy_ids))
        strategy_ids.append(intent.strategy_id)
        decision_times.append(decision)

    cfg = _prepare_cfg(config)
    if tape.roll_long is None or tape.roll_short is None:
        # No schedule on the tape: the constant rates of the config on every rollover.
        roll_long = np.full(len(tape.roll_ns), annual_rate_millionths(config.financing_long_annual), dtype=np.int64)
        roll_short = np.full(len(tape.roll_ns), annual_rate_millionths(config.financing_short_annual), dtype=np.int64)
    else:
        roll_long, roll_short = tape.roll_long, tape.roll_short
    arrays = dict(
        open_ns=open_ns,
        close_ns=tape.close_ns,
        bid_o=tape.bid_o,
        bid_h=tape.bid_h,
        bid_l=tape.bid_l,
        bid_c=tape.bid_c,
        ask_o=tape.ask_o,
        ask_h=tape.ask_h,
        ask_l=tape.ask_l,
        ask_c=tape.ask_c,
        quarantine=tape.quarantine,
        hole_after=tape.hole_after,
        complete=tape.complete,
        fill_idx=np.asarray(fill_idx, dtype=np.int64),
        direction=np.asarray(direction, dtype=np.int64),
        stop_dist=np.asarray(stop_dist, dtype=np.int64),
        target_dist=np.asarray(target_dist, dtype=np.int64),
        hold_ns=np.asarray(hold_ns, dtype=np.int64),
        strategy_code=np.asarray(strategy_code, dtype=np.int64),
        origin_index=np.asarray(origin_index, dtype=np.int64),
        roll_ns=tape.roll_ns,
        roll_mult=tape.roll_mult,
        roll_long=roll_long,
        roll_short=roll_short,
        cfg=cfg,
    )
    if engine == "numba":
        from atlas.atlas_core.simulator_numba import walk_numba

        raw: KernelResult = walk_numba(**arrays)
    else:
        raw = walk_reference(**arrays)

    close_ns = tape.close_ns
    trades = [
        Trade(
            strategy_id=strategy_ids[item.intent_index],
            direction=item.direction,
            units=item.units,
            entry_time=from_ns(item.entry_ns),
            exit_time=from_ns(item.exit_ns),
            entry_price=ticks_to_decimal(item.entry_price, PRICE_SCALE),
            exit_price=ticks_to_decimal(item.exit_price, PRICE_SCALE),
            pnl=ticks_to_decimal(item.pnl, MONEY_SCALE),
            fees=ticks_to_decimal(item.fees, MONEY_SCALE),
            financing=ticks_to_decimal(item.financing, MONEY_SCALE),
            exit_reason=REASON_NAMES[item.reason],
            stop_price=ticks_to_decimal(item.stop, PRICE_SCALE),
            target_price=None if item.target < 0 else ticks_to_decimal(item.target, PRICE_SCALE),
            exit_bar_close=from_ns(int(close_ns[item.exit_idx])),
            decision_time=decision_times[item.intent_index],
        )
        for item in raw.trades
    ]
    rejections = list(prepared_rejects)
    for item in raw.rejections:
        rejections.append(
            Rejection(
                strategy_ids[item.intent_index],
                decision_times[item.intent_index],
                REJECT_NAMES.get(item.code, str(item.code)),
            )
        )
    initial = int(cfg["starting_equity"])
    curve_ns = np.concatenate((np.asarray([int(open_ns[0])], dtype=np.int64), np.asarray(raw.equity_ns, dtype=np.int64)))
    curve_ticks = np.concatenate((np.asarray([initial], dtype=np.int64), np.asarray(raw.equity_ticks, dtype=np.int64)))
    final_mark = ticks_to_decimal(int(curve_ticks[-1]), MONEY_SCALE)
    return SimResult(
        trades=trades,
        rejections=rejections,
        curve_ns=curve_ns,
        curve_ticks=curve_ticks,
        final_equity=final_mark,
        realized_equity=ticks_to_decimal(raw.cash_ticks, MONEY_SCALE),
        max_drawdown=_drawdown(curve_ticks, initial),
        ruin=bool(raw.ruin or final_mark <= 0),
        open_position=raw.open_trade is not None,
        engine=engine,
    )


# Silence unused imports if a caller inspects rejection constants via this module.
_REJECTION_EXPORTS = (REJECT_ABSTAIN, REJECT_INVALID_STOP, REJECT_MISSED, REJECT_NON_EXECUTION)
_ = _REJECTION_EXPORTS
_UTC = UTC
