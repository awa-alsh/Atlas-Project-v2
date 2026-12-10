"""Evaluate one candidate on the walk-forward test windows.

Every number produced here comes from `atlas.execution.simulate` on EUR_USD M5
bid/ask candles. Signals of any research timeframe are formed on that
timeframe's completed bars and filled on the M5 tape, the finest tape V1.2
allows for execution. M1 is read only to verify stops.

The discovery simulation does not halt entries at an 8% drawdown. The whole
path is simulated and its drawdown is recorded; the 8% limit is applied as a
qualification gate in `assess_folds`.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.instruments import GRANULARITY_TIMEDELTA, RESEARCH_TIMEFRAMES, assert_research_timeframe, assert_simulated_instrument
from atlas.atlas_core.metrics import (
    OBJECTIVE_ID,
    assess_folds,
    below_evidence_floor,
    eligible_months,
    fold_metrics_from_result,
    trade_floor,
)
from atlas.atlas_core.policy import DISCOVERY_CONFIG, ENTRY_POLICY, EXECUTION_TIMEFRAME, cost_model_id
from atlas.atlas_core.rewards import (
    ALLOWED_HOLD_MINUTES,
    ALLOWED_RANGE_STOPS,
    ALLOWED_REWARD_RISKS,
    ALLOWED_STOP_PIPS,
    RANGE_FIXED_PIPS,
    RANGE_MAX_PIPS,
    RANGE_MIN_PIPS,
    RANGE_PERIOD,
    execution_template,
)
from atlas.atlas_core.splits import DEFAULT_FOLDS
from atlas.atlas_core.stops import StopCheck, verify_stops
from atlas.atlas_core.timealign import ns
from atlas.atlas_core.version import EVALUATOR_VERSION
from atlas.execution import SimConfig, prepare_tape, simulate
from atlas.local_research.dsl import (
    DIRECTION_MODES,
    SpecError,
    apply_direction_mode,
    candidate_id,
    canonical_family,
    intents_at,
    signal_directions,
    stamps_to_ns,
    thin_entries,
    validate_params,
)

# Completed bars of the signal timeframe kept before the first test window so
# that every indicator is warm on the first test bar.
WARMUP_BARS = 3000
# Days of execution tape kept after a test window: the longest hold allowed
# (fourteen days since V2.0.24; ten since V2.0.16; four before) plus a
# weekend and a holiday. No order is decided in the tail, so a candidate with
# a shorter hold has exited long before the tape ends either way, and its
# result is the same under the longer tail.
TAIL_DAYS = 20


def slice_key(calendar: dict | None) -> str:
    """Name of the calendar slice a candidate belongs to."""
    calendar = {key: value for key, value in (calendar or {}).items() if value is not None}
    if not calendar:
        return "general"
    if len(calendar) != 1:
        raise SpecError("one calendar restriction at a time")
    name, value = next(iter(calendar.items()))
    if name not in {"month", "weekday", "hour", "session"}:
        raise SpecError(f"unknown calendar restriction {name}")
    return f"{name}:{value}"


def make_candidate(
    family: str,
    timeframe: str,
    params: dict,
    calendar: dict | None,
    *,
    stop_pips: int,
    reward_risk: str,
    hold: int,
    direction: str = "both",
    instrument: str = "EUR_USD",
    range_stop: int = 0,
) -> dict:
    """A validated candidate. Its hash records family, timeframe, parameters, slice, exit, direction and pair.

    `family` is a single family or two joined by "+", for example "breakout+rsi".
    `range_stop` 0 is a fixed stop of `stop_pips`. 10, 15, 20 or 30 sizes the stop
    to that many tenths of the recent average range (spec V1.5.14); the fixed
    stop is then not used and is recorded as one value.
    """
    assert_simulated_instrument(instrument)
    range_stop = int(range_stop or 0)
    if range_stop not in ALLOWED_RANGE_STOPS:
        raise SpecError(f"range stop {range_stop} is not one of {ALLOWED_RANGE_STOPS}")
    if range_stop:
        stop_pips = RANGE_FIXED_PIPS
    family = canonical_family(family)
    timeframe = assert_research_timeframe(timeframe)
    calendar = {key: value for key, value in (calendar or {}).items() if value is not None}
    params = {name: int(value) for name, value in params.items()}
    validate_params(family, params, calendar=calendar)
    if direction not in DIRECTION_MODES:
        raise SpecError(f"unknown direction mode {direction}")
    if int(stop_pips) not in ALLOWED_STOP_PIPS:
        raise SpecError(f"stop of {stop_pips} pips is outside the search grid")
    if str(reward_risk) not in ALLOWED_REWARD_RISKS:
        raise SpecError(f"reward-to-risk {reward_risk} is outside the search grid")
    if int(hold) not in ALLOWED_HOLD_MINUTES:
        raise SpecError(f"hold of {hold} minutes is outside the search grid")
    if int(hold) * 60 < GRANULARITY_TIMEDELTA[timeframe].total_seconds():
        raise SpecError("hold is shorter than one bar of the strategy timeframe")
    execution = execution_template(int(stop_pips), str(reward_risk))
    candidate = {
        "family": family,
        "timeframe": timeframe,
        "params": params,
        "calendar": calendar,
        "slice": slice_key(calendar),
        "stop_pips": int(stop_pips),
        "reward_risk": str(reward_risk),
        "hold": int(hold),
        "direction": direction,
        "instrument": instrument,
        "range_stop": range_stop,
    }
    candidate["candidate_hash"] = candidate_id(
        family,
        timeframe,
        params,
        calendar,
        execution=execution,
        entry_policy=ENTRY_POLICY,
        hold_minutes=int(hold),
        direction_mode=direction,
        instrument=instrument,
        range_stop=range_stop,
    )
    return candidate


@dataclass
class SignalTape:
    """Completed bars of one strategy timeframe and the decision time of each."""

    frame: pd.DataFrame
    stamp_ns: np.ndarray
    fold_bounds: list
    _calendar: dict = field(default_factory=dict)
    _years: np.ndarray | None = None
    _eligible: dict = field(default_factory=dict)

    def eligible_bars(self, calendar: dict | None, fold_index: int) -> dict:
        """Bars per calendar year of one test window on which the calendar rule allows a decision."""
        key = (slice_key(calendar), fold_index)
        if key not in self._eligible:
            if self._years is None:
                self._years = pd.to_datetime(self.frame["close_time"], utc=True).dt.year.to_numpy()
            low, high = self.fold_bounds[fold_index]
            years = self._years[low:high][self.calendar_mask(calendar)[low:high]]
            values, counts = np.unique(years, return_counts=True)
            self._eligible[key] = {int(year): int(count) for year, count in zip(values.tolist(), counts.tolist())}
        return self._eligible[key]

    def calendar_mask(self, calendar: dict | None) -> np.ndarray:
        key = slice_key(calendar)
        if key not in self._calendar:
            from atlas.local_research.dsl import _calendar_mask

            self._calendar[key] = _calendar_mask(self.frame["close_time"], calendar or None)
        return self._calendar[key]


def _trim_warmup(frame: pd.DataFrame, first_test_start, warmup_bars: int) -> pd.DataFrame:
    close_ns = stamps_to_ns(frame["close_time"])
    first = int(np.searchsorted(close_ns, ns(first_test_start), side="left"))
    return frame.iloc[max(0, first - warmup_bars) :].reset_index(drop=True)


class DiscoveryContext:
    """Tapes for the discovery folds, loaded once and reused for every candidate."""

    def __init__(
        self,
        signal_frames: dict,
        execution_frame: pd.DataFrame,
        *,
        m1=None,
        folds=DEFAULT_FOLDS,
        config: SimConfig = DISCOVERY_CONFIG,
        engine: str = "numba",
        cache_size: int = 48,
        instrument: str = "EUR_USD",
        financing=None,
    ):
        from atlas.local_research.discovery import _slice_fold

        # The pair every frame here belongs to. A candidate for another pair is refused.
        self.instrument = assert_simulated_instrument(instrument)
        self.folds = tuple(folds)
        self.config = config
        # The financing schedule of spec V2.0.4. None only for a context built by hand from synthetic
        # candles; the config's constant rates are charged then, under a cost-model identity of their own.
        self.financing = financing
        self.cost_model = cost_model_id(config, financing)
        self.engine = engine
        self.m1 = m1
        self.execution_frames = [_slice_fold(execution_frame, fold.test_start, fold.test_end, tail_days=TAIL_DAYS) for fold in self.folds]
        self.execution_tapes = [prepare_tape(part, financing, self.instrument) for part in self.execution_frames]
        self.signals: dict[str, SignalTape] = {}
        first_start = self.folds[0].test_start
        for timeframe, frame in signal_frames.items():
            timeframe = assert_research_timeframe(timeframe)
            trimmed = _trim_warmup(frame.sort_values("close_time").reset_index(drop=True), first_start, WARMUP_BARS)
            stamp_ns = stamps_to_ns(trimmed["close_time"])
            bounds = []
            for fold in self.folds:
                low = int(np.searchsorted(stamp_ns, ns(fold.test_start), side="left"))
                high = int(np.searchsorted(stamp_ns, ns(fold.test_end), side="right"))
                bounds.append((low, high))
            self.signals[timeframe] = SignalTape(trimmed, stamp_ns, bounds)
        self._directions: OrderedDict = OrderedDict()
        self._cache_size = cache_size
        self._ranges: dict = {}

    @classmethod
    def from_snapshot(
        cls,
        parquet_root: Path,
        *,
        timeframes=RESEARCH_TIMEFRAMES,
        folds=DEFAULT_FOLDS,
        config: SimConfig = DISCOVERY_CONFIG,
        with_m1: bool = True,
        engine: str = "numba",
        instrument: str = "EUR_USD",
        financing=None,
    ) -> "DiscoveryContext":
        """Load pre-2024 tapes of one pair from a snapshot. Later year folders are never opened.

        The cross-market columns hold the other dollar pair and EUR_GBP: for
        EUR_USD the `gu_` columns are GBP_USD, for GBP_USD they are EUR_USD.
        Financing comes from the schedule of spec V2.0.4, rows up to 2023 only;
        a snapshot context is never built without it.
        """
        from atlas.atlas_core.features import triangle_residual
        from atlas.atlas_core.policy import discovery_financing
        from atlas.local_research.discovery import attach_cross_market, load_discovery_tape, load_m1_stop_index

        assert_simulated_instrument(instrument)
        if financing is None:
            financing = discovery_financing()
        partner = {"EUR_USD": "GBP_USD", "GBP_USD": "EUR_USD"}[instrument]
        parquet_root = Path(parquet_root)
        first_year = folds[0].test_start.year
        # Enough history for WARMUP_BARS bars before the first test window.
        start_years = {"M5": first_year - 1, "M15": first_year - 1, "M30": first_year - 1, "H1": first_year - 2, "H4": first_year - 4, "D": None}
        execution_frame = load_discovery_tape(parquet_root, instrument, EXECUTION_TIMEFRAME, start_year=first_year - 1)
        signal_frames = {}
        for timeframe in timeframes:
            timeframe = assert_research_timeframe(timeframe)
            start_year = start_years[timeframe]
            base = load_discovery_tape(parquet_root, instrument, timeframe, start_year=start_year)
            try:
                gbp = load_discovery_tape(parquet_root, partner, timeframe, start_year=start_year)
                eur_gbp = load_discovery_tape(parquet_root, "EUR_GBP", timeframe, start_year=start_year)
            except FileNotFoundError:
                # One-pair snapshots stay usable. The SMT and triangle families then give no signal.
                signal_frames[timeframe] = base
            else:
                frame = attach_cross_market(base, gbp, eur_gbp)
                if instrument == "GBP_USD":
                    # log(EUR_USD) - log(GBP_USD) - log(EUR_GBP) with the pairs in their own places, seen from the pound's side.
                    own_mid = (frame["bid_c"].astype(float) + frame["ask_c"].astype(float)) / 2
                    frame["triangle_residual"] = -triangle_residual(frame["gu_mid"].to_numpy(dtype=float), own_mid.to_numpy(), frame["eg_mid"].to_numpy(dtype=float))
                signal_frames[timeframe] = frame
        m1 = None
        if with_m1:
            m1 = load_m1_stop_index(parquet_root, start_year=first_year - 1, instrument=instrument)
        return cls(signal_frames, execution_frame, m1=m1, folds=folds, config=config, engine=engine, instrument=instrument, financing=financing)

    def variant(self, *, config: SimConfig | None = None, transform=None, drop_financing: bool = False) -> "DiscoveryContext":
        """Same signals and folds with a different cost setting or a transformed execution tape.

        Used for cost attribution and the 1.5x / 2x stress. The result is still
        produced by `simulate`. `drop_financing` takes the schedule off the
        tapes, so that the config's constant rates apply; with those set to
        zero it shows what financing cost.
        """
        other = object.__new__(DiscoveryContext)
        other.instrument = self.instrument
        other.folds = self.folds
        other.config = config or self.config
        other.financing = None if drop_financing else self.financing
        other.cost_model = cost_model_id(other.config, other.financing)
        other.engine = self.engine
        other.m1 = self.m1 if transform is None else None
        other.execution_frames = self.execution_frames if transform is None else [transform(part) for part in self.execution_frames]
        if transform is None and not drop_financing:
            other.execution_tapes = self.execution_tapes
        else:
            other.execution_tapes = [prepare_tape(part, other.financing, self.instrument) for part in other.execution_frames]
        other.signals = self.signals
        other._directions = self._directions
        other._cache_size = self._cache_size
        other._ranges = self._ranges
        return other

    def stop_distances(self, candidate: dict):
        """Stop distance in price units at every bar, for a stop sized to the recent range. None for a fixed stop.

        The average true range of the last RANGE_PERIOD completed bars, the signal bar included, times the
        candidate's multiple, held between RANGE_MIN_PIPS and RANGE_MAX_PIPS. Until that many bars exist the
        fixed stop is used.
        """
        multiple = int(candidate.get("range_stop", 0) or 0)
        if not multiple:
            return None
        timeframe = candidate["timeframe"]
        if timeframe not in self._ranges:
            frame = self.signals[timeframe].frame
            high = frame["bid_h"].to_numpy(dtype=float)
            low = frame["bid_l"].to_numpy(dtype=float)
            close = frame["bid_c"].to_numpy(dtype=float)
            before = np.concatenate([[close[0]], close[:-1]])
            true_range = np.maximum(high - low, np.maximum(np.abs(high - before), np.abs(low - before)))
            self._ranges[timeframe] = pd.Series(true_range).rolling(RANGE_PERIOD, min_periods=RANGE_PERIOD).mean().to_numpy()
        average = self._ranges[timeframe]
        pip = 0.0001
        distance = np.clip(average * multiple / 10.0, RANGE_MIN_PIPS * pip, RANGE_MAX_PIPS * pip)
        distance[~np.isfinite(average)] = int(candidate["stop_pips"]) * pip
        return np.round(distance, 5)

    def _signal(self, candidate: dict) -> np.ndarray:
        key = (candidate["timeframe"], candidate["family"], json.dumps(candidate["params"], sort_keys=True))
        cached = self._directions.get(key)
        if cached is not None:
            self._directions.move_to_end(key)
            return cached
        directions = signal_directions(candidate["family"], candidate["params"], self.signals[candidate["timeframe"]].frame).astype(np.int8)
        self._directions[key] = directions
        while len(self._directions) > self._cache_size:
            self._directions.popitem(last=False)
        return directions

    def decisions(self, candidate: dict) -> np.ndarray:
        """Direction decided at the close of every bar of the candidate's timeframe.

        The family signal with the candidate's direction mode applied, and zero
        on every bar outside its calendar slice. A fresh array on every call.
        """
        tape = self.signals[candidate["timeframe"]]
        directions = apply_direction_mode(self._signal(candidate), candidate["direction"])
        directions[~tape.calendar_mask(candidate["calendar"])] = 0
        return directions

    def evaluate(self, candidate: dict, *, keep_trades: bool | str = False) -> dict:
        """Simulate the candidate on every fold and apply the written gates.

        `keep_trades=True` returns the trade list; `"positive"` returns it only
        for a candidate with a positive score.
        """
        started = time.perf_counter()
        candidate = make_candidate(
            candidate["family"],
            candidate["timeframe"],
            candidate["params"],
            candidate.get("calendar"),
            stop_pips=candidate["stop_pips"],
            reward_risk=candidate["reward_risk"],
            hold=candidate["hold"],
            direction=candidate.get("direction", "both"),
            instrument=candidate.get("instrument", "EUR_USD"),
            range_stop=candidate.get("range_stop", 0),
        )
        if candidate["instrument"] != self.instrument:
            raise SpecError(f"this context holds {self.instrument} candles; the candidate is for {candidate['instrument']}")
        if candidate["timeframe"] not in self.signals:
            raise SpecError(f"timeframe {candidate['timeframe']} is not loaded")
        tape = self.signals[candidate["timeframe"]]
        execution = execution_template(candidate["stop_pips"], candidate["reward_risk"])
        directions = self.decisions(candidate)
        distances = self.stop_distances(candidate)
        folds = []
        check = StopCheck()
        kept_trades = []
        stopped_at = None
        for index, fold in enumerate(self.folds):
            low, high = tape.fold_bounds[index]
            window = directions[low:high]
            stamps = tape.stamp_ns[low:high]
            kept = thin_entries(window, stamps, candidate["hold"])
            intents = intents_at(
                kept,
                window,
                stamps,
                execution=execution,
                hold_minutes=candidate["hold"],
                strategy_id=candidate["candidate_hash"],
                model_id=candidate["family"],
                timeframe=candidate["timeframe"],
                instrument=self.instrument,
                stop_prices=None if distances is None else distances[low:high],
            )
            result = simulate(self.execution_tapes[index], intents, self.config, engine=self.engine, instrument=self.instrument)
            months = eligible_months(candidate["calendar"], fold.test_start, fold.test_end)
            # The trade floor of each test year depends on how many bars the candidate may decide on (V1.5.1).
            floors = {year: trade_floor(candidate["timeframe"], bars) for year, bars in tape.eligible_bars(candidate["calendar"], index).items()}
            metrics = fold_metrics_from_result(fold.fold_id, result, months, floors)
            if self.m1 is not None:
                fold_check = verify_stops(result.trades, *self.m1)
                metrics.raw["m1"] = fold_check.as_dict()
                check = check + fold_check
            folds.append(metrics)
            kept_trades.append((fold.fold_id, result.trades))
            if below_evidence_floor(metrics) is not None:
                # Below the evidence floor there is no score, whatever the later folds hold.
                stopped_at = fold.fold_id
                break
        verdict = assess_folds(folds, m1_unresolved=check.unresolved if self.m1 is not None else None)
        years = sorted({year for fold in folds for year in fold.years})
        payload = {
            "candidate_hash": candidate["candidate_hash"],
            "objective": OBJECTIVE_ID,
            "cost_model": self.cost_model,
            "financing_rule": "constant_rates" if self.financing is None else f"schedule:{self.financing.identity[:16]}",
            "evaluator": EVALUATOR_VERSION,
            "status": verdict.status,
            "qualified": verdict.qualified,
            "score": verdict.score,
            "selection_score": verdict.selection_score,
            "meets_target": verdict.meets_target,
            "reasons": verdict.reasons,
            "slice": candidate["slice"],
            "calendar": candidate["calendar"],
            "timeframe": candidate["timeframe"],
            "instrument": candidate["instrument"],
            "execution_timeframe": EXECUTION_TIMEFRAME,
            "family": candidate["family"],
            "params": candidate["params"],
            "direction": candidate["direction"],
            "stop_pips": candidate["stop_pips"],
            "range_stop": candidate["range_stop"],
            "stop": execution["stop"],
            "target": execution["target"],
            "reward_risk": execution["reward_risk"],
            "hold": candidate["hold"],
            "entry_policy": ENTRY_POLICY,
            "max_drawdown": max((fold.max_drawdown for fold in folds), default=0.0),
            "closed_trades": sum(fold.closed_trades for fold in folds),
            "years": years,
            "eligible_months": verdict.eligible_months,
            "m1": check.as_dict() if self.m1 is not None else None,
            "stopped_at": stopped_at,
            "folds": [
                {
                    "fold_id": fold.fold_id,
                    "geometric_monthly": fold.geometric_monthly,
                    "max_drawdown": fold.max_drawdown,
                    "closed_trades": fold.closed_trades,
                    "years": sorted(fold.years),
                    **fold.raw,
                }
                for fold in folds
            ],
            "runtime_sec": round(time.perf_counter() - started, 4),
        }
        if keep_trades is True or (keep_trades == "positive" and verdict.score is not None and verdict.score > 0):
            payload["trades"] = [
                {
                    "fold": fold_id,
                    "entry": trade.entry_time.isoformat(),
                    "exit": trade.exit_time.isoformat(),
                    "direction": trade.direction,
                    "units": trade.units,
                    "entry_price": str(trade.entry_price),
                    "exit_price": str(trade.exit_price),
                    "stop_price": str(trade.stop_price),
                    "target_price": None if trade.target_price is None else str(trade.target_price),
                    "pnl": str(trade.pnl),
                    "financing": str(trade.financing),
                    "reason": trade.exit_reason,
                }
                for fold_id, trades in kept_trades
                for trade in trades
            ]
        return payload


def candidate_from_payload(payload: dict) -> dict:
    """Rebuild the candidate definition stored with a ledger row."""
    return make_candidate(
        payload["family"],
        payload["timeframe"],
        payload["params"],
        payload.get("calendar"),
        stop_pips=payload["stop_pips"],
        reward_risk=payload["reward_risk"],
        hold=payload["hold"],
        direction=payload.get("direction", "both"),
        instrument=payload.get("instrument", "EUR_USD"),
        range_stop=payload.get("range_stop", 0),
    )
