"""Direct barrier research (spec V2.0.24).

A signal is judged here as the trade it would be: a stop, a target and a hold,
filled by `atlas.execution.simulate` on the M5 tape, and passed or failed by
the idea screen. No relationship test stands in front of it. The stop, the
reward-to-risk and the hold are set independently of one another.

For every variant, besides the screen's verdict:

- the trades of the run the screen judged, taken apart: how each ended (target,
  stop, time), its excursions, and its cost split into the entry half-spread,
  the exit half-spread, slippage and financing;
- the same entries and exits simulated at the mid price with no cost at all,
  which is the gross result of the trade and not an estimate;
- the same at 1.5x costs;
- randomized entries matched to the signal's own entries by year, weekday and
  hour, with the same sides, the same number and the same exit, which say
  what the exit geometry earns without the signal.

Every number about a trade's profit comes from `simulate`. The excursions and
the cost split are arithmetic on the simulator's own trades and tape; they are
diagnostics and never an input to a signal. Every variant is counted by the
screen; every set of baselines and every cost attribution is counted as an
experiment of its own (V2.0.7). Only pre-2024 candles are read.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.accounting import record_experiment, research_count
from atlas.atlas_core.metrics import eligible_months, fold_metrics_from_result
from atlas.atlas_core.money import PRICE_SCALE, decimal_to_ticks
from atlas.atlas_core.rewards import execution_template
from atlas.atlas_core.timealign import ns
from atlas.execution import simulate
from atlas.local_research.dsl import intents_at, thin_entries
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.screen import DEFAULT_DIR as SCREEN_DIR
from atlas.local_research.screen import STRESS_FACTOR, monthly_t, screen_and_record, widen_tape

UTC = timezone.utc
DEFAULT_DIR = Path("research") / "barriers"
PIP = 0.0001
PIP_TICKS = int(PRICE_SCALE * Decimal("0.0001"))
BASELINE_SEEDS = 10
# A target is not set beyond this many pips times the square root of the hold in days: about two and a half times
# an average daily range of 80 pips, grown with the square root of time. Written before any variant here was run.
TARGET_CAP_PIPS_PER_ROOT_DAY = 200.0
ALL_RATIOS = ("1.0", "1.5", "2.0", "2.5", "3.0", "4.0", "5.0")
IN_BAR = ("stop", "target")
STOPPED = ("stop", "gap_stop")


def target_cap(hold_minutes: int) -> float:
    return TARGET_CAP_PIPS_PER_ROOT_DAY * math.sqrt(int(hold_minutes) / 1440.0)


@dataclass(frozen=True)
class Geometry:
    """One exit: a fixed stop in pips or a stop of `range_stop` tenths of atr(14), a reward-to-risk and a hold."""

    stop_pips: int
    reward_risk: str
    hold: int
    range_stop: int = 0

    def label(self) -> str:
        stop = f"{self.range_stop / 10:g} ATR" if self.range_stop else f"{self.stop_pips}p"
        return f"{stop} 1:{float(self.reward_risk):g} {self.hold}m"


def geometry_grid(plan: dict, ratios=ALL_RATIOS, atr: tuple = ()) -> list:
    """Fixed stops by hold, every ratio whose target is inside the cap; and stops sized to the range, at one hold, at the ratios given.

    `plan` maps a hold to its stops. `atr` is (hold, (range stops), (ratios)).
    """
    out = []
    for hold, stops in plan.items():
        for stop in stops:
            out += [Geometry(stop, ratio, hold) for ratio in ratios if stop * float(ratio) <= target_cap(hold) + 1e-9]
    if atr:
        hold, multiples, atr_ratios = atr
        out += [Geometry(30, ratio, hold, multiple) for multiple in multiples for ratio in atr_ratios]
    return out


# Exit plans by signal timeframe, written before any variant here was run. Each hold gets stops that a move of that
# length can reach; every ratio up to the target cap is tried at every stop, so the stop never grows with the ratio.
PLANS = {
    "H1": dict(plan={60: (10, 15), 240: (15, 20), 480: (20, 30), 1440: (30, 50)}, atr=(480, (10, 20), ("1.0", "2.0", "3.0"))),
    "H4": dict(plan={1440: (30, 50), 4320: (50, 75), 10080: (75, 100, 150)}, atr=(4320, (10, 20), ("1.0", "2.0", "3.0"))),
    "D": dict(plan={1440: (50,), 4320: (75,), 10080: (100, 150), 20160: (150, 200)}, atr=(10080, (5, 10), ("1.0", "2.0", "3.0"))),
}


def plan_geometries(timeframe: str) -> list:
    return geometry_grid(PLANS[timeframe]["plan"], atr=PLANS[timeframe]["atr"])


@dataclass(frozen=True)
class Signal:
    name: str
    family: str
    timeframe: str
    params: dict
    reason: str


# The pilot (V2.0.24), written before it was run: four common entries on H4 bars, each with every exit of the H4 plan.
PILOT = (
    Signal("h4_momentum_1d", "momentum", "H4", {"lookback": 6, "threshold_pips": 20},
           "Momentum continuation: after a move of more than 20 pips over the last day (six H4 bars), trade in its direction."),
    Signal("h4_mean_reversion_5d", "mean_reversion", "H4", {"lookback": 30, "z": 2},
           "Mean reversion: a close two standard deviations from its five-day (30 bar) mean is faded."),
    Signal("h4_breakout_5d", "breakout", "H4", {"lookback": 30},
           "Breakout: a close above the highest close of the last five days (30 H4 bars) is bought, one below the lowest is sold."),
    Signal("h4_liquidity_sweep", "liquidity_sweep", "H4", {"width": 3},
           "Liquidity sweep: a bar trades beyond the last confirmed swing high or low (three bars either side) and closes back inside; trade back into the range."),
)


def pilot_blocks() -> list:
    return [Block(f"barrier_pilot_{signal.name}", signal, tuple(plan_geometries(signal.timeframe))) for signal in PILOT]


# The second stage (V2.0.24), written while the pilot ran and before its report: the rest of the owner's list of entries,
# on H1 and daily bars, each with the whole plan of its timeframe. Parameters are the usual textbook ones, not chosen on data.
BREADTH = (
    Signal("h1_pullback_in_trend", "ma_trend+rsi", "H1", {"ma_trend.fast": 24, "ma_trend.slow": 120, "rsi.period": 14, "rsi.low": 30, "rsi.high": 70},
           "Pullback: buy when the 14-hour RSI is below 30 while the one-day average is above the five-day average; sell the mirror image."),
    Signal("h1_asian_range_break", "session_range_break", "H1", {"start_hour": 0, "length": 7, "buffer_pips": 0, "follow": 1},
           "Session breakout: after 07:00 UTC, a close beyond the 00:00 to 07:00 UTC range is traded in the direction of the break."),
    Signal("h1_prev_day_fade", "prev_day_break", "H1", {"buffer_pips": 0, "follow": 0},
           "Previous day's high and low: a close beyond the previous trading day's extreme is faded, as a run on the stops there that does not hold."),
    Signal("h1_fvg_retest", "fvg", "H1", {"min_gap_pips": 3, "max_age": 24, "retest": 1},
           "Fair value gap: three hourly bars that leave a gap of at least 3 pips; trade in the gap's direction when price first comes back into it within a day."),
    Signal("h1_smt_divergence", "smt", "H1", {"lookback": 10},
           "Cross-market divergence: EUR_USD makes a new 10-hour low that GBP_USD does not (or a high), and the move is faded."),
    Signal("h1_gbp_leads", "partner_move", "H1", {"lookback": 24, "threshold_pips": 30, "follow": 1},
           "Relative currency strength: when GBP_USD has moved more than 30 pips in a day, the dollar's move is broad and EUR_USD is traded the same way."),
    Signal("h1_month_end_fix", "clock+turn_of_month", "H1", {"clock.hour": 14, "clock.side": 0, "turn_of_month.last": 1, "turn_of_month.first": 0},
           "Calendar: on the last weekday of the month, sell EUR_USD at 14:00 UTC, ahead of the London 4 pm fix, when dollar demand for month-end rebalancing is reported."),
    Signal("h4_mtf_breakout", "breakout+ma_trend", "H4", {"breakout.lookback": 30, "ma_trend.fast": 30, "ma_trend.slow": 120},
           "Multi-timeframe confirmation: a five-day breakout on H4 bars, taken only in the direction of the 20-day trend (5-day average against 20-day average)."),
    Signal("d_momentum_20", "momentum", "D", {"lookback": 20, "threshold_pips": 0},
           "Time-series momentum: the sign of the last month's move (20 daily bars) is followed."),
    Signal("d_breakout_20", "breakout", "D", {"lookback": 20},
           "Breakout: a daily close beyond the last 20 days' closing range is followed."),
    Signal("d_mean_reversion_10", "mean_reversion", "D", {"lookback": 10, "z": 2},
           "Mean reversion: a daily close two standard deviations from its 10-day mean is faded."),
    Signal("d_prev_week_break", "prev_week_break", "D", {"buffer_pips": 0, "follow": 1},
           "Previous week's high and low: a daily close beyond the previous week's extreme is followed."),
)
CALENDAR_FAMILIES = ("clock", "turn_of_month", "nth_weekday", "turn_of_quarter", "time_of_day", "month_end_displace")


def breadth_blocks() -> list:
    out = []
    for signal in BREADTH:
        calendar = any(part in CALENDAR_FAMILIES for part in signal.family.split("+"))
        out.append(Block(f"barrier_breadth_{signal.name}", signal, tuple(plan_geometries(signal.timeframe)), match="year" if calendar else "weekday_hour"))
    return out


# Batch A (V2.0.25), owner-approved: month-end displacement bands and H4 |z| fade bands only; small fixed exits.
# Written before the stage ran. FVG gap sizing, Batch B and Batch C are not in this stage.
BATCH_A_EXITS = (
    Geometry(20, "2.0", 240), Geometry(20, "4.0", 240), Geometry(20, "2.0", 480), Geometry(20, "4.0", 480),
    Geometry(30, "2.0", 240), Geometry(30, "4.0", 240), Geometry(30, "2.0", 480), Geometry(30, "4.0", 480),
)
BATCH_A = (
    Signal("h1_month_end_displace_0", "month_end_displace", "H1",
           {"hour": 14, "side": 0, "last": 1, "first": 0, "displace_tenths": 0},
           "Control: sell EUR_USD at 14:00 UTC on the last weekday of the month, with no displacement filter (same entry as the breadth month-end lead)."),
    Signal("h1_month_end_displace_10", "month_end_displace", "H1",
           {"hour": 14, "side": 0, "last": 1, "first": 0, "displace_tenths": 10},
           "Month-end London-fix sell, only when |close − prior trading day's mid| / atr(14) is at least 1.0."),
    Signal("h1_month_end_displace_15", "month_end_displace", "H1",
           {"hour": 14, "side": 0, "last": 1, "first": 0, "displace_tenths": 15},
           "Month-end London-fix sell, only when |close − prior trading day's mid| / atr(14) is at least 1.5."),
    Signal("h1_month_end_displace_20", "month_end_displace", "H1",
           {"hour": 14, "side": 0, "last": 1, "first": 0, "displace_tenths": 20},
           "Month-end London-fix sell, only when |close − prior trading day's mid| / atr(14) is at least 2.0."),
    Signal("h4_z_fade_20", "z_fade", "H4", {"lookback": 30, "z_tenths": 20},
           "Mean reversion: fade a close whose 30-bar (five-day) z-score has absolute value at least 2.0."),
    Signal("h4_z_fade_25", "z_fade", "H4", {"lookback": 30, "z_tenths": 25},
           "Mean reversion: fade a close whose 30-bar (five-day) z-score has absolute value at least 2.5."),
    Signal("h4_z_fade_30", "z_fade", "H4", {"lookback": 30, "z_tenths": 30},
           "Mean reversion: fade a close whose 30-bar (five-day) z-score has absolute value at least 3.0."),
)


def batch_a_blocks() -> list:
    out = []
    for signal in BATCH_A:
        calendar = any(part in CALENDAR_FAMILIES for part in signal.family.split("+"))
        out.append(Block(f"barrier_batch_a_{signal.name}", signal, BATCH_A_EXITS, match="year" if calendar else "weekday_hour"))
    return out


def record_batch_a_allocation(screen_dir: Path = SCREEN_DIR) -> tuple:
    """Count the choice of Batch A from the pilot/breadth/rejected results. Idempotent."""
    blocks = batch_a_blocks()
    definition = {
        "kind": "barrier_stage_choice",
        "after": ["pilot", "breadth", "rejected"],
        "next": ["batch_a"],
        "omit": ["batch_b", "batch_c", "h1_fvg_gap_sizing"],
        "blocks": [block.name for block in blocks],
        "variants": sum(len(block.candidates()) for block in blocks),
        "exits": [{"stop_pips": g.stop_pips, "reward_risk": g.reward_risk, "hold": g.hold} for g in BATCH_A_EXITS],
        "owner": "Approve Batch A: month-end displacement + H4 mean-reversion |z| bands only; small fixed exits; stop and report; no B/C yet",
    }
    result = {
        "source": "research/barriers/CONSOLIDATED_REPORT.md",
        "leads": ["h1_month_end_fix mean z +2.28 best t ~1.77", "h4_mean_reversion_5d mean z +1.04"],
        "falsifiers": {
            "month_end_displace": "no band beats the flat control on gross z across neighbours and 2017-2020",
            "z_fade": "no monotonic improvement across |z| bands 2, 2.5, 3",
        },
    }
    return record_experiment(Path(screen_dir), "allocation", definition, engine="barrier", hypothesis="barrier_research", result=result)


# Signals the relationship test turned down, run with barriers (V2.0.24). The rule, written before any of them was run
# with a stop and a target. The pool: hypotheses in research memory on H1, H4 or D bars that had enough signals in every
# period to be judged and were not promoted. Taken from it: every one judged "too uncertain" (positive after costs in
# every period, t under 2); every expression judged "weaker than costs" (a move of one sign in every period, smaller than
# its cost); the two trained models judged "weaker than costs" with the largest t before costs; and, as a control, eight
# drawn with a fixed seed from the expressions judged "unstable" or "no information". Nothing from 2024 on exists in memory.
REJECTED_POOL = ("too_uncertain", "weaker_than_costs", "unstable", "no_information", "wrong_way")
REJECTED_CONTROL = 8
REJECTED_SEED = 2024_12_10
STOPS_FOR_HOLD = {60: (10, 15), 120: (15, 20), 240: (15, 20), 480: (20, 30), 960: (30, 50), 1440: (30, 50), 2880: (50, 75), 4320: (50, 75), 5760: (75, 100),
                  7200: (75, 100), 10080: (75, 100), 14400: (100, 150), 20160: (100, 150)}
LONGER_HOLD = {60: 240, 120: 480, 240: 480, 480: 1440, 960: 1440, 1440: 4320, 2880: 10080, 4320: 10080, 5760: 10080, 7200: 10080, 14400: 20160}
REJECTED_RATIOS = ("1.0", "2.0", "3.0", "5.0")


def rejected_sample(memory_db: Path) -> list:
    """The previously rejected hypotheses the rule above takes, as rows of research memory, read without writing."""
    import sqlite3

    connection = sqlite3.connect(f"file:{Path(memory_db).as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    marks = ",".join("?" * len(REJECTED_POOL))
    rows = [dict(row) for row in connection.execute(
        f"SELECT id, source, status, timeframe, hold_minutes, statement, summary_json FROM hypotheses WHERE timeframe IN ('H1', 'H4', 'D') AND status IN ({marks}) ORDER BY id", REJECTED_POOL)]
    connection.close()
    for row in rows:
        row["summary"] = json.loads(row.pop("summary_json") or "{}")
        row["model"] = row["source"].startswith("ml_")
    chosen = [row for row in rows if row["status"] == "too_uncertain"]
    chosen += [row for row in rows if row["status"] == "weaker_than_costs" and not row["model"]]
    models = sorted((row for row in rows if row["status"] == "weaker_than_costs" and row["model"]), key=lambda row: -(row["summary"].get("gross_t") or -1e9))
    chosen += models[:2]
    control = [row for row in rows if row["status"] in ("unstable", "no_information") and not row["model"]]
    picked = np.random.default_rng(REJECTED_SEED).choice(len(control), size=min(REJECTED_CONTROL, len(control)), replace=False)
    chosen += [dict(control[index], control=True) for index in sorted(picked.tolist())]
    return chosen


def rejected_blocks(memory_db: Path) -> list:
    """A block for each rejected hypothesis: its own signal, its own hold and one longer, two stops for each hold and four ratios."""
    blocks = []
    for row in rejected_sample(memory_db):
        summary, hold = row["summary"], int(row["hold_minutes"])
        family = "pred" if row["model"] else "expr"
        params = {"id": int(summary["expression_id"]), "k": int(summary["k"]), "follow": int(summary["follow"])}
        holds = [hold] + ([LONGER_HOLD[hold]] if hold in LONGER_HOLD else [])
        geometries = geometry_grid({value: STOPS_FOR_HOLD[value] for value in holds}, ratios=REJECTED_RATIOS)
        side = "with" if params["follow"] else "against"
        reason = (f"{row['id']}, rejected by the relationship test as {row['status'].replace('_', ' ')}{' (a control drawn at random)' if row.get('control') else ''}: "
                  f"{side} {summary.get('expression')} on {row['timeframe']} bars, measured over {hold} minutes at {summary.get('gross_pips', 0):+.2f} pips before costs "
                  f"and {summary.get('net_pips', 0):+.2f} after (t {summary.get('net_t') or 0:+.2f}). Run again as trades with stops and targets.")
        signal = Signal(f"rejected_{row['id'].replace('-', '').lower()}", family, row["timeframe"], params, reason)
        blocks.append(Block(f"barrier_rejected_{row['id'].replace('-', '').lower()}", signal, tuple(geometries)))
    return blocks


def variants(signal: Signal, geometries: list) -> list:
    return [
        make_candidate(signal.family, signal.timeframe, signal.params, None, stop_pips=g.stop_pips, reward_risk=g.reward_risk, hold=g.hold, range_stop=g.range_stop)
        for g in geometries
        if g.hold * 60 >= {"M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D": 86400}[signal.timeframe]
    ]


# ----- simulation of given entries ------------------------------------------------


def candidate_entries(context: DiscoveryContext, candidate: dict) -> list:
    """Per period: the indices that become orders, the directions, the decision times and the stop distances, exactly as `evaluate` builds them."""
    tape = context.signals[candidate["timeframe"]]
    directions = context.decisions(candidate)
    distances = context.stop_distances(candidate)
    out = []
    for index, _ in enumerate(context.folds):
        low, high = tape.fold_bounds[index]
        window, stamps = directions[low:high], tape.stamp_ns[low:high]
        out.append((thin_entries(window, stamps, candidate["hold"]), window, stamps, None if distances is None else distances[low:high]))
    return out


def run_entries(context: DiscoveryContext, candidate: dict, entries: list, tapes: list, config) -> list:
    """(fold, SimResult, FoldMetrics) for each period: the given entries with the candidate's exit, through `simulate`."""
    execution = execution_template(candidate["stop_pips"], candidate["reward_risk"])
    out = []
    for fold, tape, (kept, window, stamps, distances) in zip(context.folds, tapes, entries):
        intents = intents_at(kept, window, stamps, execution=execution, hold_minutes=candidate["hold"], strategy_id=candidate["candidate_hash"],
                             model_id=candidate["family"], timeframe=candidate["timeframe"], instrument=context.instrument, stop_prices=distances)
        result = simulate(tape, intents, config, engine=context.engine, instrument=context.instrument)
        out.append((fold, result, fold_metrics_from_result(fold.fold_id, result, eligible_months(candidate["calendar"], fold.test_start, fold.test_end))))
    return out


def mid_tape(tape):
    """The tape with bid and ask both at the mid and no financing: what a trade earns before every cost."""
    mids = {side: (getattr(tape, f"bid_{side}") + getattr(tape, f"ask_{side}")) // 2 for side in "ohlc"}
    zero = np.zeros(len(tape.roll_ns), dtype=np.int64)
    return replace(tape, bid_o=mids["o"], bid_h=mids["h"], bid_l=mids["l"], bid_c=mids["c"], ask_o=mids["o"], ask_h=mids["h"], ask_l=mids["l"], ask_c=mids["c"],
                   roll_long=zero, roll_short=zero)


class Tapes:
    """The execution tapes of a context at its own costs, at the mid with no cost, and at 1.5x costs, built once."""

    def __init__(self, context: DiscoveryContext):
        self.actual = context.execution_tapes
        self.actual_config = context.config
        self.mid = [mid_tape(tape) for tape in context.execution_tapes]
        self.mid_config = replace(context.config, slippage_pips=Decimal("0"), adverse_cost_pips=None, fee_per_unit_side=Decimal("0"))
        stressed = [widen_tape(tape, STRESS_FACTOR) for tape in context.execution_tapes]
        if any(tape is None for tape in stressed):
            raise ValueError("a spread does not widen by whole ticks; the stressed tapes need the frame transform")
        self.stress = stressed
        self.stress_config = replace(context.config, cost_multiplier=STRESS_FACTOR)
        self.slip_ticks = decimal_to_ticks(context.config.slippage_pips * context.config.pip_size)


# ----- the trades taken apart -----------------------------------------------------


def trade_table(tape, trades, slip_ticks: int) -> dict:
    """Arrays, one entry a trade, of how it ended and what it earned and paid, in pips. Arithmetic on the simulator's own trades and tape."""
    n = len(trades)
    table = {key: np.zeros(n) for key in ("direction", "stop_pips", "gross", "net", "entry_spread", "exit_spread", "slippage", "financing", "mfe", "mae", "hours")}
    table["reason"] = np.empty(n, dtype=object)
    table["year"] = np.zeros(n, dtype=int)
    mismatches = 0
    for row, trade in enumerate(trades):
        entry_ns, exit_ns = ns(trade.entry_time), ns(trade.exit_time)
        first = int(np.searchsorted(tape.open_ns, entry_ns))
        last = int(np.searchsorted(tape.open_ns, exit_ns))
        side = int(trade.direction)
        entry, exit_ = decimal_to_ticks(trade.entry_price), decimal_to_ticks(trade.exit_price)
        if Decimal(side) * (trade.exit_price - trade.entry_price) * trade.units - trade.financing - trade.fees != trade.pnl:
            mismatches += 1
        price = side * (exit_ - entry) / PIP_TICKS
        spread_in = (int(tape.ask_o[first]) - int(tape.bid_o[first])) / 2 / PIP_TICKS
        spread_out = (int(tape.ask_o[last]) - int(tape.bid_o[last])) / 2 / PIP_TICKS if last < len(tape.open_ns) else spread_in
        financing = float(trade.financing) / (trade.units * PIP)
        slippage = 2 * slip_ticks / PIP_TICKS
        path = slice(first, last + 1) if trade.exit_reason in IN_BAR else slice(first, max(last, first + 1))
        mid_entry = (int(tape.ask_o[first]) + int(tape.bid_o[first])) / 2
        high = float(((tape.bid_h[path] + tape.ask_h[path]) / 2).max())
        low = float(((tape.bid_l[path] + tape.ask_l[path]) / 2).min())
        favourable, adverse = (high - mid_entry, mid_entry - low) if side == 1 else (mid_entry - low, high - mid_entry)
        table["direction"][row] = side
        table["stop_pips"][row] = abs(entry - decimal_to_ticks(trade.stop_price)) / PIP_TICKS
        table["gross"][row] = price + spread_in + spread_out + slippage
        table["net"][row] = price - financing
        table["entry_spread"][row], table["exit_spread"][row], table["slippage"][row], table["financing"][row] = spread_in, spread_out, slippage, financing
        table["mfe"][row], table["mae"][row] = favourable / PIP_TICKS, adverse / PIP_TICKS
        table["hours"][row] = (exit_ns - entry_ns) / 3.6e12
        table["reason"][row] = trade.exit_reason
        table["year"][row] = (trade.decision_time or trade.entry_time).year
    table["identity_mismatches"] = mismatches
    return table


def join_tables(tables: list) -> dict:
    keys = [key for key in tables[0] if key != "identity_mismatches"]
    joined = {key: np.concatenate([table[key] for table in tables]) for key in keys}
    joined["identity_mismatches"] = sum(table["identity_mismatches"] for table in tables)
    return joined


def _t(values: np.ndarray) -> float | None:
    if values.size < 3:
        return None
    spread = float(values.std(ddof=1))
    return None if spread == 0 else float(values.mean() / spread * math.sqrt(values.size))


def _mean(values) -> float | None:
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size else None


def summarise_trades(table: dict, months: int, reward_risk: float) -> dict:
    """What the owner asked to see of a set of trades: how they ended, what they made before and after costs, and what the costs were."""
    n = int(table["net"].size)
    if n == 0:
        return {"trades": 0}
    stop = table["stop_pips"]
    net_r, gross_r = table["net"] / stop, table["gross"] / stop
    cost = table["gross"] - table["net"]
    reason = table["reason"]
    wins = net_r > 0
    win_r, loss_r = _mean(net_r[wins]), _mean(net_r[~wins])
    cost_r = float((cost / stop).mean())
    longs = table["direction"] > 0
    return {
        "trades": n,
        "trades_per_month": n / months,
        "win_rate": float(wins.mean()),
        "target_share": float(np.isin(reason, ["target"]).mean()),
        "stop_share": float(np.isin(reason, list(STOPPED)).mean()),
        "time_share": float(np.isin(reason, ["time"]).mean()),
        "other_share": float((~np.isin(reason, ["target", "time", *STOPPED])).mean()),
        "hours": float(table["hours"].mean()),
        "stop_pips": float(stop.mean()),
        "gross_pips": float(table["gross"].mean()),
        "net_pips": float(table["net"].mean()),
        "gross_r": float(gross_r.mean()),
        "net_r": float(net_r.mean()),
        "net_r_t": _t(net_r),
        "cost_pips": float(cost.mean()),
        "entry_spread_pips": float(table["entry_spread"].mean()),
        "exit_spread_pips": float(table["exit_spread"].mean()),
        "slippage_pips": float(table["slippage"].mean()),
        "financing_pips": float(table["financing"].mean()),
        "cost_r": cost_r,
        "cost_share_of_gross": float(cost.sum() / table["gross"].sum()) if table["gross"].sum() > 0 else None,
        "realized_reward_risk": None if win_r is None or loss_r is None or loss_r >= 0 else win_r / -loss_r,
        "breakeven_win_rate": None if win_r is None or loss_r is None or loss_r >= 0 else -loss_r / (win_r - loss_r),
        "breakeven_win_rate_barriers": (1 + cost_r) / (1 + reward_risk),
        "mfe_r_median": float(np.median(table["mfe"] / stop)),
        "mae_r_median": float(np.median(table["mae"] / stop)),
        "mfe_r_mean": float((table["mfe"] / stop).mean()),
        "longs": int(longs.sum()),
        "shorts": int((~longs).sum()),
        "net_r_long": _mean(net_r[longs]),
        "net_r_short": _mean(net_r[~longs]),
        "identity_mismatches": int(table["identity_mismatches"]),
    }


def _months(context: DiscoveryContext) -> dict:
    return {fold.fold_id: len(eligible_months(None, fold.test_start, fold.test_end)) for fold in context.folds}


def describe_runs(context: DiscoveryContext, runs: list, tapes: list, slip_ticks: int, reward_risk: float) -> dict:
    """Pooled and per-period summaries of one simulated set of entries, with each period's monthly return and drawdown from the simulator."""
    months = _months(context)
    tables = [trade_table(tape, result.trades, slip_ticks) for tape, (_, result, _) in zip(tapes, runs)]
    pooled = summarise_trades(join_tables(tables), sum(months.values()), reward_risk)
    periods = {}
    for (fold, _, metrics), table in zip(runs, tables):
        periods[fold.fold_id] = {**summarise_trades(table, months[fold.fold_id], reward_risk), "monthly": metrics.geometric_monthly, "max_drawdown": metrics.max_drawdown}
    returns = [value for _, _, metrics in runs for value in metrics.eligible_returns]
    pooled["monthly_t"] = monthly_t(returns)
    pooled["max_drawdown"] = max(metrics.max_drawdown for _, _, metrics in runs)
    return {"pooled": pooled, "periods": periods}


# ----- randomized entries ---------------------------------------------------------


MATCHES = ("weekday_hour", "year")


def bar_keys(frame: pd.DataFrame, match: str = "weekday_hour") -> np.ndarray:
    """What a random entry is matched on, as one integer a bar: (year, weekday, hour) of its decision, or the year alone.

    A signal that is itself a time of day or a day of the month is its own match on (year, weekday, hour); its
    baseline is matched on the year. A bar that closes at 00:00 belongs to the hour and the day before.
    """
    stamps = pd.to_datetime(frame["close_time"], utc=True) - pd.Timedelta(microseconds=1)
    if match == "year":
        return stamps.dt.year.to_numpy().astype(np.int64)
    if match != "weekday_hour":
        raise ValueError(f"a baseline is matched on one of {MATCHES}")
    return (stamps.dt.year.to_numpy() * 1000 + stamps.dt.weekday.to_numpy() * 100 + stamps.dt.hour.to_numpy()).astype(np.int64)


def random_entries(entries: list, keys: np.ndarray, fold_bounds: list, seed: tuple) -> list:
    """The signal's orders moved to random bars of the same period, year, weekday and hour, keeping their number and their sides.

    Bars are drawn without replacement within each (year, weekday, hour), so no two orders share a bar, and the stop
    distance is the one of the bar drawn.
    """
    rng = np.random.default_rng(np.random.SeedSequence(list(seed)))
    out = []
    for (kept, window, stamps, distances), (low, high) in zip(entries, fold_bounds):
        local = keys[low:high]
        chosen_bars, chosen_sides = [], []
        kept = np.asarray(kept, dtype=np.int64)
        for key in np.unique(local[kept]) if kept.size else []:
            mine = kept[local[kept] == key]
            pool = np.flatnonzero(local == key)
            chosen_bars.append(rng.choice(pool, size=mine.size, replace=False))
            chosen_sides.append(rng.permutation(window[mine]))
        directions = np.zeros(len(window), dtype=int)
        if chosen_bars:
            bars, sides = np.concatenate(chosen_bars), np.concatenate(chosen_sides)
            directions[bars] = sides
            order = np.sort(bars)
        else:
            order = np.zeros(0, dtype=np.int64)
        out.append((order, directions, stamps, distances))
    return out


# ----- what a result is -----------------------------------------------------------


def classify(screen_row: dict, actual: dict, mid: dict, defects: list) -> tuple:
    """(kind, detail): why a variant did or did not qualify, in the owner's terms. The order of the tests was written before any run."""
    pooled, gross = actual["pooled"], mid["pooled"]
    reasons = " ".join(screen_row["why_not"])
    if defects:
        return "implementation defect", "; ".join(defects)
    if screen_row["passed"]:
        return "passed the screen", "provisional: it has not been validated, and the luck hurdle is a floor on scepticism"
    if "too few trades" in reasons or not pooled.get("trades"):
        return "insufficient sample size", reasons
    gross_r, gross_t = gross.get("net_r"), gross.get("net_r_t")
    if gross_r is None:
        return "insufficient sample size", "no trade at the mid"
    if gross_r <= 0:
        return "no gross trading edge", f"at the mid with no cost the trades make {gross_r:+.3f}R each"
    if gross_t is None or gross_t < 2.0:
        return "no gross trading edge", f"at the mid with no cost the trades make {gross_r:+.3f}R each, t {gross_t if gross_t is None else round(gross_t, 2)}: not distinguishable from zero"
    if pooled["net_r"] <= 0:
        return "positive gross edge destroyed by costs", f"{gross_r:+.3f}R before costs (t {gross_t:.2f}), {pooled['net_r']:+.3f}R after; costs {pooled['cost_r']:.3f}R a trade"
    drawdown = any(reason.startswith("gates:") and "drawdown" in reason for reason in screen_row["why_not"])
    losing = [reason for reason in screen_row["why_not"] if reason.startswith("lost money")]
    if drawdown and not losing:
        return "positive net edge with unacceptable drawdown", reasons
    return "positive net edge with insufficient statistical evidence", reasons


@dataclass(frozen=True)
class Block:
    """One idea for the screen: one signal with a list of exits, written before it is run."""

    name: str
    signal: Signal
    geometries: tuple
    match: str = "weekday_hour"

    def candidates(self) -> list:
        return variants(self.signal, list(self.geometries))


def run_block(context: DiscoveryContext, block: Block, *, tapes: Tapes | None = None, screen_dir: Path = SCREEN_DIR, out_dir: Path = DEFAULT_DIR,
              seeds: int = BASELINE_SEEDS, say=None) -> dict:
    """Screen one block, take every variant's trades apart, simulate it at the mid and at 1.5x costs, and run its random baselines. Everything is counted."""
    say = say if say is not None else (lambda line: None)
    screen_dir, out_dir = Path(screen_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tapes = tapes or Tapes(context)
    candidates = block.candidates()
    reason = f"{block.signal.reason} Exits set independently: {len(candidates)} combinations of stop, reward-to-risk and hold (spec V2.0.24)."
    body = screen_and_record(context, block.name, reason, candidates, screen_dir)
    rows = {row["candidate_hash"]: row for row in body["variants"]}
    signal_tape = context.signals[block.signal.timeframe]
    keys = bar_keys(signal_tape.frame, block.match)
    records = []
    for candidate in candidates:
        ratio = float(candidate["reward_risk"])
        entries = candidate_entries(context, candidate)
        actual_runs = run_entries(context, candidate, entries, tapes.actual, tapes.actual_config)
        mid_runs = run_entries(context, candidate, entries, tapes.mid, tapes.mid_config)
        stress_runs = run_entries(context, candidate, entries, tapes.stress, tapes.stress_config)
        record_experiment(screen_dir, "cost_attribution", {"kind": "barrier_cost_attribution", "candidate_hash": candidate["candidate_hash"], "runs": ["mid_no_cost", "stress_1.5"],
                                                            "cost_model": context.cost_model}, engine="barrier", hypothesis=block.name)
        baseline_runs = []
        for seed in range(seeds):
            random = random_entries(entries, keys, signal_tape.fold_bounds, (int(candidate["candidate_hash"][:12], 16), seed))
            baseline_runs.append((run_entries(context, candidate, random, tapes.actual, tapes.actual_config), run_entries(context, candidate, random, tapes.mid, tapes.mid_config)))
        record_experiment(screen_dir, "baseline", {"kind": "barrier_random_entries", "candidate_hash": candidate["candidate_hash"], "seeds": seeds,
                                                    "matched_on": ["period", *(("year", "weekday", "hour") if block.match == "weekday_hour" else ("year",)), "side", "count", "exit"],
                                                    "cost_model": context.cost_model},
                          engine="barrier", hypothesis=block.name)

        actual = describe_runs(context, actual_runs, tapes.actual, tapes.slip_ticks, ratio)
        mid = describe_runs(context, mid_runs, tapes.mid, 0, ratio)
        stress = describe_runs(context, stress_runs, tapes.stress, tapes.slip_ticks * 3 // 2, ratio)
        random_net = [describe_runs(context, net, tapes.actual, tapes.slip_ticks, ratio)["pooled"] for net, _ in baseline_runs]
        random_mid = [describe_runs(context, gross, tapes.mid, 0, ratio)["pooled"] for _, gross in baseline_runs]
        row = rows[candidate["candidate_hash"]]
        defects = []
        if actual["pooled"].get("identity_mismatches"):
            defects.append(f"{actual['pooled']['identity_mismatches']} trades whose P&L is not price change less financing")
        for fold_id, period in actual["periods"].items():
            screened = row["periods"].get(fold_id, {}).get("score")
            if screened is not None and period["monthly"] is not None and abs(float(screened) - float(period["monthly"])) > 1e-12:
                defects.append(f"{fold_id}: this run's monthly return differs from the screen's")
        if row.get("m1_unresolved"):
            defects.append(f"M1 check left {row['m1_unresolved']} exits unresolved")
        nets = np.asarray([part["net_r"] for part in random_net if part.get("trades")], dtype=float)
        grosses = np.asarray([part["net_r"] for part in random_mid if part.get("trades")], dtype=float)
        baseline = {
            "seeds": seeds,
            "trades": _mean([part.get("trades", 0) for part in random_net]),
            "net_r": _mean(nets), "net_r_sd": float(nets.std(ddof=1)) if nets.size > 1 else None,
            "gross_r": _mean(grosses), "gross_r_sd": float(grosses.std(ddof=1)) if grosses.size > 1 else None,
            "win_rate": _mean([part["win_rate"] for part in random_net if part.get("trades")]),
            "target_share": _mean([part["target_share"] for part in random_net if part.get("trades")]),
            "time_share": _mean([part["time_share"] for part in random_net if part.get("trades")]),
        }
        signal_net = actual["pooled"].get("net_r")
        baseline["signal_minus_random_r"] = None if signal_net is None or baseline["net_r"] is None else signal_net - baseline["net_r"]
        baseline["z"] = None if baseline["signal_minus_random_r"] is None or not baseline["net_r_sd"] else baseline["signal_minus_random_r"] / baseline["net_r_sd"]
        kind, detail = classify(row, actual, mid, defects)
        records.append({
            "candidate_hash": candidate["candidate_hash"], "signal": block.signal.name, "family": candidate["family"], "params": candidate["params"],
            "timeframe": candidate["timeframe"], "stop_pips": candidate["stop_pips"], "range_stop": candidate["range_stop"], "reward_risk": candidate["reward_risk"],
            "hold": candidate["hold"], "target_pips": None if candidate["range_stop"] else candidate["stop_pips"] * ratio,
            "screen": {"t": row["t"], "score": row["score"], "periods": {name: part["score"] for name, part in row["periods"].items()}, "max_drawdown": row["max_drawdown"],
                       "closed_trades": row["closed_trades"], "passed": row["passed"], "why_not": row["why_not"], "m1_unresolved": row.get("m1_unresolved")},
            "actual": actual, "mid_no_cost": mid, "stress_1_5x": stress, "random": baseline, "verdict": kind, "verdict_detail": detail,
        })
        say(f"{block.name} {Geometry(candidate['stop_pips'], candidate['reward_risk'], candidate['hold'], candidate['range_stop']).label()}: "
            f"{actual['pooled'].get('trades', 0)} trades, net {_fmt(signal_net, '+.3f')}R, gross {_fmt(mid['pooled'].get('net_r'), '+.3f')}R, "
            f"random {_fmt(baseline['net_r'], '+.3f')}R, t {_fmt(row['t'], '+.2f')}: {kind}")

    # A report with nothing passed is filed away, as the engine files its own; one with a pass stays where the book looks.
    report = screen_dir / f"{block.name}.json"
    if report.exists() and not body["passed"]:
        (screen_dir / "barriers").mkdir(parents=True, exist_ok=True)
        os.replace(report, screen_dir / "barriers" / report.name)
    result = {"block": block.name, "signal": block.signal.__dict__, "baseline_match": block.match, "generated_utc": datetime.now(UTC).isoformat(), "cost_model": context.cost_model,
              "luck_hurdle_t": body["luck_hurdle_t"], "N_after": research_count(screen_dir), "passed": body["passed"], "variants": records}
    temporary = out_dir / f"{block.name}.json.tmp"
    temporary.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, out_dir / f"{block.name}.json")
    return result


def _fmt(value, form: str) -> str:
    return "none" if value is None else format(value, form)


def _pct(value, digits: int = 0) -> str:
    return "" if value is None else f"{value * 100:.{digits}f}"


def _num(value, form: str = "+.2f") -> str:
    return "" if value is None else format(value, form)


def report_lines(title: str, results: list, hurdle: float, n: int) -> list:
    """A markdown report of one stage: every variant's outcome, its costs and evidence, and what the geometry alone earns."""
    records = [record for result in results for record in result["variants"]]
    lines = [f"# {title}", "", f"Research years 2011 to 2023 only. Every profit figure is from `atlas.execution.simulate`. N after this stage: **{n:,}**; luck hurdle t **{hurdle:.2f}**.", "",
             "Columns: R is the result over the stop distance. *Gross* is the same entries and exits simulated at the mid price with no spread, slippage or financing. "
             "*Random* is the mean of the randomized entries (same period, year, weekday and hour, same sides, same number, same exit). "
             "*z* is the signal's net R less the random mean, in standard deviations of the random means. *Monthly* is the compounded monthly return at 0.25% risk a trade over the 156 months, from the screen. "
             "*BE win* is the win rate that would break even with the realized average win and loss.", ""]
    verdicts: dict = {}
    for record in records:
        verdicts[record["verdict"]] = verdicts.get(record["verdict"], 0) + 1
    lines += ["| Verdict | Variants |", "|---|---|"] + [f"| {name} | {count} |" for name, count in sorted(verdicts.items(), key=lambda item: -item[1])] + [""]
    for result in results:
        signal = result["signal"]
        lines += [f"## {signal['name']} ({signal['family']} {signal['params']}, {signal['timeframe']})", "", signal["reason"], "",
                  "| Stop | Target | 1:R | Hold h | Trades | /month | Win % | BE win % | Target % | Stop % | Time % | Held h | Gross R | Net R | Random R | z | Realized R:R | MFE R | MAE R |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for record in result["variants"]:
            pooled, gross, random = record["actual"]["pooled"], record["mid_no_cost"]["pooled"], record["random"]
            stop = f"{record['range_stop'] / 10:g} ATR ({pooled.get('stop_pips', 0):.0f}p)" if record["range_stop"] else f"{record['stop_pips']}p"
            target = "" if record["target_pips"] is None else f"{record['target_pips']:g}p"
            lines.append(f"| {stop} | {target} | {float(record['reward_risk']):g} | {record['hold'] / 60:g} | {pooled.get('trades', 0)} | {_num(pooled.get('trades_per_month'), '.1f')} | "
                         f"{_pct(pooled.get('win_rate'))} | {_pct(pooled.get('breakeven_win_rate'))} | {_pct(pooled.get('target_share'))} | {_pct(pooled.get('stop_share'))} | {_pct(pooled.get('time_share'))} | "
                         f"{_num(pooled.get('hours'), '.0f')} | {_num(gross.get('net_r'), '+.3f')} | {_num(pooled.get('net_r'), '+.3f')} | {_num(random.get('net_r'), '+.3f')} | {_num(random.get('z'), '+.1f')} | "
                         f"{_num(pooled.get('realized_reward_risk'), '.2f')} | {_num(pooled.get('mfe_r_median'), '.2f')} | {_num(pooled.get('mae_r_median'), '.2f')} |")
        lines += ["", "Gross pips below are the real trades with their costs added back, by the split that follows them; the gross R above is the separate simulation at the mid.", "",
                  "| Stop | 1:R | Hold h | Gross pips | Net pips | Cost pips | entry spread / exit spread / slippage / financing | Cost R | Cost / gross | Monthly % | Max DD % | Monthly % by period | At 1.5x costs, by period | t | Verdict |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for record in result["variants"]:
            pooled, screen, stress = record["actual"]["pooled"], record["screen"], record["stress_1_5x"]["periods"]
            stop = f"{record['range_stop'] / 10:g} ATR" if record["range_stop"] else f"{record['stop_pips']}p"
            periods = " / ".join(_num(None if value is None else value * 100, "+.2f") or "none" for value in screen["periods"].values())
            stressed = " / ".join(_num(None if part.get("monthly") is None else part["monthly"] * 100, "+.2f") or "none" for part in stress.values())
            split = " / ".join(_num(pooled.get(key), ".2f") for key in ("entry_spread_pips", "exit_spread_pips", "slippage_pips", "financing_pips"))
            lines.append(f"| {stop} | {float(record['reward_risk']):g} | {record['hold'] / 60:g} | {_num(pooled.get('gross_pips'))} | {_num(pooled.get('net_pips'))} | {_num(pooled.get('cost_pips'), '.2f')} | {split} | "
                         f"{_num(pooled.get('cost_r'), '.3f')} | {_num(pooled.get('cost_share_of_gross'), '.2f')} | {_num(None if screen['score'] is None else screen['score'] * 100, '+.3f')} | "
                         f"{_num(None if screen['max_drawdown'] is None else screen['max_drawdown'] * 100, '.1f')} | {periods} | {stressed} | {_num(screen['t'])} | {record['verdict']} |")
        lines.append("")
    # What the exit alone earns: the random entries, by geometry, over every signal of the stage.
    by_geometry: dict = {}
    for record in records:
        key = (record["range_stop"], record["stop_pips"], record["reward_risk"], record["hold"], record["timeframe"])
        by_geometry.setdefault(key, []).append(record)
    lines += ["## The exit alone: random entries by geometry", "",
              "The mean over this stage's signals of their randomized entries. With no information in the entry, this is what the stop, target and hold earn by themselves.", "",
              "| Bars | Stop | 1:R | Hold h | Gross R at the mid | Net R | Cost R of the signals' trades | Win % | Target % | Time % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (range_stop, stop, ratio, hold, timeframe), group in sorted(by_geometry.items(), key=lambda item: (item[0][4], item[0][3], item[0][0], item[0][1], float(item[0][2]))):
        def avg(path):
            values = [value for value in (path(record) for record in group) if value is not None]
            return sum(values) / len(values) if values else None
        shown = f"{range_stop / 10:g} ATR" if range_stop else f"{stop}p"
        lines.append(f"| {timeframe} | {shown} | {float(ratio):g} | {hold / 60:g} | {_num(avg(lambda r: r['random']['gross_r']), '+.3f')} | {_num(avg(lambda r: r['random']['net_r']), '+.3f')} | "
                     f"{_num(avg(lambda r: r['actual']['pooled'].get('cost_r')), '.3f')} | {_pct(avg(lambda r: r['random']['win_rate']))} | {_pct(avg(lambda r: r['random']['target_share']))} | "
                     f"{_pct(avg(lambda r: r['random']['time_share']))} |")
    return lines + [""]
