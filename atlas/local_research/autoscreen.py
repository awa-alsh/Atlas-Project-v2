"""Autonomous idea loop (ATLAS_MASTER_SPEC.md V1.5.7).

Ideas come from three places, in this order:

1. the written backlog below and the ideas in `screen.py`;
2. a language model running on this computer (Ollama), which reads what has
   been screened so far and proposes the next idea;
3. a seeded sampler, used whenever the model is unreachable or gives nothing
   usable, so the loop never stalls.

Every idea goes through the same screen (V1.5.6): three separate pre-2024
periods, the luck hurdle for everything screened so far, the 1.5x cost stress.

What the model can do is fill in a form: which building blocks, which
parameters inside their declared bounds, which timeframe, hours and exit. It
cannot run code, change a rule, read a candle from 2024 on, see a validation
result, or reach an order. Its reply is parsed as data and rebuilt through
`make_candidate`; anything that does not fit the form is dropped.

V2.0 (9 December 2026). This loop is stopped (spec V2.0.14) and is kept as the
baseline proposer until the research engine of V2.0.6 to V2.0.9 replaces it.
What changed here with V2.0: it runs on EUR_USD alone (V2.0.2), and the model
is no longer asked for a number of trades a month (V2.0.10).
"""

from __future__ import annotations

import json
import random
import re
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from atlas.atlas_core.accounting import research_count
from atlas.atlas_core.instruments import RESEARCH_TIMEFRAMES
from atlas.atlas_core.rewards import HOLD_MINUTES, RANGE_STOPS, REWARD_RISKS, STOP_PIPS
from atlas.local_research.dsl import ALL_FAMILIES, DIRECTION_MODES, EXPRESSION_FAMILIES, FILTER_FAMILIES, MODEL_FAMILIES, SpecError, family_bounds, family_parts
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.ollama import MaliciousProposal, build_prompt
from atlas.local_research.screen import DEFAULT_DIR, IDEAS, LOG_NAME, SCREEN_FOLDS, luck_hurdle, screen_and_record, screened_hashes

UTC = timezone.utc
# What the loop may propose: every building block except signals of a trained model, which exist only where predictions do.
BLOCKS = {name: spec for name, spec in ALL_FAMILIES.items() if name not in MODEL_FAMILIES and name not in EXPRESSION_FAMILIES}
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"  # this computer only
DEFAULT_MODEL = "qwen3.5:9b"
STOP_FILE = "STOP"
INDEX_NAME = "auto_index.jsonl"
AUTO_DIR = "auto"
SEED = 17
# Variants one proposed idea may carry. Few on purpose: every variant raises the luck hurdle for all the others.
MAX_PROPOSED = 8
# After this many replies in a row with nothing usable, the sampler takes a turn.
MODEL_PATIENCE = 2
# Recent ideas listed in a request, and how often a request asks for a refinement of what came closest.
TRIED_SHOWN = 25
REFINE_EVERY = 4
CLOSEST_SHOWN = 3
# Refinement looks this far down the list of closest ideas for one that still has an untried neighbour.
REFINE_POOL = 10
# One turn in this many is a random sample, whatever the model is doing: ideas from nowhere.
EXPLORE_EVERY = 8
EXPLORE_TURN = 5
SESSIONS = ("sydney", "tokyo", "london", "new_york")
VARIANT_KEYS = {"family", "timeframe", "params", "calendar", "direction", "stop_pips", "reward_risk", "hold", "range_stop"}
IDEA_KEYS = {"name", "reason", "variants"}
BANNED = ("import ", "subprocess", "os.system", "eval(", "exec(", "http", "socket", "/orders", "token", "password", "__", "2024", "2025", "2026", "validation", "holdout")
# One calendar key at most. Month slices are left out: thirteen months of evidence is too little to judge.
CALENDAR_KEYS = ("session", "weekday", "hour")


def _candidate(family, timeframe, params, calendar=None, *, stop, rr, hold, direction="both") -> dict:
    return make_candidate(family, timeframe, params, calendar, stop_pips=stop, reward_risk=rr, hold=hold, direction=direction)


# ----- written backlog -------------------------------------------------------


def _asian_range_breakout() -> list:
    out = []
    for follow in (1, 0):
        for length in (6, 7):
            for buffer in (0, 5):
                for timeframe in ("M15", "M30"):
                    params = {"session_range_break.start_hour": 0, "session_range_break.length": length, "session_range_break.buffer_pips": buffer, "session_range_break.follow": follow, "hours.start": length, "hours.length": 4}
                    out.append(_candidate("hours+session_range_break", timeframe, params, stop=30, rr="2.0" if follow else "1.0", hold=480 if follow else 240))
    return out


def _previous_day_levels() -> list:
    out = []
    for follow in (1, 0):
        for buffer in (0, 5, 10):
            for timeframe in ("M30", "H1"):
                for hold in (480, 1440):
                    out.append(_candidate("prev_day_break", timeframe, {"buffer_pips": buffer, "follow": follow}, stop=45, rr="2.0" if follow else "1.0", hold=hold))
    return out


def _month_end_flow() -> list:
    out = []
    for side in (0, 1):
        for last, first in ((1, 0), (2, 0), (3, 0), (0, 1), (0, 2)):
            for hour in (8, 13, 15):
                params = {"clock.hour": hour, "clock.side": side, "turn_of_month.last": last, "turn_of_month.first": first}
                out.append(_candidate("clock+turn_of_month", "H1", params, stop=60, rr="3.0", hold=240))
    return out


def _london_open_momentum() -> list:
    out = []
    for look in (12, 24, 48):
        for pips in (5, 10, 15):
            for timeframe in ("M15", "M30"):
                params = {"momentum.lookback": look, "momentum.threshold_pips": pips, "hours.start": 7, "hours.length": 3}
                out.append(_candidate("hours+momentum", timeframe, params, stop=30, rr="2.0", hold=480))
    return out


def _new_york_reversal() -> list:
    out = []
    for family, grid in (("mean_reversion", [{"lookback": look, "z": z} for look in (20, 40) for z in (2, 3)]), ("rsi", [{"period": 14, "low": low, "high": 100 - low} for low in (20, 30)])):
        for inner in grid:
            for timeframe in ("M15", "M30"):
                for start in (13, 15):
                    params = {f"{family}.{key}": value for key, value in inner.items()}
                    params.update({"hours.start": start, "hours.length": 3})
                    out.append(_candidate(f"hours+{family}", timeframe, params, stop=30, rr="1.0", hold=240))
    return out


def _weekday_drift() -> list:
    out = []
    for weekday in range(5):
        for side in (0, 1):
            for hour in (8, 14):
                out.append(_candidate("clock", "H1", {"hour": hour, "side": side}, {"weekday": weekday}, stop=60, rr="3.0", hold=480))
    return out


def _pound_lead() -> list:
    out = []
    for look in (5, 10, 20):
        for timeframe in ("M15", "M30", "H1"):
            for start, length in ((7, 9), (12, 5)):
                params = {"smt.lookback": look, "hours.start": start, "hours.length": length}
                out.append(_candidate("hours+smt", timeframe, params, stop=30, rr="2.0", hold=240))
    return out


def _liquidity_sweep_reversal() -> list:
    out = []
    for width in (3, 5, 8):
        for timeframe in ("M15", "M30", "H1"):
            for start, length in ((7, 4), (12, 5)):
                params = {"hours.start": start, "hours.length": length, "liquidity_sweep.width": width}
                out.append(_candidate("hours+liquidity_sweep", timeframe, params, stop=30, rr="2.0", hold=240))
    return out


def _fair_value_gap() -> list:
    out = []
    for retest in (1, 0):
        for gap in (2, 5):
            for age in (20, 60):
                for timeframe in ("M15", "M30", "H1"):
                    out.append(_candidate("fvg", timeframe, {"min_gap_pips": gap, "max_age": age, "retest": retest}, stop=30, rr="2.0", hold=480))
    return out


def _order_block_retest() -> list:
    out = []
    for width in (3, 5):
        for age in (50, 150):
            for timeframe in ("M15", "M30", "H1"):
                out.append(_candidate("order_block", timeframe, {"width": width, "max_age": age}, stop=30, rr="2.0", hold=480))
                params = {"hours.start": 7, "hours.length": 9, "order_block.width": width, "order_block.max_age": age}
                out.append(_candidate("hours+order_block", timeframe, params, stop=30, rr="2.0", hold=480))
    return out


def _break_of_structure() -> list:
    out = []
    for follow in (1, 0):
        for width in (3, 5, 8):
            for timeframe in ("M15", "M30", "H1"):
                out.append(_candidate("swing_break", timeframe, {"width": width, "follow": follow}, stop=30, rr="2.0" if follow else "1.0", hold=480 if follow else 240))
    return out


def _payroll_friday() -> list:
    out = []
    for hour in (12, 13, 14):
        for side in (0, 1):
            for hold in (60, 240):
                params = {"clock.hour": hour, "clock.side": side, "nth_weekday.weekday": 4, "nth_weekday.nth": 1}
                out.append(_candidate("clock+nth_weekday", "H1", params, stop=45, rr="2.0", hold=hold))
    return out


def _quarter_end_flow() -> list:
    out = []
    for last, first in ((3, 0), (4, 0), (5, 0), (0, 3), (0, 5)):
        for hour in (8, 15):
            for side in (0, 1):
                params = {"clock.hour": hour, "clock.side": side, "turn_of_quarter.last": last, "turn_of_quarter.first": first}
                out.append(_candidate("clock+turn_of_quarter", "H1", params, stop=60, rr="3.0", hold=240))
    return out


def _partner_lead() -> list:
    out = []
    for follow in (1, 0):
        for look in (1, 2, 4):
            for pips in (5, 10):
                for timeframe in ("M15", "M30", "H1"):
                    out.append(_candidate("partner_move", timeframe, {"lookback": look, "threshold_pips": pips, "follow": follow}, stop=30, rr="2.0" if follow else "1.0", hold=240))
    return out


def _previous_week_levels() -> list:
    out = []
    for follow in (1, 0):
        for buffer in (0, 10):
            for timeframe in ("M30", "H1", "H4"):
                for hold in (1440, 2880):
                    out.append(_candidate("prev_week_break", timeframe, {"buffer_pips": buffer, "follow": follow}, stop=60, rr="2.0" if follow else "1.0", hold=hold))
    return out


def _weekend_gap_fill() -> list:
    out = []
    for follow in (0, 1):
        for gap in (3, 5, 10):
            for timeframe in ("M15", "H1"):
                for hold in (240, 1440):
                    out.append(_candidate("weekend_gap", timeframe, {"min_gap_pips": gap, "follow": follow}, stop=45, rr="2.0" if follow else "1.0", hold=hold))
    return out


def _cheap_hours_only() -> list:
    out = []
    for tenths in (10, 15):
        for width in (5, 8):
            for timeframe in ("M15", "M30", "H1"):
                out.append(_candidate("liquidity_sweep+tight_spread", timeframe, {"liquidity_sweep.width": width, "tight_spread.max_tenths": tenths}, stop=30, rr="2.0", hold=240))
    for margin in (1, 2):
        for z in (2, 3):
            for timeframe in ("M15", "M30"):
                out.append(_candidate("mean_reversion+no_rollover", timeframe, {"mean_reversion.lookback": 20, "mean_reversion.z": z, "no_rollover.margin": margin}, stop=30, rr="1.0", hold=240))
    return out


BACKLOG = (
    ("asian_range_breakout", "The overnight range is set while Europe is closed. When London opens, price often leaves it. Trade the break of the 00:00 to 06:00 or 07:00 UTC range in the four hours after it, with it or against it.", _asian_range_breakout),
    ("previous_day_levels", "Yesterday's high and low are levels many traders watch. Trade a close beyond them, with the break or against it.", _previous_day_levels),
    ("month_end_flow", "Funds rebalance currency hedges around the end of the month, which can push EUR_USD the same way for a few days. Take one side at a fixed hour on the last or the first weekdays of the month.", _month_end_flow),
    ("london_open_momentum", "The first hours of London carry the day's largest volume. A strong move in them may continue. Follow momentum only from 07:00 to 10:00 UTC.", _london_open_momentum),
    ("new_york_reversal", "Moves made in the European morning are often partly given back once New York trades. Fade stretched prices from 13:00 or 15:00 UTC.", _new_york_reversal),
    ("weekday_drift", "Flows differ by day of the week. Take one side at a fixed hour on one weekday.", _weekday_drift),
    ("liquidity_sweep_reversal", "Stops collect just beyond the last swing high and low. A bar that runs through such a level and closes back inside it may mark the end of the move. Trade against the sweep in London and New York hours.", _liquidity_sweep_reversal),
    ("fair_value_gap", "A three-bar move that leaves a gap between the first and third bar is a fast, one-sided move. Trade with it when it forms, or when price first comes back into the gap.", _fair_value_gap),
    ("order_block_retest", "The last opposite candle before a break of structure is where the move began. Trade in the direction of the break when price first returns to that candle.", _order_block_retest),
    ("break_of_structure", "A close beyond the last swing high or low changes the structure. Trade with the break, or against it.", _break_of_structure),
    ("payroll_friday", "The US jobs report comes out on the first Friday of most months at 12:30 or 13:30 UTC and moves the dollar. Take one side at a fixed hour around it.", _payroll_friday),
    ("quarter_end_flow", "Quarter-end rebalancing is larger than month-end. Take one side at a fixed hour on the last or first weekdays of a quarter.", _quarter_end_flow),
    ("partner_lead", "The other dollar pair often moves first on dollar news. Trade this pair the way the other one has just moved, or against it.", _partner_lead),
    ("previous_week_levels", "Last week's high and low are levels longer-term traders watch. Trade a close beyond them, with it or against it.", _previous_week_levels),
    ("weekend_gap_fill", "A gap between Friday's close and the week's first price often closes. Trade toward the gap closing, or with the gap.", _weekend_gap_fill),
    ("cheap_hours_only", "The same signal costs less when the spread is small and away from the daily rollover. Take sweeps only when the spread is tight, and reversals only away from 21:00 to 23:00 UTC.", _cheap_hours_only),
    ("pound_lead", "The pound and the euro usually move together against the dollar. When one makes a new extreme and the other does not, the laggard may follow or the move may fail. Trade that divergence in liquid hours.", _pound_lead),
)


def backlog_ideas() -> list:
    """Every written idea: the three of `screen.py` first, then the backlog above."""
    ideas = [(idea.name, idea.reason, idea.variants) for idea in IDEAS.values()]
    ideas.extend(BACKLOG)
    return ideas


# ----- what the model is told ------------------------------------------------


def building_blocks() -> dict:
    """The form the model fills in. Every bound here is enforced again when its reply is read."""
    directional = {name: {key: list(bounds) for key, bounds in spec.items()} for name, spec in BLOCKS.items() if name not in FILTER_FAMILIES}
    filters = {name: {key: list(bounds) for key, bounds in BLOCKS[name].items()} for name in FILTER_FAMILIES}
    return {
        "directional_families": directional,
        "filter_families": filters,
        "timeframes": list(LOOP_TIMEFRAMES),
        "stop_pips": list(STOP_PIPS),
        "range_stop": list(RANGE_STOPS),
        "reward_risk": list(REWARD_RISKS),
        "hold_minutes": list(HOLD_MINUTES),
        "direction": list(DIRECTION_MODES),
        "calendar_choices": [{}, {"session": "one of " + ", ".join(SESSIONS)}, {"weekday": "0 (Monday) to 4 (Friday)"}, {"hour": "0 to 23 UTC"}],
    }


NOTES = (
    "clock: the same side every time a bar closes in that UTC hour; side 1 buys, 0 sells. "
    "prev_day_break: close beyond yesterday's high or low; follow 1 trades with the break, 0 against it. "
    "session_range_break: close beyond the high or low of the UTC hours start_hour to start_hour+length, later the same day; start_hour+length must be 24 or less. "
    "swing_break: the close crosses the last confirmed swing high or low (a swing is a bar higher or lower than the 'width' bars on each side); follow 1 trades with the break, 0 against it. "
    "liquidity_sweep: a bar trades beyond the last swing high and closes back below it (sell), or beyond the last swing low and closes back above it (buy). "
    "fvg: a fair value gap of at least min_gap_pips between the first and third of three bars; retest 0 trades with the gap when it forms, retest 1 when price first returns into it within max_age bars. "
    "order_block: the last down candle before a break above a swing high becomes a buy zone, traded when price first returns to it within max_age bars; the mirror image for sells. "
    "partner_move: the other dollar pair has moved more than threshold_pips over lookback bars; follow 1 trades this pair the same way, 0 the other way. "
    "prev_week_break: close beyond last week's high or low; follow as above. "
    "weekend_gap: the week opens at least min_gap_pips from last week's close; follow 1 trades with the gap, 0 toward closing it. "
    "Filters: hours (a window of UTC hours), turn_of_month and turn_of_quarter (last and first weekdays of a month or a quarter), "
    "nth_weekday (for example weekday 4 and nth 1 is the first Friday), tight_spread (the spread is at most max_tenths tenths of a pip), "
    "no_rollover (not between 21:00 and 23:00 UTC, widened by margin hours). "
    "Filters have no direction and must be joined to one directional family as 'filter+family' in alphabetical order, with parameters named 'family.parameter'. "
    "Two directional families may be joined the same way; they then trade only when both point the same way. At most two families. "
    "Every parameter is a whole number. A calendar is {} or exactly one key with one value, for example {\"session\": \"london\"} or {\"weekday\": 2}. "
    "range_stop 0 uses stop_pips; 10, 15, 20 or 30 sizes the stop to 1.0, 1.5, 2.0 or 3.0 times the recent average bar range instead. "
    "A round trip costs about 1.5 to 1.8 pips when it is entered between 00:00 and 16:59 UTC and closed before 21:00 UTC, "
    "and 3.5 to 5 pips when it crosses the 21:00 to 22:00 UTC rollover, where the spread is wide. Stops under 20 pips rarely survive that. "
    "A position still open at the rollover also pays financing: about 0.9 pips a day for a long and 0.3 for a short, three days' worth on Wednesday. "
    "There is no target for how often an idea trades beyond ten trades a year: what counts is the result per trade after costs, in every period."
)

def _foci() -> tuple:
    """One thing at a time to build an idea around, so that every building block gets its turn."""
    out = [f"Build the idea around the '{name}' family." for name in BLOCKS if name not in FILTER_FAMILIES]
    out += [
        "Use the 'turn_of_month' filter with one directional family.",
        "Use the 'turn_of_quarter' filter with one directional family.",
        "Use the 'nth_weekday' filter with the 'clock' family.",
        "Use the 'tight_spread' filter with one directional family.",
        "Use the 'no_rollover' filter with one directional family.",
        "Use the 'hours' filter with a window that lies outside 07:00 to 16:00 UTC.",
        "Keep it in the cheap hours: use the 'hours' filter with a window inside 00:00 to 16:59 UTC and a hold that ends before 21:00 UTC.",
        "Use range_stop 10, 15, 20 or 30 instead of a fixed stop.",
        "Limit the idea to one weekday with the calendar.",
        "Limit the idea to one UTC hour with the calendar.",
        "Use the H4 or the D timeframe and a hold of 1440 minutes or more.",
        "Use a stop of 60 pips or more and a hold of 480 minutes or more.",
    ]
    return tuple(out)


FOCI = _foci()
REFINED = "refine_"
VARIANT_FIELDS = ("family", "timeframe", "params", "calendar", "direction", "stop_pips", "reward_risk", "hold")
LOOP_INSTRUMENT = "EUR_USD"
# The pairs the loop screens ideas on, in turn, `PAIR_BLOCK` ideas each. V2.0.2: EUR_USD alone; GBP_USD was
# taken out when it became a support pair. Signals come from these timeframes; orders fill on M5.
LOOP_INSTRUMENTS = ("EUR_USD",)
LOOP_TIMEFRAMES = ("M15", "M30", "H1", "H4", "D")
PAIR_BLOCK = 8
# Trades a month above which the scoreboard calls a variant frequent. A reporting measure only (V2.0.10):
# nothing is required to trade this often and nothing is ranked on it.
FREQUENT = 15.0


def variant_of(row: dict) -> dict:
    """The settings of a stored variant, with a range stop of 0 where the report predates range stops."""
    return {**{key: row[key] for key in VARIANT_FIELDS}, "range_stop": int(row.get("range_stop", 0) or 0)}


def r_per_month(row: dict) -> float | None:
    """R per month of a stored variant; worked out from its result per trade where the report predates the field."""
    if row.get("r_per_month") is not None:
        return float(row["r_per_month"])
    if row.get("per_trade_r") is None or not row.get("months"):
        return None
    return float(row["per_trade_r"]) * row.get("closed_trades", 0) / row["months"]


def focus_for(seq: int) -> str:
    """What request number `seq` asks the model to build around.

    Without this the model returned to the same few blocks: in its first 66
    ideas it joined the hours filter to a standard indicator almost every time.
    Every `REFINE_EVERY`-th turn belongs to the program's own refinement, so
    those turns are left out of the count and the list is walked without gaps.
    """
    return FOCI[(seq - seq // REFINE_EVERY) % len(FOCI)]


def _root(name: str) -> str:
    """The idea a refinement started from."""
    while name.startswith(REFINED):
        name = name[len(REFINED):]
    return name


def closest_so_far(out_dir: Path, count: int = CLOSEST_SHOWN, instrument: str = LOOP_INSTRUMENT, by: str = "t") -> list:
    """The ideas of one pair that came nearest, each with the variant that got there. Screen results only.

    `by` "t" ranks on the t of the best variant; "r" ranks on R per month, the profit per month in units of risk.
    An idea and the refinements made from it count as one idea, so the list holds different ideas.
    """
    out_dir = Path(out_dir)
    index_path = out_dir / INDEX_NAME
    if not index_path.exists():
        return []
    key = "best_t" if by == "t" else "best_r"

    def measure(item: dict):
        return item["t"] if by == "t" else r_per_month(item)

    lines = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ranked = sorted(
        (line for line in lines if line.get(key) is not None and line.get("report") and line.get("instrument", LOOP_INSTRUMENT) == instrument),
        key=lambda line: (-line[key], line.get("seq", 0)),
    )
    found = []
    roots = set()
    for line in ranked:
        if len(found) >= count + 10:
            break
        root = _root(line["name"])
        if root in roots:
            continue
        try:
            variants = json.loads((out_dir / line["report"]).read_text(encoding="utf-8"))["variants"]
            # Only variants judged on every period, and only this pair's.
            judged = [item for item in variants if item.get("score") is not None and item.get("t") is not None and item.get("instrument", LOOP_INSTRUMENT) == instrument and measure(item) is not None]
            best = max(judged, key=measure)
            paid = r_per_month(best)
            row = {"name": root, "t": round(best["t"], 2), "r_per_month": None if paid is None else round(paid, 3), "trades_per_month": round(best.get("closed_trades", 0) / best["months"], 1) if best.get("months") else None, "variant": variant_of(best)}
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue  # ValueError also covers an idea with no judged variant on this pair
        if any(word in json.dumps(row).lower() for word in BANNED):
            continue
        roots.add(root)
        found.append(row)
    found.sort(key=lambda row: -(row["t"] if by == "t" else row["r_per_month"]))
    return found[:count]


def _rebuild(variant: dict, instrument: str = LOOP_INSTRUMENT, **changes) -> dict | None:
    """A stored variant, for `instrument`, with some fields changed, as a validated candidate. None when the change is not allowed."""
    spec = variant_of(variant)
    spec.update(changes)
    params = {name: int(value) for name, value in spec["params"].items()}
    for prefix in ("session_range_break.", ""):
        if f"{prefix}start_hour" in params and f"{prefix}length" in params:
            params[f"{prefix}start_hour"] = min(params[f"{prefix}start_hour"], 24 - params[f"{prefix}length"])
    try:
        return make_candidate(
            spec["family"], spec["timeframe"], params, spec["calendar"] or None,
            stop_pips=int(spec["stop_pips"]), reward_risk=str(spec["reward_risk"]), hold=int(spec["hold"]), direction=spec["direction"],
            instrument=instrument, range_stop=int(spec["range_stop"]),
        )
    except (SpecError, ValueError, TypeError):
        return None


def one_step_neighbours(variant: dict, instrument: str = LOOP_INSTRUMENT) -> list:
    """Every variant one step from this one: a parameter, the stop, the reward-to-risk, the hold or the calendar hour moved, or one side dropped."""
    variant = variant_of(variant)
    out = []
    for name, (low, high) in family_bounds(variant["family"]).items():
        if high - low <= 1:
            continue  # a two-valued switch (side, follow): its other value is the opposite trade, not a neighbour
        value = int(variant["params"][name])
        wide = max(2, (high - low) // 8)
        for step in (-wide, -1, 1, wide):
            if low <= value + step <= high:
                out.append(_rebuild(variant, instrument, params={**variant["params"], name: value + step}))
    grids = [("reward_risk", REWARD_RISKS), ("hold", HOLD_MINUTES), ("range_stop", RANGE_STOPS)]
    if not variant["range_stop"]:
        grids.append(("stop_pips", STOP_PIPS))  # with a range stop the fixed stop is not used
    for key, grid in grids:
        values = [str(item) for item in grid]
        if str(variant[key]) not in values:
            continue
        at = values.index(str(variant[key]))
        for other in (at - 1, at + 1):
            if 0 <= other < len(values):
                out.append(_rebuild(variant, instrument, **{key: grid[other]}))
    calendar = variant.get("calendar") or {}
    if "hour" in calendar:
        out.extend(_rebuild(variant, instrument, calendar={"hour": (int(calendar["hour"]) + step) % 24}) for step in (-1, 1))
    # A clock signal is one-sided already: dropping a side leaves either the same trades or none.
    if variant.get("direction", "both") == "both" and "clock" not in family_parts(variant["family"]):
        out.extend(_rebuild(variant, instrument, direction=mode) for mode in ("long", "short"))
    own = _rebuild(variant, instrument)
    seen = set() if own is None else {own["candidate_hash"]}
    unique = []
    for candidate in out:
        if candidate is None or candidate["candidate_hash"] in seen:
            continue
        seen.add(candidate["candidate_hash"])
        unique.append(candidate)
    return unique


def refined_idea(seq: int, out_dir: Path, *, known: set = frozenset(), seed: int = SEED, instrument: str = LOOP_INSTRUMENT) -> dict | None:
    """One-step changes to the best variant of one of a pair's closest ideas. Made by the program, not by the model.

    Refinement turns alternate between the ideas with the highest t and the
    ideas with the highest R per month, so that neither measure is climbed
    alone. An idea is refined only while that keeps paying: its neighbours are
    the variants one step from its best variant; if one does better the best
    variant moves and there are new neighbours, and if none does they run out,
    the idea is dropped, and the next one down takes its place. An idea whose
    measure is not positive is never refined. None when nothing is left.
    """
    turn = seq // REFINE_EVERY
    by = "t" if turn % 2 == 0 else "r"
    alive = []
    for row in closest_so_far(out_dir, REFINE_POOL, instrument, by):
        if (row["t"] if by == "t" else row["r_per_month"]) <= 0:
            break
        fresh = [candidate for candidate in one_step_neighbours(row["variant"], instrument) if candidate["candidate_hash"] not in known]
        if fresh:
            alive.append((row, fresh))
        if len(alive) >= CLOSEST_SHOWN:
            break
    if not alive:
        return None
    pick, fresh = alive[(turn // 2) % len(alive)]
    random.Random(f"refine|{seed}|{seq}").shuffle(fresh)
    standing = f"t {pick['t']:+.2f}" if by == "t" else f"{pick['r_per_month']:+.2f}R a month"
    return {
        "name": f"{REFINED}{pick['name']}",
        "reason": (
            f"One-step changes to the best variant of {pick['name']} ({standing}): a parameter, the stop, the reward-to-risk or the hold moved one step. "
            "A real effect should hold nearby; a lucky one scatters."
        ),
        "candidates": fresh[:MAX_PROPOSED],
    }


INSTRUCTIONS = (
    "You propose trading ideas for the currency pair named in the pair field, to be tested on history. Build the idea the way the focus field says. Reply with one JSON object and nothing else: "
    '{"name": short_snake_case, "reason": one or two sentences on why it might work, "variants": [1 to %d objects]}. '
    'Each variant is {"family": ..., "timeframe": ..., "params": {...}, "calendar": {} or one key, "direction": "both"|"long"|"short", '
    '"stop_pips": ..., "range_stop": 0|10|15|20|30, "reward_risk": "1.0"|"1.5"|"2.0"|"3.0", "hold": minutes}. Use only the values listed in building_blocks. '
    "Every parameter of every family used must be given. Propose something different from what was tried. "
    "What was tried is listed with its t statistic and its R per month, the profit per month in units of the amount risked per trade. "
    "A t below the hurdle failed; a negative t or a negative R per month means it lost money. What is wanted is a positive result per trade after costs that holds in every period; "
    "an idea that trades rarely and earns more on each trade is as welcome as one that trades often."
) % MAX_PROPOSED

EXAMPLE = {
    "name": "pound_divergence_london",
    "reason": "A divergence between the euro and the pound during London hours may resolve in the direction of the stronger one.",
    "variants": [
        {"family": "hours+smt", "timeframe": "M30", "params": {"hours.start": 7, "hours.length": 9, "smt.lookback": 10}, "calendar": {}, "direction": "both", "stop_pips": 30, "reward_risk": "2.0", "hold": 240}
    ],
}


def tried_summary(index_path: Path, limit: int = 40) -> list:
    """The latest ideas and how they did. Screen results only; nothing from 2024 on exists in the index."""
    index_path = Path(index_path)
    if not index_path.exists():
        return []
    lines = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for line in lines[-limit:]:
        row = {"name": line["name"], "pair": line.get("instrument", LOOP_INSTRUMENT), "families": line.get("families"), "best_t": None if line.get("best_t") is None else round(line["best_t"], 2), "best_r_per_month": None if line.get("best_r") is None else round(line["best_r"], 2), "passed": line.get("passed", 0)}
        if not any(word in json.dumps(row).lower() for word in BANNED):
            rows.append(row)
    return rows


def idea_prompt(index_path: Path, screened: int, seq: int = 0, instrument: str = LOOP_INSTRUMENT) -> str:
    out_dir = Path(index_path).parent
    summary = {
        "pair": instrument,
        "focus": focus_for(seq),
        "building_blocks": building_blocks(),
        "notes": NOTES,
        "closest_so_far_by_t": closest_so_far(out_dir, CLOSEST_SHOWN, instrument, "t"),
        "best_so_far_by_r_per_month": closest_so_far(out_dir, CLOSEST_SHOWN, instrument, "r"),
        "variants_screened_so_far": f"{screened:,}",
        "t_hurdle": round(luck_hurdle(screened + MAX_PROPOSED), 2),
        "tried": tried_summary(index_path, TRIED_SHOWN),
        "example_reply": EXAMPLE,
    }
    # `build_prompt` refuses a summary that carries anything from the closed years or a secret.
    return INSTRUCTIONS + "\n" + build_prompt(summary)


# ----- reading a reply -------------------------------------------------------


def _slug(text) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:48] or "idea"


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise SpecError("a number was expected")
    return float(value)


def _nearest(value, grid) -> float:
    number = _number(value)
    return min(grid, key=lambda choice: (abs(float(choice) - number), float(choice)))


def _calendar(raw) -> dict:
    """The calendar of a proposal. Harmless slips of form are repaired; anything else is refused."""
    if raw in (None, "", "none", {}, []):
        return {}
    if isinstance(raw, str):
        if raw in SESSIONS:
            return {"session": raw}
        raise SpecError("a calendar is an object")
    if not isinstance(raw, dict):
        raise SpecError("a calendar is an object")
    raw = {key: value for key, value in raw.items() if key != "none" and value not in (None, "", [], {})}
    if not raw:
        return {}
    if len(raw) != 1 or set(raw) - set(CALENDAR_KEYS):
        raise SpecError("a calendar holds at most one of session, weekday, hour")
    key, value = next(iter(raw.items()))
    if isinstance(value, list):
        if len(value) != 1:
            raise SpecError("a calendar key holds one value")
        value = value[0]
    if key == "session":
        if value not in SESSIONS:
            raise SpecError("unknown session")
        return {"session": value}
    number = _number(value)
    if int(number) != number or not (0 <= number <= (4 if key == "weekday" else 23)):
        raise SpecError(f"{key} out of range")
    return {key: int(number)}


def parse_variant(item: dict, instrument: str = LOOP_INSTRUMENT) -> dict:
    """One proposed variant as a validated candidate. Raises when it does not fit the form.

    The families, the parameter names, the timeframe and the direction must be
    exactly right. Numbers are tidied: a parameter is rounded and held inside
    its declared bounds, and the stop, reward-to-risk and hold move to the
    nearest value of their grids. What is tested is what is recorded.
    """
    if not isinstance(item, dict) or set(item) - VARIANT_KEYS:
        raise MaliciousProposal("a variant has unknown fields")
    family = str(item.get("family", ""))
    parts = family_parts(family)
    if any(part in MODEL_FAMILIES for part in parts):
        raise SpecError("a trained model's signals are not something to propose")
    if any(part in EXPRESSION_FAMILIES for part in parts):
        raise SpecError("a registered expression is proposed through the research engine, not through this form")
    if all(part in FILTER_FAMILIES for part in parts):
        raise SpecError("a filter needs a directional family")
    params = item.get("params")
    bounds = family_bounds(family)
    if not isinstance(params, dict) or set(params) != set(bounds):
        raise SpecError("every parameter of the family must be given, and no other")
    tidy = {name: int(min(max(round(_number(params[name])), low), high)) for name, (low, high) in bounds.items()}
    for prefix in ("session_range_break.", ""):
        if f"{prefix}start_hour" in tidy and f"{prefix}length" in tidy:
            tidy[f"{prefix}start_hour"] = min(tidy[f"{prefix}start_hour"], 24 - tidy[f"{prefix}length"])
    direction = str(item.get("direction", "both"))
    if direction not in DIRECTION_MODES:
        raise SpecError("unknown direction")
    timeframe = str(item.get("timeframe", ""))
    if timeframe not in LOOP_TIMEFRAMES:
        raise SpecError("the loop reads signals from M15, M30, H1, H4 and D")
    hold = int(_nearest(item.get("hold", 0), HOLD_MINUTES))
    return make_candidate(
        family,
        timeframe,
        tidy,
        _calendar(item.get("calendar")) or None,
        stop_pips=int(_nearest(item.get("stop_pips", 0), STOP_PIPS)),
        reward_risk=str(_nearest(item.get("reward_risk", 0), REWARD_RISKS)),
        hold=hold,
        direction=direction,
        instrument=instrument,
        range_stop=int(_nearest(item.get("range_stop") or 0, RANGE_STOPS)),
    )


def parse_idea(raw: str, *, known: set = frozenset(), instrument: str = LOOP_INSTRUMENT) -> dict | None:
    """A model reply as an idea: a name, a reason and the variants that fit the form and are new.

    None when the reply is not the JSON object asked for, carries anything that
    looks like code or a credential, or holds no usable new variant.
    """
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or set(payload) - IDEA_KEYS or not isinstance(payload.get("variants"), list):
        return None
    blob = json.dumps(payload).lower()
    if any(word in blob for word in BANNED):
        return None
    reason = payload.get("reason")
    if not isinstance(reason, str) or not 10 <= len(reason) <= 600:
        return None
    candidates = []
    seen = set(known)
    for item in payload["variants"][:MAX_PROPOSED]:
        try:
            candidate = parse_variant(item, instrument)
        except (MaliciousProposal, SpecError, ValueError, TypeError, KeyError):
            continue
        if candidate["candidate_hash"] in seen:
            continue
        seen.add(candidate["candidate_hash"])
        candidates.append(candidate)
    if not candidates:
        return None
    return {"name": _slug(payload.get("name")), "reason": reason.strip(), "candidates": candidates}


# ----- the three sources -----------------------------------------------------


def ollama_transport(model: str = DEFAULT_MODEL, url: str = OLLAMA_URL, timeout: float = 300.0):
    """A function that sends a prompt to the model on this computer and returns its reply."""
    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("the idea model is reached on this computer only")

    def send(prompt: str, seed: int) -> str:
        # The context is set here so that a long list of earlier ideas cannot push the instructions out of it.
        body = {"model": model, "prompt": prompt, "format": "json", "stream": False, "think": False, "options": {"temperature": 0.9, "seed": int(seed), "num_predict": 1100, "num_ctx": 8192}}
        request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())["response"]

    return send


def _draw(rng: random.Random, family: str) -> dict:
    params = {}
    for name, (low, high) in family_bounds(family).items():
        params[name] = rng.randint(low, high)
    return params


def sampled_idea(seq: int, *, seed: int = SEED, known: set = frozenset(), instrument: str = LOOP_INSTRUMENT) -> dict | None:
    """A seeded idea from the building blocks: one directional signal, usually behind one filter."""
    rng = random.Random(f"auto|{seed}|{seq}")
    directional = sorted(name for name in BLOCKS if name not in FILTER_FAMILIES)
    candidates = []
    seen = set(known)
    base = rng.choice(directional)
    family = "+".join(sorted((base, rng.choice(FILTER_FAMILIES)))) if rng.random() < 0.7 else base
    timeframe = rng.choice(("M15", "M30", "H1", "H4"))
    stop = rng.choice([value for value in STOP_PIPS if value >= 20])
    range_stop = rng.choice(RANGE_STOPS[1:]) if rng.random() < 0.3 else 0
    reward = rng.choice(REWARD_RISKS)
    holds = [value for value in HOLD_MINUTES if value >= 240]
    for _ in range(40):
        if len(candidates) >= 6:
            break
        try:
            params = _draw(rng, family)
            if "session_range_break.start_hour" in params or "start_hour" in params:
                key = "session_range_break.start_hour" if "session_range_break.start_hour" in params else "start_hour"
                length = key.replace("start_hour", "length")
                params[key] = min(params[key], 24 - params[length])
            if "ma_trend.fast" in params or "fast" in params:
                fast, slow = ("ma_trend.fast", "ma_trend.slow") if "ma_trend.fast" in params else ("fast", "slow")
                params[fast] = min(params[fast], max(2, params[slow] // 2))
            candidate = make_candidate(family, timeframe, params, None, stop_pips=stop, reward_risk=reward, hold=rng.choice(holds), direction="both", instrument=instrument, range_stop=range_stop)
        except (SpecError, ValueError):
            continue
        if candidate["candidate_hash"] in seen:
            continue
        seen.add(candidate["candidate_hash"])
        candidates.append(candidate)
    if not candidates:
        return None
    return {"name": f"sample_{_slug(family)}_{timeframe.lower()}", "reason": f"Seeded sample of {family} on {timeframe}. No story behind it; it keeps the loop moving when the model gives nothing usable.", "candidates": candidates}


# ----- the loop --------------------------------------------------------------


def _append(path: Path, record: dict) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def _index_names(index_path: Path) -> set:
    if not Path(index_path).exists():
        return set()
    return {json.loads(line)["name"] for line in Path(index_path).read_text(encoding="utf-8").splitlines() if line.strip()}


def run_idea(context: DiscoveryContext, out_dir: Path, seq: int, origin: str, name: str, reason: str, candidates: list, say, focus: str | None = None, label: str | None = None) -> dict:
    """Screen one idea, file its report under `auto/`, and add one line to the index.

    `label` names the report file when the idea is not one of the loop's numbered turns (then `seq` is -1).
    """
    out_dir = Path(out_dir)
    report_dir = out_dir / AUTO_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    label = label or f"{seq:05d}_{name}"
    started = time.monotonic()
    body = screen_and_record(context, label, reason, candidates, out_dir, say)
    # `screen_and_record` writes `<label>.json` beside the log; keep the loop's reports in their own folder.
    (out_dir / f"{label}.json").replace(report_dir / f"{label}.json")
    rows = body["variants"]
    best = next((row for row in rows if row["t"] is not None), None)
    paying = [value for value in (r_per_month(row) for row in rows if row["t"] is not None) if value is not None]
    record = {
        "utc": datetime.now(UTC).isoformat(),
        "seq": seq,
        "origin": origin,
        "focus": focus,
        "instrument": context.instrument,
        "name": name,
        "reason": reason,
        "families": sorted({row["family"] for row in rows}),
        "variants": len(rows),
        "best_t": None if best is None else best["t"],
        "best_r": max(paying) if paying else None,
        "positive_in_every_period": body["positive_in_every_period"],
        "passed": len(body["passed"]),
        "passed_hashes": body["passed"],
        "variants_screened_so_far": body["variants_screened_so_far"],
        "luck_hurdle_t": body["luck_hurdle_t"],
        "report": f"{AUTO_DIR}/{label}.json",
        "seconds": round(time.monotonic() - started, 1),
    }
    _append(out_dir / INDEX_NAME, record)
    shown = "none" if record["best_t"] is None else f"{record['best_t']:+.2f}"
    say(
        f"#{seq} {origin} {name}: {record['variants']} variants, best t {shown} against {record['luck_hurdle_t']:.2f}, "
        f"{record['positive_in_every_period']} up in every period, {record['passed']} PASSED; {record['variants_screened_so_far']} screened so far"
    )
    return record


def run_auto(
    parquet_root: Path | None,
    *,
    out_dir: Path = DEFAULT_DIR,
    minutes: float | None = None,
    max_ideas: int | None = None,
    transport=None,
    context: DiscoveryContext | None = None,
    contexts: dict | None = None,
    instruments=LOOP_INSTRUMENTS,
    use_sampler: bool = True,
    say=None,
) -> dict:
    """Propose and screen ideas until the stop file, the time limit or `max_ideas`.

    The pairs take turns, `PAIR_BLOCK` ideas each. A variant that passes on one
    pair is at once run on the others unchanged. `transport(prompt, seed)`
    returns the model's reply; None means no model is used. `context` runs the
    loop on that one context's pair; `contexts` maps pairs to contexts.
    Create `STOP` in `out_dir` to stop after the idea in hand.
    """
    say = say if say is not None else (lambda line: print(f"{datetime.now(UTC).strftime('%H:%M:%S')}Z {line}", flush=True))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / INDEX_NAME
    log_path = out_dir / LOG_NAME
    stop = out_dir / STOP_FILE
    if context is not None:
        contexts = {context.instrument: context}
    if contexts is None:
        contexts = {}
        for instrument in instruments:
            say(f"loading 2010-2023 {instrument} candles for {', '.join(LOOP_TIMEFRAMES)}")
            contexts[instrument] = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=LOOP_TIMEFRAMES, folds=SCREEN_FOLDS, instrument=instrument)
    instruments = tuple(contexts)
    # Every context of one run is charged under one cost model. A variant counts as known when it was judged under it;
    # one judged only under an earlier cost model may be judged again, and is then counted again (spec V2.0.7).
    cost_model = next(iter(contexts.values())).cost_model
    deadline = None if minutes is None else time.monotonic() + float(minutes) * 60
    # One past the highest number used, so a number is never given to two ideas.
    used = [json.loads(line).get("seq", -1) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()] if index_path.exists() else []
    seq = 1 + max(used, default=-1)
    done = 0
    counts = {"backlog": 0, "model": 0, "sampler": 0, "refine": 0, "crosspair": 0}
    misses = 0
    stopped = "nothing_left"
    names = _index_names(index_path)
    # Written ideas first, on every pair. On the home pair an idea keeps its name; elsewhere the pair is added to it.
    queue = []
    for instrument in instruments:
        for name, reason, build in backlog_ideas():
            label = name if instrument == LOOP_INSTRUMENT else f"{name}_{instrument.lower()}"
            if label not in names:
                queue.append((label, reason, build, instrument))
    while True:
        if stop.exists():
            stopped = "stop_file"
            break
        if deadline is not None and time.monotonic() >= deadline:
            stopped = "deadline"
            break
        if max_ideas is not None and done >= max_ideas:
            stopped = "max_ideas"
            break
        known = screened_hashes(log_path, cost_model)
        idea = None
        origin = None
        focus = None
        if queue:
            name, reason, build, instrument = queue.pop(0)
            built = [candidate if instrument == LOOP_INSTRUMENT else _rebuild(candidate, instrument) for candidate in build()]
            fresh = [candidate for candidate in built if candidate is not None and candidate["timeframe"] in contexts[instrument].signals and candidate["candidate_hash"] not in known]
            if not fresh:
                continue
            idea, origin = {"name": name, "reason": reason, "candidates": fresh}, "backlog"
        else:
            instrument = instruments[(seq // PAIR_BLOCK) % len(instruments)]
            if seq % REFINE_EVERY == REFINE_EVERY - 1:
                # The program's own turn: step around the best variant of one of this pair's closest ideas.
                idea, origin = refined_idea(seq, out_dir, known=known, instrument=instrument), "refine"
            elif use_sampler and seq % EXPLORE_EVERY == EXPLORE_TURN:
                # Exploration: a random combination of building blocks that nobody argued for.
                idea, origin = sampled_idea(seq, known=known, instrument=instrument), "sampler"
            if idea is None and transport is not None and misses < MODEL_PATIENCE:
                try:
                    focus = focus_for(seq)
                    idea = parse_idea(transport(idea_prompt(index_path, research_count(out_dir), seq, instrument), SEED * 100003 + seq + misses), known=known, instrument=instrument)
                except Exception as exc:  # the model being down must not stop the loop
                    say(f"model unavailable ({exc.__class__.__name__}); the sampler takes this turn")
                    idea = None
                    misses = MODEL_PATIENCE
                origin = "model"
                if idea is None:
                    misses += 1
                    continue
            if idea is None and use_sampler:
                idea, origin, focus = sampled_idea(seq, known=known, instrument=instrument), "sampler", None
                misses = 0
                if idea is None:
                    seq += 1
                    continue
            if idea is None:
                break
        misses = 0 if origin == "model" else misses
        record = None
        try:
            record = run_idea(contexts[instrument], out_dir, seq, origin, idea["name"], idea["reason"], idea["candidates"], say, focus)
        except Exception:
            say(f"idea #{seq} {idea['name']} could not be screened:")
            traceback.print_exc()
        seq += 1
        done += 1
        counts[origin] += 1
        if record is not None and record["passed"]:
            # Whatever passes on one pair is run on the others at once, with every setting unchanged.
            winners = [candidate for candidate in idea["candidates"] if candidate["candidate_hash"] in set(record["passed_hashes"])]
            for other in instruments:
                if other == instrument:
                    continue
                carried = [item for item in (_rebuild(candidate, other) for candidate in winners) if item is not None and item["candidate_hash"] not in screened_hashes(log_path, cost_model)]
                if not carried:
                    continue
                label = f"carried_{idea['name']}_{other.lower()}_{seq}"
                try:
                    run_idea(contexts[other], out_dir, -1, "crosspair", label, f"What passed on {instrument} in {idea['name']}, run on {other} with every setting unchanged.", carried, say, label=label)
                    counts["crosspair"] += 1
                except Exception:
                    say(f"carrying {idea['name']} to {other} failed:")
                    traceback.print_exc()
    summary = {"stopped": stopped, "ideas_this_run": done, "by_origin": counts, "variants_screened_so_far": research_count(out_dir)}
    say(json.dumps(summary))
    return summary
