"""Deterministic search proposals. Ollama proposals are optional inputs.

The search policy (ATLAS_MASTER_SPEC.md V1.3) has three kinds of proposal, all
for one calendar slice at a time:

- coverage: a fixed, seeded set of candidates for every (slice, timeframe,
  family), so each family is tried with several stops, targets, holds and
  directions instead of one trade shape. A family is one of the 11 single
  families or one of their 55 pairs (V1.4);
- refinement: every one-knob neighbour of a lineage incumbent. Signal
  parameters, stop, reward-to-risk, hold and direction are each stepped in both
  directions. The incumbent moves only to a neighbour that scores higher;
- exploration: seeded random candidates once the best lineages of a slice have
  no untried neighbour left.

Nothing here scores a candidate. Scores come from `DiscoveryContext.evaluate`.
"""

from __future__ import annotations

import random
import time
from decimal import Decimal

import pandas as pd

from atlas.atlas_core.instruments import GRANULARITY_TIMEDELTA
from atlas.atlas_core.metrics import summarise_backtest
from atlas.atlas_core.rewards import HOLD_MINUTES, REWARD_RISKS, STOP_PIPS
from atlas.atlas_core.splits import assert_discovery_frame
from atlas.execution import SimConfig, simulate
from atlas.local_research.dsl import (
    DIRECTION_MODES,
    FAMILIES,
    SEARCH_FAMILIES,
    SpecError,
    candidate_id,
    compile_intents,
    family_bounds,
    family_parts,
    join_params,
)
from atlas.local_research.evaluate import make_candidate

MONTH_SLICES = tuple({"month": month} for month in range(1, 13))
WEEKDAY_SLICES = tuple({"weekday": day} for day in range(5))
# One slice at a time: the twelve months, then the five weekdays.
SLICES = MONTH_SLICES + WEEKDAY_SLICES

# Stops (pips) and holds (minutes) a coverage or exploration candidate starts
# from on each timeframe. Refinement may step outside them along the full grids.
TIMEFRAME_SHAPES = {
    "M5": {"stops": (5, 8, 10, 15, 20, 30), "holds": (30, 60, 120, 240, 480)},
    "M15": {"stops": (8, 10, 15, 20, 30, 45), "holds": (60, 120, 240, 480, 960)},
    "M30": {"stops": (10, 15, 20, 30, 45, 60), "holds": (120, 240, 480, 960, 1440)},
    "H1": {"stops": (15, 20, 30, 45, 60, 90), "holds": (240, 480, 960, 1440, 2880)},
    "H4": {"stops": (20, 30, 45, 60, 90, 120), "holds": (480, 960, 1440, 2880, 5760)},
    "D": {"stops": (30, 45, 60, 90, 120), "holds": (1440, 2880, 5760)},
}
# Direction of the n-th coverage candidate of a cell.
COVERAGE_DIRECTIONS = ("both", "both", "long", "short", "both", "both")
COVERAGE_PER_CELL = len(COVERAGE_DIRECTIONS)


def _sample_single(rng: random.Random, family: str) -> dict:
    params = {}
    for name, (low, high) in FAMILIES[family].items():
        if isinstance(low, int) and isinstance(high, int):
            params[name] = rng.randint(low, high)
        else:
            params[name] = low
    if family == "ma_trend" and params["fast"] >= params["slow"]:
        params["fast"] = max(2, params["slow"] // 2)
    if family == "rsi" and params["low"] >= params["high"]:
        params["low"] = 30
        params["high"] = 70
    return params


def sample_params(rng: random.Random, family: str) -> dict:
    """Random parameters inside the bounds of a single or a combined family."""
    return join_params([(part, _sample_single(rng, part)) for part in family_parts(family)])


def _clamp_single(family: str, params: dict) -> dict:
    cleaned = {}
    for name, (low, high) in FAMILIES[family].items():
        value = int(params.get(name, low))
        cleaned[name] = min(int(high), max(int(low), value))
    if family == "ma_trend" and cleaned["fast"] >= cleaned["slow"]:
        cleaned["fast"] = max(2, cleaned["slow"] // 2)
    if family == "rsi" and cleaned["low"] >= cleaned["high"]:
        cleaned["low"] = 30
        cleaned["high"] = 70
    return cleaned


def clamp_params(family: str, params: dict) -> dict:
    """Bring parameters back inside the bounds, part by part for a combined family."""
    parts = family_parts(family)
    pieces = []
    for part in parts:
        prefix = "" if len(parts) == 1 else f"{part}."
        raw = {name: params[prefix + name] for name in FAMILIES[part] if prefix + name in params}
        pieces.append((part, _clamp_single(part, raw)))
    return join_params(pieces)


def param_steps(family: str, name: str) -> tuple[int, int]:
    """A small and a large step for one integer parameter, from the width of its bounds."""
    low, high = family_bounds(family)[name]
    span = int(high) - int(low)
    small = max(1, round(span / 12))
    large = max(small + 1, round(span / 4))
    return small, large


def _try(family, timeframe, params, calendar, stop_pips, reward_risk, hold, direction) -> dict | None:
    try:
        return make_candidate(family, timeframe, params, calendar, stop_pips=stop_pips, reward_risk=reward_risk, hold=hold, direction=direction)
    except SpecError:
        return None


def coverage_design(calendar: dict, timeframe: str, family: str, *, seed: int, count: int = COVERAGE_PER_CELL) -> list[dict]:
    """The fixed coverage candidates of one (slice, timeframe, family) cell.

    The draw depends only on the seed and the cell, so a resumed run proposes
    exactly the same candidates.
    """
    shape = TIMEFRAME_SHAPES[timeframe]
    out = []
    seen = set()
    for index in range(count):
        rng = random.Random(f"coverage|{seed}|{sorted(calendar.items())}|{timeframe}|{family}|{index}")
        candidate = _try(
            family,
            timeframe,
            sample_params(rng, family),
            calendar,
            rng.choice(shape["stops"]),
            rng.choice(REWARD_RISKS),
            rng.choice(shape["holds"]),
            COVERAGE_DIRECTIONS[index % len(COVERAGE_DIRECTIONS)],
        )
        if candidate is not None and candidate["candidate_hash"] not in seen:
            seen.add(candidate["candidate_hash"])
            out.append(candidate)
    return out


def neighbors(candidate: dict) -> list[dict]:
    """Every one-knob neighbour of a candidate, in a fixed order.

    Each signal parameter moves by a small and a large step in both directions.
    The stop, the reward-to-risk and the hold each move one place along their
    grid in both directions. The direction mode takes its other two values. The
    slice, the timeframe and the family never change: a child is always compared
    with its parent on the same slice.
    """
    family = candidate["family"]
    timeframe = candidate["timeframe"]
    calendar = candidate["calendar"]
    base = dict(candidate["params"])
    found = []
    seen = {candidate["candidate_hash"]}

    def add(params=None, stop_pips=None, reward_risk=None, hold=None, direction=None):
        made = _try(
            family,
            timeframe,
            clamp_params(family, params if params is not None else base),
            calendar,
            candidate["stop_pips"] if stop_pips is None else stop_pips,
            candidate["reward_risk"] if reward_risk is None else reward_risk,
            candidate["hold"] if hold is None else hold,
            candidate["direction"] if direction is None else direction,
        )
        if made is not None and made["candidate_hash"] not in seen:
            seen.add(made["candidate_hash"])
            found.append(made)

    for name in family_bounds(family):
        small, large = param_steps(family, name)
        for delta in (-small, small, -large, large):
            moved = dict(base)
            moved[name] = int(base[name]) + delta
            add(params=moved)
    for grid, key in ((STOP_PIPS, "stop_pips"), (REWARD_RISKS, "reward_risk"), (HOLD_MINUTES, "hold")):
        position = grid.index(candidate[key])
        for step in (-1, 1):
            if 0 <= position + step < len(grid):
                add(**{key: grid[position + step]})
    for mode in DIRECTION_MODES:
        if mode != candidate["direction"]:
            add(direction=mode)
    return found


def explore_candidate(rng: random.Random, calendar: dict, timeframes) -> dict | None:
    """One random candidate for a slice: any single or combined family, any allowed timeframe, any shape."""
    timeframe = rng.choice(tuple(timeframes))
    family = rng.choice(SEARCH_FAMILIES)
    minimum_hold = GRANULARITY_TIMEDELTA[timeframe].total_seconds() / 60
    holds = [hold for hold in HOLD_MINUTES if hold >= minimum_hold]
    return _try(
        family,
        timeframe,
        sample_params(rng, family),
        calendar,
        rng.choice(STOP_PIPS),
        rng.choice(REWARD_RISKS),
        rng.choice(holds),
        rng.choice(DIRECTION_MODES),
    )


def adopt_child(parent: dict, child: dict) -> bool:
    """The seed rule. A child replaces its parent only by a strictly higher score.

    Both must have a score under the same objective and the same cost model, on
    the same slice. Anything else is not comparable and is never adopted.
    """
    if child.get("score") is None or parent.get("score") is None:
        return False
    if child.get("objective") != parent.get("objective") or child.get("cost_model") != parent.get("cost_model"):
        return False
    if child.get("slice") != parent.get("slice"):
        return False
    return float(child["score"]) > float(parent["score"])


def evaluate_candidate(close, times, candles, family, params, config: SimConfig | None = None, calendar: dict | None = None):
    frame = pd.DataFrame({"decision_time": list(times), "close": list(close)})
    assert_discovery_frame(frame.rename(columns={"decision_time": "close_time"}))
    intents = compile_intents(family, params, close, times, calendar=calendar, frame=frame)
    result = simulate(candles, intents, config or SimConfig(slippage_pips=Decimal("0"), adverse_cost_pips=Decimal("0")))
    summary = summarise_backtest(result, (config or SimConfig()).starting_equity)
    summary["strategy_id"] = candidate_id(family, "M5", params, calendar)
    summary["qualified"] = False
    summary["selection_score"] = None
    return summary


def run_search(close, times, candles, ledger, *, n_trials: int, seed: int, stop_flag: dict | None = None, families: tuple[str, ...] | None = None):
    """Single-tape ledger scaffold used to test resume and replay.

    It records a reporting summary per candidate. It does not produce a
    discovery score and does not rank anything: ranking exists only through
    `assess_folds` on the walk-forward folds.
    """
    frame = pd.DataFrame({"close_time": list(times)})
    assert_discovery_frame(frame)
    rng = random.Random(seed)
    names = families or tuple(FAMILIES)
    stop_flag = stop_flag if stop_flag is not None else {"stop": False}
    completed = []
    for index in range(n_trials):
        if stop_flag.get("stop"):
            break
        family = names[index % len(names)]
        params = sample_params(rng, family)
        digest = candidate_id(family, "M5", params, None)
        if ledger.has(digest):
            continue
        leaderboard = "specialist" if family == "time_of_day" else "general"
        ledger.start(digest, family, params, None, leaderboard, seed)
        started = time.perf_counter()
        try:
            summary = evaluate_candidate(close, times, candles, family, params)
            ledger.complete(digest, summary, time.perf_counter() - started)
            completed.append(digest)
        except Exception as exc:
            ledger.fail(digest, exc.__class__.__name__ + ": " + str(exc)[:400])
    return {"completed": ledger.counts(), "finalists": [], "attempted": n_trials, "evaluated": completed}


def optuna_sample(family: str, n_trials: int, seed: int) -> list[dict]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    bounds = FAMILIES[family]

    def objective(trial):
        params = {}
        for name, (low, high) in bounds.items():
            params[name] = trial.suggest_int(name, int(low), int(high))
        return -abs(params[next(iter(params))] - int(bounds[next(iter(bounds))][0]))

    study.optimize(objective, n_trials=n_trials)
    return [dict(trial.params) for trial in study.trials]
