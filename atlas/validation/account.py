"""The account figure (ATLAS_MASTER_SPEC.md V1.5.3).

One simulation of the selected models run the way the live script would run
them. On each UTC date two models are eligible: the month model of that month
and the weekday model of that weekday. The one with the higher discovery score
makes that date's decisions; the other sits the date out. One position at a
time. The simulator is the shared one, with risk per trade raised from the
discovery 0.25% and the entry halt set to 15% below the high.

Risk per trade is chosen on 2017-2023 only: the largest value, in steps of
0.01% and at most 2%, at which the account's worst fall there is at most 10%.
The same models and the same risk are then run on the validation window.

Raising risk multiplies a lucky result exactly as it multiplies a real one.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

import numpy as np
import pandas as pd

from atlas.atlas_core.metrics import eligible_months, fold_metrics_from_result
from atlas.atlas_core.rewards import execution_template
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.stops import verify_stops
from atlas.execution import simulate
from atlas.local_research.dsl import intents_at, thin_entries
from atlas.local_research.evaluate import DiscoveryContext, candidate_from_payload

UTC = timezone.utc
# The script stops opening trades, and closes an open one, this far below the high.
ACCOUNT_HALT = Decimal("0.15")
# Worst fall on 2017-2023 the risk is sized to. The gap to the halt is deliberate.
TARGET_DRAWDOWN = 0.10
RISK_STEP = Decimal("0.0001")
RISK_CAP = Decimal("0.02")
# 2017-2023 as one continuous run, so a fall that spans two test windows is seen whole.
ACCOUNT_FOLD = Fold("d2017_2023", datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2017, 1, 1, tzinfo=UTC), datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC))


def _slice(model: dict) -> tuple[str, int]:
    name, _, value = str(model["slice"]).partition(":")
    if name not in ("month", "weekday") or not value.lstrip("-").isdigit():
        raise ValueError(f"the account runs month and weekday models, not {model['slice']}")
    return name, int(value)


def _rank(model: dict):
    # Higher score first; then the lower drawdown, then the id (section 7's tie-break).
    return (-float(model["score"]), float(model.get("max_drawdown") or 0.0), str(model["candidate_hash"]))


def day_table(models: list[dict], allowed: set | None = None) -> np.ndarray:
    """Which model is in charge on each (month, weekday). -1 where none is.

    `allowed` restricts the choice to those candidate hashes; forward trading
    passes the candidates that passed validation.
    """
    month_model: dict[int, int] = {}
    weekday_model: dict[int, int] = {}
    for index, model in enumerate(models):
        if allowed is not None and model["candidate_hash"] not in allowed:
            continue
        kind, value = _slice(model)
        book = month_model if kind == "month" else weekday_model
        if value not in book or _rank(model) < _rank(models[book[value]]):
            book[value] = index
    table = np.full((13, 7), -1, dtype=np.int64)
    for month in range(1, 13):
        for weekday in range(7):
            eligible = [index for index in (month_model.get(month), weekday_model.get(weekday)) if index is not None]
            if eligible:
                table[month, weekday] = min(eligible, key=lambda index: _rank(models[index]))
    return table


def account_intents(context: DiscoveryContext, models: list[dict], table: np.ndarray) -> list:
    """Orders of every model on the dates it is in charge, inside the context's single window."""
    if len(context.folds) != 1:
        raise ValueError("the account is simulated as one continuous window")
    intents = []
    calendars: dict[str, tuple] = {}
    for index, model in enumerate(models):
        candidate = candidate_from_payload(model)
        timeframe = candidate["timeframe"]
        tape = context.signals[timeframe]
        if timeframe not in calendars:
            stamps = pd.to_datetime(tape.frame["close_time"], utc=True)
            calendars[timeframe] = (stamps.dt.month.to_numpy(), stamps.dt.day_of_week.to_numpy())
        months, weekdays = calendars[timeframe]
        directions = context.decisions(candidate)
        directions[table[months, weekdays] != index] = 0
        low, high = tape.fold_bounds[0]
        window = directions[low:high]
        stamp_ns = tape.stamp_ns[low:high]
        kept = thin_entries(window, stamp_ns, candidate["hold"])
        intents.extend(
            intents_at(
                kept,
                window,
                stamp_ns,
                execution=execution_template(candidate["stop_pips"], candidate["reward_risk"]),
                hold_minutes=candidate["hold"],
                strategy_id=candidate["candidate_hash"],
                model_id=candidate["family"],
                timeframe=timeframe,
            )
        )
    return intents


def simulate_account(context: DiscoveryContext, models: list[dict], risk: Decimal, *, table: np.ndarray | None = None, intents: list | None = None) -> dict:
    """Run the account on the context's window at `risk` per trade with the 15% halt on."""
    table = day_table(models) if table is None else table
    intents = account_intents(context, models, table) if intents is None else intents
    fold = context.folds[0]
    config = replace(context.config, risk_fraction=Decimal(str(risk)), max_drawdown=ACCOUNT_HALT)
    result = simulate(context.execution_tapes[0], intents, config, engine=context.engine)
    metrics = fold_metrics_from_result("account", result, eligible_months(None, fold.test_start, fold.test_end), floors={})
    returns = metrics.eligible_returns
    by_hash = Counter(trade.strategy_id for trade in result.trades)
    names = {model["candidate_hash"]: model["slice"] for model in models}
    summary = {
        "window_start": fold.test_start.isoformat(),
        "window_end": fold.test_end.isoformat(),
        "risk_per_trade": float(config.risk_fraction),
        "monthly": metrics.geometric_monthly,
        "total_return": float(result.final_equity / config.starting_equity - 1),
        "max_drawdown": metrics.max_drawdown,
        "months": len(returns),
        "positive_months": sum(1 for value in returns if value is not None and value > 0),
        "worst_month": min((value for value in returns if value is not None), default=None),
        "closed_trades": len(result.trades),
        "trades_by_year": metrics.raw["trades_by_year"],
        "trades_by_slice": {names.get(key, key): count for key, count in sorted(by_hash.items(), key=lambda item: names.get(item[0], item[0]))},
        "stopped_at_halt": bool(any(item.reason == "RISK_LIMIT" for item in result.rejections) or any(trade.exit_reason == "liquidation" for trade in result.trades)),
        "final_equity": str(result.final_equity),
        "financing": metrics.raw["financing"],
    }
    if context.m1 is not None:
        summary["m1_unresolved"] = verify_stops(result.trades, *context.m1).unresolved
    return summary


def size_risk(context: DiscoveryContext, models: list[dict], *, target: float = TARGET_DRAWDOWN, step: Decimal = RISK_STEP, cap: Decimal = RISK_CAP) -> dict:
    """Largest risk per trade, in whole steps up to the cap, whose worst fall on this window is at most `target`."""
    table = day_table(models)
    intents = account_intents(context, models, table)
    tried: dict[int, float] = {}

    def fall(steps: int) -> float:
        if steps not in tried:
            tried[steps] = simulate_account(context, models, step * steps, table=table, intents=intents)["max_drawdown"]
        return tried[steps]

    top = int(cap / step)
    if not intents:
        chosen = 0
    elif fall(top) <= target:
        chosen = top
    elif fall(1) > target:
        chosen = 1  # even the smallest step falls further than the target; reported as it is
    else:
        low, high = 1, top  # fall(low) <= target < fall(high)
        while high - low > 1:
            middle = (low + high) // 2
            if fall(middle) <= target:
                low = middle
            else:
                high = middle
        chosen = low
    return {
        "steps": chosen,
        "risk_per_trade": float(step * chosen),
        "worst_fall_at_that_risk": tried.get(chosen),
        "target_drawdown": target,
        "halt": float(ACCOUNT_HALT),
        "cap": float(cap),
        "simulations": len(tried),
    }
