"""Frozen selector. One candidate, conservative rank, then drawdown, then id.

Conflicting simultaneous intents abstain. No eligible model returns NO_QUALIFIED_MODEL.
The portfolio is the chronological backtest of the selected intents, not a sum of
standalone specialist returns.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.version import NO_QUALIFIED_MODEL
from atlas.execution import simulate


@dataclass(frozen=True)
class Selection:
    status: str
    strategy_id: str | None
    rank: float | None
    max_drawdown: float | None


def select_candidate(rows: list[dict]) -> Selection:
    eligible = [row for row in rows if row.get("qualified") and row.get("selection_score") is not None]
    if not eligible:
        return Selection(NO_QUALIFIED_MODEL, None, None, None)
    eligible.sort(key=lambda row: (-float(row["selection_score"]), float(row["max_drawdown"]), str(row["strategy_id"])))
    best = eligible[0]
    return Selection("SELECTED", best["strategy_id"], float(best["selection_score"]), float(best["max_drawdown"]))


def resolve_conflicts(intents: list[OrderIntent]) -> list[OrderIntent]:
    grouped = defaultdict(list)
    for intent in intents:
        grouped[intent.decision_time].append(intent)
    resolved = []
    for decision, group in sorted(grouped.items(), key=lambda item: item[0]):
        active = [item for item in group if item.direction != 0]
        directions = {item.direction for item in active}
        if len(active) > 1 and len(directions) > 1:
            sample = active[0]
            resolved.append(
                OrderIntent(
                    decision,
                    sample.instrument,
                    0,
                    None,
                    None,
                    sample.max_holding,
                    "conflict",
                    sample.model_id,
                    sample.timeframe,
                )
            )
            continue
        resolved.extend(sorted(group, key=lambda item: item.strategy_id))
    return resolved


def portfolio_backtest(candles, intents, config):
    return simulate(candles, resolve_conflicts(list(intents)), config)
