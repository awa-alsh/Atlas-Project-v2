"""Shared strategy and order-intent contract.

Engines export intents. Only the shared simulator computes P&L.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from atlas.atlas_core.calendar import CalendarEligibility


@dataclass(frozen=True)
class OrderIntent:
    decision_time: datetime
    instrument: str
    direction: int
    stop_distance: Decimal | None
    target_distance: Decimal | None
    max_holding: timedelta | None
    strategy_id: str
    model_id: str
    timeframe: str
    confidence: Decimal | None = None
    expected_net_return: Decimal | None = None

    def __post_init__(self) -> None:
        if self.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or +1")


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    version: str
    timeframe: str
    feature_schema: dict
    calendar: CalendarEligibility
    family: str
    params: dict
    required_instruments: tuple[str, ...]
    freshness_seconds: int
    engine: str
