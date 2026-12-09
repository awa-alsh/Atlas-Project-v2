"""Future deployment surface. No order placement is implemented."""

from __future__ import annotations

from typing import Protocol


class CompletedCandlePoller(Protocol):
    def poll(self, instrument: str, granularity: str, since: str) -> list[dict]:
        """Return candles that are already complete. Deduplicate by open time."""


class DecisionDeduper(Protocol):
    def seen(self, strategy_id: str, decision_time: str) -> bool:
        ...


class RiskController(Protocol):
    def allow_entry(self, account_state: dict, intent: dict) -> bool:
        ...


def place_order(*_args, **_kwargs):
    raise NotImplementedError("live order placement is not implemented")


def submit_market_order(*_args, **_kwargs):
    raise NotImplementedError("live order placement is not implemented")
