"""Discovery evaluation policy shared by the local and the ML engine.

Both engines simulate with this configuration, on this tape and with this
financing schedule, so their discovery scores are produced under one cost
model and can be compared.
"""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from atlas.atlas_core.financing import FinancingError, FinancingSchedule
from atlas.atlas_core.simulator import SimConfig
from atlas.atlas_core.splits import DISCOVERY_END
from atlas.hashing import content_hash

# The cost model of discovery: quoted bid/ask spread, 0.1 pip adverse slippage on
# each fill, financing from the schedule of spec V2.0.4, 0.25% risk per trade
# from 10,000 USD.
#
# max_drawdown=1 switches the 8% entry halt off (only ruin stops entries). The
# whole path is simulated and its drawdown is recorded; the 8% limit is applied
# as a qualification gate in `assess_folds`. A halted book would report the
# moment it was frozen as if that were its edge.
#
# The two constant financing rates of this config are the proxy of V1.1 to V1.5.
# They are charged only on a tape that carries no schedule, which is how
# hand-calculated fixtures are built. A context loaded from a snapshot always
# carries the schedule.
DISCOVERY_CONFIG = SimConfig(max_drawdown=Decimal("1"))
ENTRY_POLICY = "full_path"
# Orders of every research timeframe are filled and managed on this tape. It is
# the finest tape V1.2 allows for execution; M1 is for stop verification only.
EXECUTION_TIMEFRAME = "M5"
# Built by scripts/rebuild_financing.py. The package only reads it.
FINANCING_SCHEDULE_PATH = Path(__file__).resolve().parents[2] / "data" / "financing" / "rebuilt" / "financing_schedule.csv"
# Hash of the schedule's rows from 3 January 2009 to 31 December 2023 (fee 1.00% and margin 0.75% a side, no
# credits), as approved by the owner on 9 December 2026. The project's own schedule is refused when it does
# not match: a different table is a different cost rule and needs a spec version.
FINANCING_SCHEDULE_ID = "dc2532fe88e0fd2ddad05c3d5fcaf31f3460cff07d533efb897c80ed467320ea"


@lru_cache(maxsize=4)
def _schedule(path: str, through_discovery: bool) -> FinancingSchedule:
    return FinancingSchedule.load(Path(path), through=DISCOVERY_END.date() if through_discovery else None, identity_through=DISCOVERY_END.date())


def _own_schedule(through_discovery: bool) -> FinancingSchedule:
    schedule = _schedule(str(FINANCING_SCHEDULE_PATH), through_discovery)
    if schedule.identity != FINANCING_SCHEDULE_ID:
        raise FinancingError(
            f"the financing schedule at {FINANCING_SCHEDULE_PATH} is not the one the spec pins "
            f"(found {schedule.identity[:16]}, expected {FINANCING_SCHEDULE_ID[:16]}); research will not run on it"
        )
    return schedule


def discovery_financing(path: Path | None = None) -> FinancingSchedule:
    """The financing schedule for discovery: rows up to 31 December 2023. Later rows are not parsed.

    Without a path it is the project's own schedule, checked against the pinned hash.
    """
    return _own_schedule(True) if path is None else _schedule(str(path), True)


def validation_financing(path: Path | None = None) -> FinancingSchedule:
    """The same schedule with its later rows, for the validation process only. Same identity as discovery's."""
    return _own_schedule(False) if path is None else _schedule(str(path), False)


def cost_model_id(config: SimConfig = DISCOVERY_CONFIG, financing: FinancingSchedule | None = None) -> str:
    """Identity of everything that changes what a trade costs or how it is sized.

    With a financing schedule the identity carries the schedule's hash and not
    the config's two constant rates, which are then not charged. Without one it
    is the identity results had under the constant rates, unchanged.
    """
    payload = {
        "execution_tape": f"EUR_USD:{EXECUTION_TIMEFRAME}:bid_ask",
        "starting_equity": str(config.starting_equity),
        "risk_fraction": str(config.risk_fraction),
        "entry_halt_drawdown": str(config.max_drawdown),
        "slippage_pips": str(config.slippage_pips),
        "adverse_cost_pips": None if config.adverse_cost_pips is None else str(config.adverse_cost_pips),
        "fee_per_unit_side": str(config.fee_per_unit_side),
        "financing_long_annual": str(config.financing_long_annual),
        "financing_short_annual": str(config.financing_short_annual),
        "margin_rate": str(config.margin_rate),
        "max_margin_fraction": str(config.max_margin_fraction),
        "pip_size": str(config.pip_size),
        "latency_seconds": config.latency.total_seconds(),
        "cost_multiplier": str(config.cost_multiplier),
        "min_units": config.min_units,
        "liquidation_policy": config.liquidation_policy,
    }
    if financing is not None:
        del payload["financing_long_annual"], payload["financing_short_annual"]
        payload["financing_schedule"] = financing.identity
    return content_hash(payload)[:16]
