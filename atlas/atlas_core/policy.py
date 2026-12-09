"""Discovery evaluation policy shared by the local and the ML engine.

Both engines simulate with this configuration and on this tape, so their
discovery scores are produced under one cost model and can be compared.
"""

from __future__ import annotations

from decimal import Decimal

from atlas.atlas_core.simulator import SimConfig
from atlas.hashing import content_hash

# The cost model of discovery: quoted bid/ask spread, 0.1 pip adverse slippage on
# each fill, the financing proxy, 0.25% risk per trade from 10,000 USD.
#
# max_drawdown=1 switches the 8% entry halt off (only ruin stops entries). The
# whole path is simulated and its drawdown is recorded; the 8% limit is applied
# as a qualification gate in `assess_folds`. A halted book would report the
# moment it was frozen as if that were its edge.
DISCOVERY_CONFIG = SimConfig(max_drawdown=Decimal("1"))
ENTRY_POLICY = "full_path"
# Orders of every research timeframe are filled and managed on this tape. It is
# the finest tape V1.2 allows for execution; M1 is for stop verification only.
EXECUTION_TIMEFRAME = "M5"


def cost_model_id(config: SimConfig = DISCOVERY_CONFIG) -> str:
    """Identity of everything that changes what a trade costs or how it is sized."""
    return content_hash(
        {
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
    )[:16]
