"""Instrument universe. V1.2 sets M5 as the minimum strategy timeframe."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

EXECUTION_INSTRUMENT = "EUR_USD"
RESEARCH_INSTRUMENTS = ("EUR_USD", "GBP_USD", "EUR_GBP")
# OANDA names the daily candle "D". V1.2 calls that timeframe D1.
RESEARCH_TIMEFRAMES = ("M5", "M15", "M30", "H1", "H4", "D")
ACQUISITION_TIMEFRAMES = ("M5", "M15", "M30", "H1", "H4", "D", "W")
STOP_VERIFICATION_TIMEFRAME = "M1"
GRANULARITIES = ("M5", "M15", "M30", "H1", "H4", "D", "W", "M1")

# H4 and coarser day-aligned bars follow the New York daily boundary.
# Intraday minute and H1 bars use fixed UTC durations.
DAY_ALIGNED = {"H2", "H3", "H4", "H6", "H8", "H12", "D", "W"}

GRANULARITY_TIMEDELTA = {
    "M1": timedelta(minutes=1),
    "M5": timedelta(minutes=5),
    "M15": timedelta(minutes=15),
    "M30": timedelta(minutes=30),
    "H1": timedelta(hours=1),
    "H4": timedelta(hours=4),
    "D": timedelta(days=1),
    "W": timedelta(days=7),
}

# Provisional until an account instrument payload confirms pipLocation.
# EUR/USD, GBP/USD and EUR/GBP are quoted to 0.0001 pip / 1e-5 display.
PROVISIONAL_METADATA = {
    "EUR_USD": {
        "pip_size": Decimal("0.0001"),
        "display_precision": 5,
        "quote_currency": "USD",
        "executable": True,
        "metadata_source": "provisional_v1_1",
    },
    "GBP_USD": {
        "pip_size": Decimal("0.0001"),
        "display_precision": 5,
        "quote_currency": "USD",
        "executable": False,
        "metadata_source": "provisional_v1_1",
    },
    "EUR_GBP": {
        "pip_size": Decimal("0.0001"),
        "display_precision": 5,
        "quote_currency": "GBP",
        "executable": False,
        "metadata_source": "provisional_v1_1",
    },
}


class TimeframeError(ValueError):
    pass


def assert_research_timeframe(timeframe: str) -> str:
    """Reject M1 and anything else that is not a V1.2 research timeframe."""
    normalized = "D" if timeframe in {"D", "D1"} else timeframe
    if normalized == "M1" or normalized not in RESEARCH_TIMEFRAMES:
        raise TimeframeError(
            "M5 is the minimum strategy timeframe. M1 is only for EUR_USD stop-loss verification."
        )
    return normalized


def acquisition_pairs(include_eurusd_m1: bool = False) -> list[tuple[str, str]]:
    """M5 and higher for every research instrument. M1 only for EUR_USD, and only when requested."""
    pairs = [(instrument, granularity) for instrument in RESEARCH_INSTRUMENTS for granularity in ACQUISITION_TIMEFRAMES]
    if include_eurusd_m1:
        pairs.append((EXECUTION_INSTRUMENT, STOP_VERIFICATION_TIMEFRAME))
    return pairs


def assert_known_instrument(name: str) -> None:
    if name not in PROVISIONAL_METADATA:
        raise ValueError(f"instrument {name} is outside the V1.1 universe")


def assert_simulated_instrument(instrument: str) -> str:
    """Pairs the simulator may be run on (spec V1.5.8): those whose profit is already in US dollars.

    EUR_USD and GBP_USD. EUR_GBP profit is in pounds; until its conversion at
    GBP_USD is built into the simulator and tested it is refused, not approximated.
    This is about simulation. Which pair may be sent to a broker is `quote_conversion_to_usd`.
    """
    assert_known_instrument(instrument)
    quote = PROVISIONAL_METADATA[instrument]["quote_currency"]
    if quote != "USD":
        raise ValueError(f"{instrument} profit is in {quote}; its conversion to US dollars is not built, so it is not simulated")
    return instrument


def quote_conversion_to_usd(instrument: str) -> Decimal:
    """Account currency is USD. Non-USD quotes are not sized or executed."""
    meta = PROVISIONAL_METADATA[instrument]
    if meta["quote_currency"] != "USD":
        raise ValueError(
            f"{instrument} quotes {meta['quote_currency']}; Atlas does not invent a conversion "
            "or an auxiliary position"
        )
    if not meta["executable"]:
        raise ValueError(f"{instrument} is a research input, not an execution instrument")
    return Decimal("1")
