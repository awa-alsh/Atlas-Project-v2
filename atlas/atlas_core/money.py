"""Exact FX money at a fixed 1e-8 tick.

Prices and USD amounts use the same scale: one tick is 1e-8 of a price unit,
and one USD tick is 1e-8 dollar. For a USD-quoted pair, units * price_ticks
is the P&L in USD ticks. Values that are not exact multiples of the scale are
rejected instead of rounded.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING

PRICE_SCALE = 10**8
MONEY_SCALE = 10**8
FRAC_SCALE = 1_000_000


def to_decimal(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def decimal_to_ticks(value, scale: int = PRICE_SCALE) -> int:
    amount = to_decimal(value)
    scaled = amount * Decimal(scale)
    if scaled != scaled.to_integral_value():
        raise ValueError(f"{amount} is not an exact multiple of 1/{scale}")
    return int(scaled)


def ticks_to_decimal(ticks: int, scale: int = MONEY_SCALE) -> Decimal:
    return Decimal(int(ticks)) / Decimal(scale)


def fraction_micros(value) -> int:
    amount = to_decimal(value)
    scaled = amount * Decimal(FRAC_SCALE)
    if scaled != scaled.to_integral_value():
        raise ValueError(f"fraction {amount} is not an exact multiple of 1/{FRAC_SCALE}")
    if scaled < 0:
        raise ValueError("fraction must be non-negative")
    return int(scaled)


def ratio(value) -> tuple[int, int]:
    num, den = to_decimal(value).as_integer_ratio()
    if den <= 0 or num < 0:
        raise ValueError("cost multiplier must be non-negative")
    return int(num), int(den)


def annual_rate_ratio(annual) -> tuple[int, int]:
    """Return numerator and denominator of annual/365."""
    num, den = to_decimal(annual).as_integer_ratio()
    return int(num), int(den) * 365


def ceil_div(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator <= 0:
        return 0
    return (numerator + denominator - 1) // denominator


def financing_ticks(
    units: int,
    entry_price_ticks: int,
    rate_num: int,
    rate_den: int,
    multiplier: int,
    cost_num: int,
    cost_den: int,
) -> int:
    """Ceiling of units * price * (rate_num/rate_den) * event multiplier * cost multiplier."""
    if units <= 0 or multiplier <= 0:
        return 0
    numerator = units * entry_price_ticks * rate_num * multiplier * cost_num
    denominator = rate_den * cost_den
    return ceil_div(numerator, denominator)


def financing_ticks_decimal_check(
    units: int,
    entry_price_ticks: int,
    annual,
    multiplier: int,
) -> int:
    amount = Decimal(units * entry_price_ticks) * to_decimal(annual) * Decimal(multiplier)
    amount = amount / Decimal(365)
    return int(amount.to_integral_value(rounding=ROUND_CEILING))
