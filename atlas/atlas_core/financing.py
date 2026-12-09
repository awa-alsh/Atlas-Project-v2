"""Financing schedule (ATLAS_MASTER_SPEC.md V2.0.4).

The annual rate charged to a long and to a short position at each weekday
17:00 New York rollover, by New York date. It is built outside this package by
`scripts/rebuild_financing.py` from OANDA's stated method and published
central-bank overnight rates, and read here as a table. Nothing here downloads
anything.

A rate is held as a whole number of millionths a year, so a charge is exact
integer arithmetic like every other amount in the simulator. The schedule
holds charges only. A credit in the file is refused: whether OANDA paid
credits in the research years cannot be checked, so the cost rule has none.

When no schedule is attached to a tape, the simulator charges the two constant
rates of `SimConfig`. That form is for hand-calculated fixtures. Discovery and
validation contexts built from a snapshot always carry the schedule.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path

import numpy as np

# An annual rate as millionths: 2.6243% a year is 26,243.
RATE_SCALE = 1_000_000
# One day's charge is units x price x rate / RATE_DEN.
RATE_DEN = RATE_SCALE * 365
_EPOCH = date(1970, 1, 1)
_PERCENT_TO_MILLIONTHS = Decimal(10_000)


class FinancingError(ValueError):
    """The schedule is missing, malformed, or does not cover a date it is asked for."""


def annual_rate_millionths(annual) -> int:
    """A constant annual rate (0.06 is 6% a year) as millionths. Refuses a rate that is not exact or is negative."""
    scaled = Decimal(str(annual)) * RATE_SCALE
    if scaled != scaled.to_integral_value() or scaled < 0:
        raise FinancingError(f"financing rate {annual} is not a non-negative multiple of one millionth")
    return int(scaled)


def day_number(day: date) -> int:
    return (day - _EPOCH).days


@dataclass(frozen=True)
class FinancingSchedule:
    """Charges by New York date. `days` is ascending with no gap; the rate arrays are millionths a year, never negative."""

    days: np.ndarray
    long_rates: dict
    short_rates: dict
    identity: str
    source: str

    @property
    def first_day(self) -> date:
        return _EPOCH + timedelta(days=int(self.days[0]))

    @property
    def last_day(self) -> date:
        return _EPOCH + timedelta(days=int(self.days[-1]))

    @classmethod
    def load(cls, path: Path, *, through: date | None, identity_through: date) -> "FinancingSchedule":
        """Read the schedule file up to `through` (inclusive); later rows are not parsed.

        `identity` is a hash of the rows up to `identity_through`, the end of the
        discovery years. It is the same whether or not later rows are loaded, so a
        discovery run and its validation run carry one cost-model identity, and
        adding new dates to the file does not change it.
        """
        path = Path(path)
        if not path.exists():
            raise FinancingError(f"financing schedule not found at {path}; build it with scripts/rebuild_financing.py")
        days: list[int] = []
        columns: dict[str, list[int]] = {}
        digest = hashlib.sha256()
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            names = reader.fieldnames or []
            pairs = sorted(name[: -len("_long")] for name in names if name.endswith("_long") and f"{name[: -len('_long')]}_short" in names)
            if "date_new_york" not in names or not pairs:
                raise FinancingError(f"{path} is not a financing schedule: it needs date_new_york and <PAIR>_long / <PAIR>_short columns")
            for pair in pairs:
                columns[f"{pair}_long"] = []
                columns[f"{pair}_short"] = []
            for row in reader:
                try:
                    day = date.fromisoformat(row["date_new_york"])
                except ValueError as exc:
                    raise FinancingError(f"bad date in {path}: {row['date_new_york']!r}") from exc
                if through is not None and day > through:
                    break
                number = day_number(day)
                if days and number != days[-1] + 1:
                    raise FinancingError(f"{path} skips from {_EPOCH + timedelta(days=days[-1])} to {day}; a schedule has every calendar day")
                days.append(number)
                for name, values in columns.items():
                    values.append(_charge(row[name], name, day))
                if day <= identity_through:
                    digest.update(("|".join([day.isoformat(), *(f"{name}={columns[name][-1]}" for name in sorted(columns))]) + "\n").encode("utf-8"))
        if not days:
            raise FinancingError(f"{path} holds no row up to {through}")
        long_rates = {pair: np.asarray(columns[f"{pair}_long"], dtype=np.int64) for pair in pairs}
        short_rates = {pair: np.asarray(columns[f"{pair}_short"], dtype=np.int64) for pair in pairs}
        return cls(np.asarray(days, dtype=np.int64), long_rates, short_rates, digest.hexdigest(), str(path))

    def rates_at(self, roll_days, instrument: str) -> tuple[np.ndarray, np.ndarray]:
        """Long and short charge, in millionths a year, for rollovers on the given New York dates (day numbers).

        A date after the last loaded row uses the last row: a discovery tape
        ends in 2023 and its rollover list runs a few days past it. A date
        before the first row is an error.
        """
        if instrument not in self.long_rates:
            raise FinancingError(f"the financing schedule has no rates for {instrument}")
        wanted = np.asarray(roll_days, dtype=np.int64)
        if wanted.size and int(wanted.min()) < int(self.days[0]):
            raise FinancingError(f"the financing schedule starts on {self.first_day}; a rollover before that was asked for")
        index = np.minimum(np.searchsorted(self.days, wanted, side="right") - 1, len(self.days) - 1)
        return self.long_rates[instrument][index].copy(), self.short_rates[instrument][index].copy()


def _charge(text: str, name: str, day: date) -> int:
    """A file rate in percent a year (negative is a charge) as a charge in millionths a year."""
    try:
        rate = Decimal(str(text))
    except InvalidOperation as exc:
        raise FinancingError(f"bad rate for {name} on {day}: {text!r}") from exc
    if not rate.is_finite():
        raise FinancingError(f"bad rate for {name} on {day}: {text!r}")
    if rate > 0:
        raise FinancingError(f"{name} on {day} is a credit ({text}); the cost rule has charges only")
    # A rate finer than a millionth is rounded up, against the trade.
    return int((-rate * _PERCENT_TO_MILLIONTHS).to_integral_value(rounding=ROUND_CEILING))
