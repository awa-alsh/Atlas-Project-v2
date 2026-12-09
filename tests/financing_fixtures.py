"""Small financing schedules for tests (spec V2.0.4). Nothing here reads the project's own schedule."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from atlas.atlas_core.financing import FinancingSchedule

DISCOVERY_LAST_DAY = date(2023, 12, 31)


def write_schedule(path: Path, first: date, last: date, rates=None, pairs=("EUR_USD",)) -> Path:
    """A schedule file with every calendar day from `first` to `last`.

    `rates(day)` returns the long and the short rate in percent a year, as text
    or numbers, negative for a charge. Without it every day is -2.5000 long and
    -1.0000 short.
    """
    rates = rates or (lambda day: ("-2.5000", "-1.0000"))
    lines = ["date_new_york," + ",".join(f"{pair}_long,{pair}_short" for pair in pairs)]
    day = first
    while day <= last:
        long_rate, short_rate = rates(day)
        lines.append(day.isoformat() + "," + ",".join(f"{long_rate},{short_rate}" for _ in pairs))
        day += timedelta(days=1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_schedule(path: Path, through: date | None = None) -> FinancingSchedule:
    return FinancingSchedule.load(path, through=through, identity_through=DISCOVERY_LAST_DAY)


def make_schedule(folder: Path, first: date, last: date, rates=None, name: str = "financing_schedule.csv") -> FinancingSchedule:
    return load_schedule(write_schedule(Path(folder) / name, first, last, rates))
