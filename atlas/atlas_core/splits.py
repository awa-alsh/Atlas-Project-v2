"""Discovery, validation and holdout boundaries, plus walk-forward folds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

UTC = timezone.utc

DISCOVERY_END = datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC)
VALIDATION_START = datetime(2024, 1, 1, tzinfo=UTC)
VALIDATION_END = datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC)
HOLDOUT_START = datetime(2025, 1, 1, tzinfo=UTC)


class LeakageError(RuntimeError):
    pass


class HoldoutLocked(RuntimeError):
    pass


@dataclass(frozen=True)
class Fold:
    fold_id: str
    train_end: datetime
    test_start: datetime
    test_end: datetime

    @property
    def applicable_label(self) -> str:
        return self.fold_id


DEFAULT_FOLDS = (
    Fold("f2017_2018", datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2017, 1, 1, tzinfo=UTC), datetime(2018, 12, 31, 23, 59, 59, tzinfo=UTC)),
    Fold("f2019_2020", datetime(2018, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2019, 1, 1, tzinfo=UTC), datetime(2020, 12, 31, 23, 59, 59, tzinfo=UTC)),
    Fold("f2021_2023", datetime(2020, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2021, 1, 1, tzinfo=UTC), datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC)),
)


def assert_discovery_timestamp(value: datetime) -> None:
    if value.tzinfo is None:
        raise LeakageError("naive timestamps are rejected")
    if value.astimezone(UTC) >= VALIDATION_START:
        raise LeakageError("discovery process cannot receive 2024+ timestamps")


def assert_discovery_frame(frame) -> None:
    if frame is None or len(frame) == 0:
        return
    column = "close_time" if "close_time" in frame.columns else "decision_time"
    if column not in frame.columns:
        raise LeakageError("frame has no close_time or decision_time column")
    latest = frame[column].max()
    if hasattr(latest, "to_pydatetime"):
        latest = latest.to_pydatetime()
    assert_discovery_timestamp(latest)


def label_crosses(decision: datetime, label_end: datetime, boundary: datetime) -> bool:
    return decision < boundary <= label_end


def purge_mask(decision_times, label_ends, train_end: datetime, horizon_end_cap: datetime | None = None):
    """Training rows whose outcome window crosses the fold end are removed.

    horizon_end_cap defaults to train_end. An embargo of the maximum outcome
    horizon is expressed by the caller passing label_end = decision + horizon,
    so a label that finishes after train_end is already purged.
    """
    cap = horizon_end_cap or train_end
    keep = []
    for decision, label_end in zip(decision_times, label_ends):
        ok = decision <= train_end and label_end <= train_end and label_end <= cap
        ok = ok and not label_crosses(decision, label_end, VALIDATION_START)
        ok = ok and not label_crosses(decision, label_end, HOLDOUT_START)
        keep.append(ok)
    return keep


def applicable_folds(coverage_start: datetime, coverage_end: datetime, folds=DEFAULT_FOLDS) -> list[Fold]:
    chosen = []
    for fold in folds:
        if coverage_end < fold.test_start or coverage_start > fold.test_end:
            continue
        if coverage_start > fold.train_end:
            continue
        chosen.append(fold)
    return chosen


_FORBIDDEN_PARTS = {"validation", "holdout"}


def assert_discovery_path(path) -> None:
    from pathlib import Path

    parts = Path(path).parts
    for part in parts:
        lower = part.lower()
        if lower in _FORBIDDEN_PARTS:
            raise LeakageError(f"discovery path refuses {part}")
        if part in {"2024", "2025", "2026", "2027", "2028", "2029", "2030"}:
            raise LeakageError(f"discovery path refuses partition {part}")
        if lower.startswith("2024") or lower.startswith("2025"):
            raise LeakageError(f"discovery path refuses {part}")
