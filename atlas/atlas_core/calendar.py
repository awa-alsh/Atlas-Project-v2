"""Calendar eligibility. One restriction at a time unless the frozen budget allows combinations.

Month, weekday and hour use the UTC timestamp of the entry decision.
Sessions use IANA local hours. Open trades are not flattened when the calendar window ends;
the compiler simply stops emitting new entries.
"""

from __future__ import annotations

from dataclasses import dataclass

from atlas.atlas_core.timealign import ensure_utc, zone


SESSIONS = {
    "sydney": ("Australia/Sydney", 7, 16),
    "tokyo": ("Asia/Tokyo", 9, 18),
    "london": ("Europe/London", 7, 16),
    "new_york": ("America/New_York", 8, 17),
}


@dataclass(frozen=True)
class CalendarEligibility:
    month: int | None = None
    weekday: int | None = None
    hour: int | None = None
    session: str | None = None

    def restriction_count(self) -> int:
        return sum(value is not None for value in (self.month, self.weekday, self.hour, self.session))

    def validate(self, allow_combinations: bool = False) -> None:
        count = self.restriction_count()
        if count > 1 and not allow_combinations:
            raise ValueError("calendar combinations are disabled until a predeclared search budget allows them")
        if self.month is not None and not 1 <= self.month <= 12:
            raise ValueError("month must be in 1..12")
        if self.weekday is not None and not 0 <= self.weekday <= 6:
            raise ValueError("weekday must be in 0..6 (Monday=0, UTC)")
        if self.hour is not None and not 0 <= self.hour <= 23:
            raise ValueError("hour must be in 0..23 UTC")
        if self.session is not None and self.session not in SESSIONS:
            raise ValueError(f"unknown session {self.session}")

    def allows(self, decision_time) -> bool:
        instant = ensure_utc(decision_time)
        if self.month is not None and instant.month != self.month:
            return False
        if self.weekday is not None and instant.weekday() != self.weekday:
            return False
        if self.hour is not None and instant.hour != self.hour:
            return False
        if self.session is not None and not in_session(instant, self.session):
            return False
        return True

    def as_dict(self) -> dict:
        return {
            "month": self.month,
            "weekday": self.weekday,
            "hour": self.hour,
            "session": self.session,
        }


def in_session(decision_time, session: str) -> bool:
    tz_name, start_hour, end_hour = SESSIONS[session]
    local = ensure_utc(decision_time).astimezone(zone(tz_name))
    return start_hour <= local.hour < end_hour
