"""UTC storage, New York alignment, sessions, and FX rollover instants."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from atlas.atlas_core.instruments import GRANULARITY_TIMEDELTA, DAY_ALIGNED

UTC = timezone.utc
DEFAULT_ALIGNMENT_TZ = "America/New_York"
DEFAULT_DAILY_HOUR = 17
DEFAULT_WEEKLY_ALIGNMENT = "Friday"

_WEEKDAYS = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}


def zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except Exception as exc:  # pragma: no cover - depends on OS tzdata
        raise RuntimeError(
            f"timezone {name} is unavailable; install the tzdata package"
        ) from exc


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware UTC")
    return value.astimezone(UTC)


def parse_oanda_time(text: str) -> datetime:
    """Parse OANDA RFC3339 timestamps, including nanosecond fractions."""
    raw = text.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if "." in raw:
        head, tail = raw.split(".", 1)
        frac = []
        rest = []
        for i, ch in enumerate(tail):
            if ch.isdigit() and not rest:
                frac.append(ch)
            else:
                rest.append(tail[i:])
                break
        frac_txt = "".join(frac)[:6].ljust(6, "0")
        raw = head + "." + frac_txt + (rest[0] if rest else "+00:00")
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def format_oanda_time(value: datetime) -> str:
    return ensure_utc(value).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")


def add_local_hours(instant: datetime, hours: int, tz_name: str) -> datetime:
    tz = zone(tz_name)
    local = ensure_utc(instant).astimezone(tz)
    return (local + timedelta(hours=hours)).astimezone(UTC)


def next_daily_close(open_time: datetime, hour: int = DEFAULT_DAILY_HOUR, tz_name: str = DEFAULT_ALIGNMENT_TZ) -> datetime:
    tz = zone(tz_name)
    local = ensure_utc(open_time).astimezone(tz)
    nxt = datetime.combine(local.date() + timedelta(days=1), time(hour, 0), tzinfo=tz)
    return nxt.astimezone(UTC)


def next_weekly_close(
    open_time: datetime,
    weekly_alignment: str = DEFAULT_WEEKLY_ALIGNMENT,
    hour: int = DEFAULT_DAILY_HOUR,
    tz_name: str = DEFAULT_ALIGNMENT_TZ,
) -> datetime:
    target = _WEEKDAYS[weekly_alignment]
    tz = zone(tz_name)
    local = ensure_utc(open_time).astimezone(tz)
    day = local.date() + timedelta(days=1)
    while day.weekday() != target:
        day += timedelta(days=1)
    return datetime.combine(day, time(hour, 0), tzinfo=tz).astimezone(UTC)


def candle_close_time(
    open_time: datetime,
    granularity: str,
    *,
    daily_hour: int = DEFAULT_DAILY_HOUR,
    tz_name: str = DEFAULT_ALIGNMENT_TZ,
    weekly_alignment: str = DEFAULT_WEEKLY_ALIGNMENT,
) -> datetime:
    if granularity in DAY_ALIGNED and granularity != "W":
        if granularity == "D":
            return next_daily_close(open_time, daily_hour, tz_name)
        hours = int(GRANULARITY_TIMEDELTA[granularity].total_seconds() // 3600)
        return add_local_hours(open_time, hours, tz_name)
    if granularity == "W":
        return next_weekly_close(open_time, weekly_alignment, daily_hour, tz_name)
    delta = GRANULARITY_TIMEDELTA.get(granularity)
    if delta is None:
        raise ValueError(f"unsupported granularity {granularity}")
    return ensure_utc(open_time) + delta


def fx_market_open(instant: datetime) -> bool:
    """Spot FX week: Sunday 17:00 New York through Friday 17:00 New York."""
    local = ensure_utc(instant).astimezone(zone(DEFAULT_ALIGNMENT_TZ))
    wd = local.weekday()
    minutes = local.hour * 60 + local.minute
    close_min = DEFAULT_DAILY_HOUR * 60
    if wd == 4 and minutes >= close_min:
        return False
    if wd == 5:
        return False
    if wd == 6 and minutes < close_min:
        return False
    return True


def iter_rollovers(start: datetime, end: datetime, hour: int = DEFAULT_DAILY_HOUR):
    """Weekday 17:00 New York financing instants. Wednesday uses the 3x weekend factor.

    A position open across the instant is charged. Saturday and Sunday are not
    separate charges. This is a documented proxy, not an OANDA financing file.
    """
    tz = zone(DEFAULT_ALIGNMENT_TZ)
    start_utc = ensure_utc(start)
    end_utc = ensure_utc(end)
    day = start_utc.astimezone(tz).date() - timedelta(days=1)
    last = end_utc.astimezone(tz).date() + timedelta(days=1)
    while day <= last:
        if day.weekday() < 5:
            local = datetime.combine(day, time(hour, 0), tzinfo=tz)
            instant = local.astimezone(UTC)
            if start_utc < instant <= end_utc + timedelta(days=2):
                yield instant, (3 if day.weekday() == 2 else 1)
        day += timedelta(days=1)


def ns(value: datetime) -> int:
    utc = ensure_utc(value)
    delta = utc - datetime(1970, 1, 1, tzinfo=UTC)
    return delta.days * 86_400 * 1_000_000_000 + delta.seconds * 1_000_000_000 + delta.microseconds * 1_000


def from_ns(value: int) -> datetime:
    seconds, rem = divmod(int(value), 1_000_000_000)
    microseconds = rem // 1_000
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds, microseconds=microseconds)
