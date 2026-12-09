"""Candle validation. Suspect rows are quarantined, never repaired."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd

from atlas.atlas_core.timealign import UTC, candle_close_time, ensure_utc, fx_market_open, parse_oanda_time

PRICE_FIELDS = ("o", "h", "l", "c")


def parse_candle_page(payload: dict, *, source: str = "oanda_v20", daily_alignment: int = 17, alignment_timezone: str = "America/New_York", weekly_alignment: str = "Friday") -> pd.DataFrame:
    instrument = payload["instrument"]
    granularity = payload["granularity"]
    rows = []
    for candle in payload["candles"]:
        opened = parse_oanda_time(candle["time"])
        row = {
            "instrument": instrument,
            "granularity": granularity,
            "open_time_utc": opened,
            "close_time_utc": candle_close_time(
                opened,
                granularity,
                daily_hour=daily_alignment,
                tz_name=alignment_timezone,
                weekly_alignment=weekly_alignment,
            ),
            "complete": bool(candle.get("complete", False)),
            "volume": candle.get("volume", 0),
            "source": source,
            "daily_alignment": daily_alignment,
            "alignment_timezone": alignment_timezone,
            "weekly_alignment": weekly_alignment,
        }
        for side, key in (("bid", "bid"), ("ask", "ask"), ("mid", "mid")):
            block = candle.get(key) or {}
            for field in PRICE_FIELDS:
                row[f"{side}_{field}"] = None if field not in block else str(block[field])
        rows.append(row)
    return pd.DataFrame(rows)


def _decimal(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value)
    if text in {"", "None", "nan"}:
        return None
    return Decimal(text)


def _ohlc_ok(o, h, l, c) -> bool:
    if min(o, h, l, c) <= 0:
        return False
    if h < l:
        return False
    if h < max(o, c) or l > min(o, c):
        return False
    return True


def validate_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return clean rows, quarantined rows and a report.

    Ask/bid extrema are not required to be ordered against each other because
    the high and the low need not print at the same instant. Open and close
    quotes are simultaneous, so ask must be at least the bid there.
    """
    if frame.empty:
        return frame.copy(), frame.copy(), {"rows": 0, "clean": 0, "quarantine": 0, "reasons": {}}
    reasons = []
    flags = []
    seen = {}
    ordered = frame.sort_values("open_time_utc").reset_index(drop=True)
    previous_open = None
    for row in ordered.itertuples(index=False):
        problems = []
        opened = ensure_utc(row.open_time_utc)
        key = (row.instrument, row.granularity, opened)
        if key in seen:
            problems.append("duplicate_open")
        seen[key] = True
        if previous_open is not None and opened < previous_open:
            problems.append("unordered")
        previous_open = opened
        try:
            volume = int(row.volume)
            if volume < 0:
                problems.append("negative_volume")
        except (TypeError, ValueError):
            problems.append("bad_volume")
        prices = {}
        for side in ("bid", "ask", "mid"):
            try:
                prices[side] = {field: _decimal(getattr(row, f"{side}_{field}")) for field in PRICE_FIELDS}
            except Exception:
                prices[side] = {field: None for field in PRICE_FIELDS}
                problems.append(f"bad_{side}")
        for side in ("bid", "ask", "mid"):
            if any(prices[side][field] is None for field in PRICE_FIELDS):
                problems.append(f"missing_{side}")
                continue
            if not _ohlc_ok(*(prices[side][field] for field in PRICE_FIELDS)):
                problems.append(f"ohlc_{side}")
        if "missing_bid" not in problems and "missing_ask" not in problems and "bad_bid" not in problems and "bad_ask" not in problems:
            if prices["ask"]["o"] < prices["bid"]["o"] or prices["ask"]["c"] < prices["bid"]["c"]:
                problems.append("bid_ask_open_close")
            # OANDA rounds the published mid to 1e-5. Half a pipette is the largest
            # difference that rounding can create, so it is not a bad quote.
            mid_o = (prices["bid"]["o"] + prices["ask"]["o"]) / 2
            if prices["mid"]["o"] is not None and abs(prices["mid"]["o"] - mid_o) > Decimal("0.000005"):
                problems.append("mid_mismatch")
        flags.append("|".join(problems))
        reasons.append(problems)
    ordered["quarantine_reason"] = flags
    clean = ordered[ordered["quarantine_reason"] == ""].drop(columns=["quarantine_reason"]).reset_index(drop=True)
    bad = ordered[ordered["quarantine_reason"] != ""].reset_index(drop=True)
    counts: dict[str, int] = {}
    for group in reasons:
        for reason in group:
            counts[reason] = counts.get(reason, 0) + 1
    report = {"rows": int(len(ordered)), "clean": int(len(clean)), "quarantine": int(len(bad)), "reasons": counts}
    return clean, bad, report


def classify_gaps(clean: pd.DataFrame, granularity: str) -> pd.DataFrame:
    """Separate expected weekend closures from missing open-market intervals."""
    from datetime import timedelta

    from atlas.atlas_core.instruments import GRANULARITY_TIMEDELTA

    if clean.empty:
        return pd.DataFrame(columns=["start", "end", "kind"])
    step = GRANULARITY_TIMEDELTA[granularity]
    rows = []
    times = list(clean["open_time_utc"])
    for left, right in zip(times, times[1:]):
        left = ensure_utc(left)
        right = ensure_utc(right)
        gap = right - left
        if gap <= step * 1.5:
            continue
        cursor = left + step
        missing_open = False
        while cursor < right:
            if fx_market_open(cursor):
                missing_open = True
                break
            cursor += timedelta(minutes=30)
        rows.append({"start": left + step, "end": right, "kind": "missing_open" if missing_open else "expected_closure"})
    return pd.DataFrame(rows)


def spread_quantiles(clean: pd.DataFrame) -> dict:
    if clean.empty:
        return {"p50": None, "p90": None, "p99": None}
    spreads = [Decimal(str(a)) - Decimal(str(b)) for a, b in zip(clean["ask_c"], clean["bid_c"])]
    series = pd.Series([float(v) for v in spreads])
    return {"p50": float(series.quantile(0.5)), "p90": float(series.quantile(0.9)), "p99": float(series.quantile(0.99))}
