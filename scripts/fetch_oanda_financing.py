"""Download OANDA's published daily financing rates (owner approval of 9 December 2026).

Source: the public endpoint behind the "Daily financing cost" table on
https://www.oanda.com/us-en/trading/financing-fees/ . It needs no account and no
token, and this script reads no credential. It is not a trading host and it has
no order endpoint.

The endpoint serves the last 365 days only ("Time parameter must be equal or
less than 1 year from today"), so one run saves at most one year. Each request
returns every instrument of one division for one New York date. The raw
response of every date is kept; a second run fetches only the dates not saved.

These rates are a cost input. They are not candles and they are not read by any
research or evaluation code. The simulator's financing proxy is unchanged.

    .venv\\Scripts\\python.exe scripts\\fetch_oanda_financing.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ENDPOINT = "https://labs-api.oanda.com/v1/financing-rates"
PAGE = "https://www.oanda.com/us-en/trading/financing-fees/"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json", "Referer": PAGE, "Origin": "https://www.oanda.com"}
PAIRS = ("EUR/USD", "GBP/USD", "EUR/GBP")
NEW_YORK = ZoneInfo("America/New_York")
UTC = timezone.utc
FIELDS = ("date_new_york", "weekday", "instrument", "long_rate", "short_rate", "days", "long_charge", "short_charge", "units", "currency")


def request_time(day: date) -> str:
    """Midnight New York of `day` in UTC, the form the page itself sends for a past date."""
    local = datetime(day.year, day.month, day.day, tzinfo=NEW_YORK)
    return local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def fetch_day(session, day: date, division: int, group: int, attempts: int = 4):
    """(status, text) for one date. Retries timeouts, 429 and 5xx with a growing pause."""
    params = {"divisionId": division, "tradingGroupId": group, "time": request_time(day)}
    pause = 2.0
    for attempt in range(attempts):
        try:
            response = session.get(ENDPOINT, params=params, headers=HEADERS, timeout=30)
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
        else:
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                return response.status_code, response.text
        time.sleep(pause)
        pause *= 2
    raise RuntimeError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/financing/oanda_published")
    parser.add_argument("--division", type=int, default=1, help="1 is the division of the us-en page (OANDA Corporation)")
    parser.add_argument("--trading-group", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.4, help="seconds between requests")
    args = parser.parse_args()

    root = Path(args.out) / f"division{args.division}_group{args.trading_group}"
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    today = datetime.now(NEW_YORK).date()
    # Today's rates are indicative until 17:00 New York, so the last date fetched is yesterday.
    days = [today - timedelta(days=offset) for offset in range(1, 366)]
    session = requests.Session()
    fetched = refused = 0
    for day in sorted(days):
        target = raw / f"{day.isoformat()}.json"
        if target.exists():
            continue
        status, text = fetch_day(session, day, args.division, args.trading_group)
        if status == 200:
            json.loads(text)  # a reply that is not JSON is an error, not data
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(target)
            fetched += 1
        else:
            refused += 1
            print(f"{day} refused: HTTP {status} {text[:120]}", flush=True)
        time.sleep(args.delay)

    rows = []
    checksums = {}
    for path in sorted(raw.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        checksums[path.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        day = date.fromisoformat(path.stem)
        for item in json.loads(text).get("financingRates", []):
            if item.get("instrument") in PAIRS:
                rows.append(
                    {
                        "date_new_york": day.isoformat(),
                        "weekday": day.strftime("%a"),
                        "instrument": item["instrument"].replace("/", "_"),
                        "long_rate": item["longRate"],
                        "short_rate": item["shortRate"],
                        "days": item["days"],
                        "long_charge": item["longCharge"],
                        "short_charge": item["shortCharge"],
                        "units": item["units"],
                        "currency": item["currency"],
                    }
                )
    table = root / "financing_rates.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    dates = sorted({row["date_new_york"] for row in rows})
    manifest = {
        "source": ENDPOINT,
        "page": PAGE,
        "division_id": args.division,
        "trading_group_id": args.trading_group,
        "updated_utc": datetime.now(UTC).isoformat(),
        "note": "Annual rates as decimals: negative is a charge, positive a credit. `days` is how many days are charged on that date. The endpoint serves the last 365 days only.",
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "dates": len(dates),
        "rows": len(rows),
        "raw_sha256": checksums,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"fetched {fetched} new dates, {refused} refused; {len(dates)} dates and {len(rows)} rows in {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
