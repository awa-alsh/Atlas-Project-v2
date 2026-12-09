"""How far back does OANDA serve its position book? (spec V2.0.22, owner approval of 9 December 2026)

The position book is the share of OANDA's own clients who are long and short an
instrument, in price buckets, at a moment in time. It is the one input within
reach of the same API that is not a transform of the candles. Before anything
of it is downloaded, one question is answered here, because the answer decides
whether it can be researched at all: does its history reach back to January
2011, where the first of the screen's three periods begins?

This script asks the practice host whether a snapshot exists at a handful of
times between 2005 and the end of 2023 and writes down the first day it found
one. It is a probe, not a download and not an experiment:

- it reads only whether a snapshot exists. Nothing a snapshot holds is kept,
  printed or written, so nothing about positioning is looked at;
- it asks for no time after 2023, and never for the latest snapshot;
- it sends GET requests to the practice host and to no other host, and it has
  no order, trade or position endpoint;
- the token is read from the environment (`.env`) and never printed.

    .venv\\Scripts\\python.exe scripts\\probe_position_book.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.atlas_core.splits import DISCOVERY_END  # noqa: E402
from atlas.data.oanda import PRACTICE_HOST, AuthFailure, OandaClient, OandaError, probe_earliest_book  # noqa: E402
from atlas.secrets import load_project_env, redact  # noqa: E402

UTC = timezone.utc
FLOOR = datetime(2005, 1, 1, tzinfo=UTC)           # where training data begins
# The gate: a snapshot in the first week of the first period of the screen (2011 to 2016).
GATE = datetime(2011, 1, 7, 23, 59, 59, tzinfo=UTC)
DEFAULT_OUT = Path("research") / "audit" / "position_book_history.json"


def record(found: dict, instrument: str, floor: datetime, ceiling: datetime, gate: datetime) -> dict:
    """What the probe found, as it is written down. Times and yes or no; nothing a snapshot holds."""
    earliest = found["earliest"]
    passed = bool(earliest is not None and earliest <= gate)
    if earliest is None:
        reading = f"OANDA served no position book for {instrument} up to {ceiling.date().isoformat()}."
    elif passed:
        reading = f"The history reaches back to {earliest.date().isoformat()}, at or before the start of the first period. The gate is passed."
    else:
        reading = (f"The first snapshot found is on {earliest.date().isoformat()}. The first period of the screen begins on 1 January 2011, so it has no position book "
                   "and the screen's three periods cannot all be judged. The gate is not passed and the item ends here.")
    return {
        "question": "Does OANDA's position book history reach back to the start of the screen's first period?",
        "instrument": instrument,
        "host": "practice",
        "asked_utc": datetime.now(UTC).isoformat(),
        "floor": floor.isoformat(),
        "ceiling": ceiling.isoformat(),
        "gate": f"a snapshot on or before {gate.date().isoformat()}",
        "earliest_snapshot_found": None if earliest is None else earliest.isoformat(),
        "earliest_is_the_floor": bool(found["at_floor"]),
        "gate_passed": passed,
        "found_in_each_later_year_sampled": {str(year): bool(value) for year, value in found["later"].items()},
        "requests": [{"time": moment.isoformat(), "found": bool(value)} for moment, value in found["asked"]],
        "reading": reading,
        "note": "Only whether a snapshot exists was read. Nothing a snapshot holds was kept. No time after 2023 was asked for.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--instrument", default="EUR_USD")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    load_project_env()
    token = os.environ.get("OANDA_API_TOKEN", "")
    if not token:
        print("OANDA_API_TOKEN is not set. No request was sent.")
        return 2
    client = OandaClient(token, PRACTICE_HOST)
    ceiling = DISCOVERY_END - timedelta(days=2)      # the last days of a year have no market; ask no later than this
    try:
        found = probe_earliest_book(client, args.instrument, FLOOR, ceiling)
    except AuthFailure:
        print("The practice host refused the token. No position book was read.")
        return 2
    except OandaError as exc:
        print(redact(client.redact(str(exc))))
        return 2
    body = record(found, args.instrument, FLOOR, ceiling, GATE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    temporary.write_text(json.dumps(body, indent=1), encoding="utf-8")
    os.replace(temporary, args.out)
    print(f"{len(body['requests'])} requests. {body['reading']}")
    later = body["found_in_each_later_year_sampled"]
    if later:
        print("A snapshot in the middle of each later year: " + ", ".join(f"{year} {'yes' if value else 'NO'}" for year, value in later.items()))
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
