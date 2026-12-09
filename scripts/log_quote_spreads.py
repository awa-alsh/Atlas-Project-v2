"""Log the spread the practice account is quoted at each hourly close (spec V2.0.21, owner approval of 9 December 2026).

Every trade the simulator fills pays the bid and ask of OANDA's candles. Whether
an account is quoted that spread has never been checked. This script asks the
practice host, a few seconds after each hour closes, what the account is quoted
for EUR_USD, and writes down the spread in pips and when it was quoted. Four
weeks after its first line it stops by itself.

What it is held to:

- read-only. It sends GET requests for the account's list and its quote. There
  is no order, trade or position endpoint in the client, and none is called;
- the practice host and no other. A live trading host is never contacted;
- it keeps the spread and nothing else of a quote: no bid, no ask, no price.
  The quotes are from 2026 on, and no price from those years is to lie where
  research could read it. A spread is a cost, and a cost is all this informs;
- the token is read from the environment (`.env`) and never printed, and the
  account id is neither printed nor written.

    .venv\\Scripts\\python.exe scripts\\log_quote_spreads.py             # log until four weeks are done or STOP exists
    .venv\\Scripts\\python.exe scripts\\log_quote_spreads.py --report    # what has been logged, against the candles' spread

It writes `research/audit/quotes/quote_spreads.jsonl`, one line an hour. To
stop it, create `research/audit/quotes/STOP`. `scripts/overnight_watchdog.ps1
-Mode quotes` starts it again if it dies.

How the result is read was written before the first quote was logged (spec
V2.0.21): on weekday closes from 06:00 to 20:00 UTC, the mean logged spread less
the mean spread of the candles of 2011 to 2023 at the same hour of day
(`research/audit/cost_audit_v20.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.data.oanda import PRACTICE_HOST, AuthFailure, OandaClient, OandaError  # noqa: E402
from atlas.secrets import load_project_env, redact  # noqa: E402

UTC = timezone.utc
PIP = 1e-4
INSTRUMENT = "EUR_USD"
DEFAULT_DIR = Path("research") / "audit" / "quotes"
DEFAULT_AUDIT = Path("research") / "audit" / "cost_audit_v20.json"
LOG_NAME = "quote_spreads.jsonl"
STOP_FILE = "STOP"
WEEKS = 4
# Seconds after the hour at which the quote is read: what an order decided on the close would meet.
DELAY_SECONDS = 2.0
# The comparison, written before a quote was logged: weekday closes at these UTC hours, the mean difference in pips.
WINDOW_HOURS = tuple(range(6, 21))
STANDS_WITHIN_PIPS = 0.2
DECISION_AT_PIPS = 1.0
ENOUGH_QUOTES = 100


def next_close(now: datetime) -> datetime:
    """The next whole hour after `now`, UTC."""
    return now.astimezone(UTC).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)


def spread_record(payload: dict, instrument: str, hour_close: datetime, asked: datetime) -> dict:
    """One line of the log from a pricing reply: the spread in pips and when it was quoted. No price is kept."""
    line = {"hour_close_utc": hour_close.isoformat(), "asked_utc": asked.isoformat(), "instrument": instrument}
    quote = next((item for item in payload.get("prices") or [] if item.get("instrument") == instrument), None)
    try:
        bid = max(float(item["price"]) for item in quote["bids"])
        ask = min(float(item["price"]) for item in quote["asks"])
    except (TypeError, KeyError, ValueError):
        return {**line, "error": "the reply held no bid and ask"}
    return {**line, "quote_time": str(quote.get("time")), "tradeable": bool(quote.get("tradeable")), "spread_pips": round((ask - bid) / PIP, 2)}


def account_of(client: OandaClient, wanted: str | None = None) -> str:
    """The account whose quote is read: the one named, or the only one the token can read."""
    if wanted:
        return wanted
    accounts = client.get_accounts()
    if len(accounts) != 1:
        raise OandaError(f"the token reads {len(accounts)} accounts on the practice host; name one with --account or OANDA_ACCOUNT_ID")
    return accounts[0]


def read_log(path: Path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(client: OandaClient, account: str, out_dir: Path = DEFAULT_DIR, *, weeks: int = WEEKS, delay: float = DELAY_SECONDS, now=None, sleep=time.sleep,
        say=None, max_lines: int | None = None) -> dict:
    """Log one line at every hourly close until `weeks` weeks after the first line, the stop file, or `max_lines` (for tests)."""
    now = now if now is not None else (lambda: datetime.now(UTC))
    say = say if say is not None else (lambda text: print(f"{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')}Z {text}", flush=True))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log, stop = out_dir / LOG_NAME, out_dir / STOP_FILE
    earlier = read_log(log)
    first = datetime.fromisoformat(earlier[0]["hour_close_utc"]) if earlier else None
    written = 0
    while True:
        if stop.exists():
            return {"stopped": "stop_file", "written": written}
        close = next_close(now())
        if first is not None and close > first + timedelta(weeks=weeks):
            # Done. Leave the stop file so that the watchdog does not start it again.
            stop.write_text(f"{weeks} weeks logged from {first.isoformat()}; finished {now().isoformat()}\n", encoding="utf-8")
            say(f"{weeks} weeks are logged; stopping")
            return {"stopped": "finished", "written": written}
        while True:
            wait = (close + timedelta(seconds=delay) - now()).total_seconds()
            if wait <= 0:
                break
            if stop.exists():
                return {"stopped": "stop_file", "written": written}
            sleep(min(wait, 20.0))
        asked = now()
        try:
            line = spread_record(client.get_pricing(account, [INSTRUMENT]), INSTRUMENT, close, asked)
        except AuthFailure:
            raise
        except OandaError as exc:
            line = {"hour_close_utc": close.isoformat(), "asked_utc": asked.isoformat(), "instrument": INSTRUMENT, "error": redact(client.redact(str(exc)))}
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
        first = first if first is not None else close
        written += 1
        say(f"{close.strftime('%Y-%m-%d %H:%M')} UTC: " + (line["error"] if "error" in line else f"spread {line['spread_pips']:.2f} pips" + ("" if line["tradeable"] else ", not tradeable")))
        if max_lines is not None and written >= max_lines:
            return {"stopped": "max_lines", "written": written}


def _mean(values) -> float | None:
    values = list(values)
    return None if not values else round(statistics.fmean(values), 3)


def report(out_dir: Path = DEFAULT_DIR, audit_path: Path = DEFAULT_AUDIT, instrument: str = INSTRUMENT) -> dict:
    """What has been logged, by UTC hour, beside the candles' spread at that hour; and the one comparison the spec names."""
    lines = read_log(Path(out_dir) / LOG_NAME)
    candles = {}
    if Path(audit_path).exists():
        candles = json.loads(Path(audit_path).read_text(encoding="utf-8")).get("spread", {}).get(instrument, {}).get("by_utc_hour", {})
    good = []
    for line in lines:
        stamp = datetime.fromisoformat(line["hour_close_utc"]).astimezone(UTC)
        if "spread_pips" in line and line.get("tradeable") and stamp.weekday() < 5:
            good.append((stamp, float(line["spread_pips"])))
    by_hour = {}
    for hour in range(24):
        values = [spread for stamp, spread in good if stamp.hour == hour]
        candle = candles.get(f"{hour:02d}")
        by_hour[f"{hour:02d}"] = {"quotes": len(values), "mean": _mean(values), "median": None if not values else round(statistics.median(values), 3),
                                  "candles_mean": None if candle is None else candle["mean"], "candles_median": None if candle is None else candle["median"]}
    window = [(stamp, spread) for stamp, spread in good if stamp.hour in WINDOW_HOURS and f"{stamp.hour:02d}" in candles]
    logged = _mean(spread for _, spread in window)
    beside = _mean(candles[f"{stamp.hour:02d}"]["mean"] for stamp, _ in window)
    difference = None if logged is None or beside is None else round(logged - beside, 3)
    if difference is None or len(window) < ENOUGH_QUOTES:
        reading = f"Too few quotes to read yet: {len(window)} of at least {ENOUGH_QUOTES} on weekday closes from {WINDOW_HOURS[0]:02d}:00 to {WINDOW_HOURS[-1]:02d}:00 UTC."
    elif abs(difference) <= STANDS_WITHIN_PIPS:
        reading = f"Within {STANDS_WITHIN_PIPS} pip of the candles: the simulator's spread stands."
    elif difference <= -DECISION_AT_PIPS:
        reading = "Cheaper than the candles by a pip or more: a cost decision for the owner, by a spec version. Nothing changes until then."
    elif difference < 0:
        reading = "Cheaper than the candles by less than a pip: reported. By itself it does not reverse the hourly result, which needed the cost about halved."
    else:
        reading = "Dearer than the candles: results measured on the candles are optimistic by about that much."
    stamps = [datetime.fromisoformat(line["hour_close_utc"]) for line in lines]
    return {
        "instrument": instrument, "host": "practice", "lines": len(lines), "errors": sum(1 for line in lines if "error" in line),
        "not_tradeable": sum(1 for line in lines if "spread_pips" in line and not line.get("tradeable")),
        "first_close_utc": None if not stamps else min(stamps).isoformat(), "last_close_utc": None if not stamps else max(stamps).isoformat(),
        "weekday_tradeable_quotes": len(good),
        "comparison": {"hours_utc": f"{WINDOW_HOURS[0]:02d}:00 to {WINDOW_HOURS[-1]:02d}:00, weekdays", "quotes": len(window), "logged_mean_pips": logged,
                       "candles_mean_pips_same_hours": beside, "logged_less_candles_pips": difference, "reading": reading},
        "by_utc_hour": by_hour,
        "candles": "quoted spread at the M5 open, 2011 to 2023, by UTC hour (research/audit/cost_audit_v20.json)" if candles else "the cost audit was not found; no comparison",
        "note": "Practice-host quotes. Whether a live account is quoted the same is something only that account can show.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--report", action="store_true", help="print what has been logged against the candles' spread, and stop")
    parser.add_argument("--account", default=None, help="the practice account to read; default: OANDA_ACCOUNT_ID, or the only account the token can read")
    parser.add_argument("--weeks", type=int, default=WEEKS)
    args = parser.parse_args(argv)
    if args.report:
        print(json.dumps(report(args.out), indent=1))
        return 0
    load_project_env()
    token = os.environ.get("OANDA_API_TOKEN", "")
    if not token:
        print("OANDA_API_TOKEN is not set. No request was sent.")
        return 2
    client = OandaClient(token, PRACTICE_HOST)
    try:
        account = account_of(client, args.account or os.environ.get("OANDA_ACCOUNT_ID"))
        result = run(client, account, args.out, weeks=args.weeks)
    except AuthFailure:
        # Starting again would not help: leave the stop file so that the watchdog does not try.
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / STOP_FILE).write_text("the practice host refused the token\n", encoding="utf-8")
        print("The practice host refused the token. Nothing was logged; the stop file was written.")
        return 2
    except OandaError as exc:
        print(redact(client.redact(str(exc))))
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
