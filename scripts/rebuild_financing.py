"""Rebuild OANDA financing rates for earlier years and test the rebuild (owner approval of 9 December 2026).

OANDA publishes its daily financing rates for the last 365 days only
(`scripts/fetch_oanda_financing.py`). Its stated method is the liquidity
providers' tom-next swap rate adjusted by an admin fee that averages 1% a year
on each side for these pairs. A tom-next rate follows the difference between
the two currencies' overnight interest rates, so for a pair BASE_QUOTE:

    long rate  = -(quote overnight rate - base overnight rate) - fee - margin
    short rate = +(quote overnight rate - base overnight rate) - fee - margin

Negative is a charge and positive a credit, as OANDA quotes them. With
`--no-credit` (the default) a positive rate is set to zero, because whether
OANDA paid credits in the earlier years cannot be checked.

Overnight rates, all published by the central banks and downloaded here:
USD the effective federal funds rate (FRED series DFF); GBP SONIA (FRED series
IUDSOIA); EUR EONIA to 30 September 2019 and the euro short-term rate from
1 October 2019 (ECB Data Portal). A date uses the last rate published before it.

The script compares the rebuild with every saved year of OANDA's own rates and
writes the rebuilt daily schedule. It changes nothing in the simulator: the
financing proxy stays in force until a spec version says otherwise. No candle
is read and no credential is used.

    .venv\\Scripts\\python.exe scripts\\rebuild_financing.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

UTC = timezone.utc
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
START = "2009-01-01"
SOURCES = {
    "usd_effr": {"file": "fred_DFF.csv", "url": f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF&cosd={START}", "what": "Effective federal funds rate, daily, percent (Federal Reserve, via FRED series DFF)"},
    "gbp_sonia": {"file": "fred_IUDSOIA.csv", "url": f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=IUDSOIA&cosd={START}", "what": "SONIA, daily, percent (Bank of England, via FRED series IUDSOIA)"},
    "eur_eonia": {"file": "ecb_EONIA.csv", "url": f"https://data-api.ecb.europa.eu/service/data/EON/D.EONIA_TO.RATE?format=csvdata&startPeriod={START}", "what": "EONIA, daily, percent (ECB Data Portal; ended 31 December 2021)"},
    "eur_estr": {"file": "ecb_ESTR.csv", "url": "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata&startPeriod=2019-10-01", "what": "Euro short-term rate, daily, percent (ECB Data Portal)"},
}
ESTR_FROM = pd.Timestamp("2019-10-01")
PAIRS = {"EUR_USD": ("eur", "usd"), "GBP_USD": ("gbp", "usd"), "EUR_GBP": ("eur", "gbp")}
MARGINS = (0.0, 0.25, 0.5, 0.75, 1.0)
PROXY_LONG, PROXY_SHORT = -6.0, -2.0


def download(out: Path, refresh: bool) -> dict:
    raw = out / "central_bank" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "central_bank" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for name, source in SOURCES.items():
        target = raw / source["file"]
        if target.exists() and not refresh:
            continue
        response = requests.get(source["url"], headers=HEADERS, timeout=90)
        response.raise_for_status()
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(response.content)
        temporary.replace(target)
        manifest[name] = {**source, "fetched_utc": datetime.now(UTC).isoformat(), "bytes": len(response.content), "sha256": hashlib.sha256(response.content).hexdigest()}
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def _series(path: Path) -> pd.Series:
    frame = pd.read_csv(io.StringIO(path.read_text(encoding="utf-8")), low_memory=False)
    if "TIME_PERIOD" in frame.columns:  # ECB
        dates, values = frame["TIME_PERIOD"], frame["OBS_VALUE"]
    else:  # FRED: observation_date, <series id>
        dates, values = frame.iloc[:, 0], frame.iloc[:, 1]
    series = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(), index=pd.to_datetime(dates)).dropna().sort_index()
    return series[~series.index.duplicated(keep="last")]


def overnight_rates(out: Path) -> pd.DataFrame:
    """Overnight rate of each currency on every calendar day, in percent: the last value published before that day."""
    raw = out / "central_bank" / "raw"
    usd = _series(raw / SOURCES["usd_effr"]["file"])
    gbp = _series(raw / SOURCES["gbp_sonia"]["file"])
    eonia = _series(raw / SOURCES["eur_eonia"]["file"])
    estr = _series(raw / SOURCES["eur_estr"]["file"])
    eur = pd.concat([eonia[eonia.index < ESTR_FROM], estr[estr.index >= ESTR_FROM]]).sort_index()
    days = pd.date_range(START, max(usd.index.max(), gbp.index.max(), eur.index.max()) + pd.Timedelta(days=1), freq="D")
    table = pd.DataFrame(index=days)
    for name, series in (("usd", usd), ("gbp", gbp), ("eur", eur)):
        # shift(1): a date never uses a rate published for that date or later.
        table[name] = series.reindex(days.union(series.index)).sort_index().ffill().shift(1).reindex(days)
    return table.dropna()


def rebuilt(rates: pd.DataFrame, fee: float, margin: float, credit: bool) -> pd.DataFrame:
    """Long and short annual rate of each pair on every day, in percent. Negative is a charge."""
    out = pd.DataFrame(index=rates.index)
    for pair, (base, quote) in PAIRS.items():
        difference = rates[quote] - rates[base]
        long_rate = -difference - fee - margin
        short_rate = difference - fee - margin
        if not credit:
            long_rate, short_rate = long_rate.clip(upper=0.0), short_rate.clip(upper=0.0)
        out[f"{pair}_long"], out[f"{pair}_short"] = long_rate, short_rate
    return out


def saved_years(out: Path) -> dict:
    found = {}
    for path in sorted((out / "oanda_published").glob("division*_group*/financing_rates.csv")):
        table = pd.read_csv(path)
        table["date"] = pd.to_datetime(table["date_new_york"])
        found[path.parent.name] = table[table["days"] > 0]
    return found


def test_against(actual: pd.DataFrame, rates: pd.DataFrame, fee: float) -> dict:
    """How close the rebuild is to OANDA's own rates on the dates OANDA charged."""
    report = {"first_date": str(actual["date"].min().date()), "last_date": str(actual["date"].max().date()), "pairs": {}}
    plain = rebuilt(rates, fee, 0.0, credit=True)
    for pair in PAIRS:
        part = actual[actual["instrument"] == pair].set_index("date")
        if part.empty:
            continue
        own_long, own_short = 100 * part["long_rate"], 100 * part["short_rate"]
        model_long, model_short = plain[f"{pair}_long"].reindex(part.index), plain[f"{pair}_short"].reindex(part.index)
        weight = part["days"]
        row = {
            "dates": int(len(part)),
            "oanda_fee_per_side": round(float(-(own_long + own_short).mean() / 2), 3),
            "oanda_rate_difference": round(float(((own_short - own_long) / 2).mean()), 3),
            "overnight_rate_difference": round(float(((model_short - model_long) / 2).mean()), 3),
            "long": {"oanda_mean": round(float(own_long.mean()), 3), "rebuilt_mean": round(float(model_long.mean()), 3), "mean_abs_error": round(float((own_long - model_long).abs().mean()), 3), "oanda_dearer_by_at_most": round(float((model_long - own_long).max()), 3)},
            "short": {"oanda_mean": round(float(own_short.mean()), 3), "rebuilt_mean": round(float(model_short.mean()), 3), "mean_abs_error": round(float((own_short - model_short).abs().mean()), 3), "oanda_dearer_by_at_most": round(float((model_short - own_short).max()), 3)},
            "margins": {},
        }
        for margin in MARGINS:
            for credit in (True, False):
                table = rebuilt(rates, fee, margin, credit)
                long_m, short_m = table[f"{pair}_long"].reindex(part.index), table[f"{pair}_short"].reindex(part.index)
                row["margins"][f"{margin:.2f}{'' if credit else ' no credit'}"] = {
                    # Share of charged dates on which the rebuild costs at least what OANDA charged (or credits no more).
                    "long_at_least_as_dear": round(float((long_m <= own_long + 1e-9).mean()), 3),
                    "short_at_least_as_dear": round(float((short_m <= own_short + 1e-9).mean()), 3),
                    # Day-weighted cost over the year as a multiple of OANDA's (both in percent-days).
                    "long_year_total_rebuilt": round(float((long_m * weight).sum() / 365), 3),
                    "long_year_total_oanda": round(float((own_long * weight).sum() / 365), 3),
                    "short_year_total_rebuilt": round(float((short_m * weight).sum() / 365), 3),
                    "short_year_total_oanda": round(float((own_short * weight).sum() / 365), 3),
                }
        report["pairs"][pair] = row
    return report


def by_year(table: pd.DataFrame, first: int = 2011, last: int = 2023) -> dict:
    part = table[(table.index.year >= first) & (table.index.year <= last)]
    return {str(year): {name: round(float(value), 2) for name, value in group.mean().items()} for year, group in part.groupby(part.index.year)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/financing")
    parser.add_argument("--fee", type=float, default=1.0, help="admin fee per side, percent a year (OANDA's published average for these pairs)")
    # 0.75 is the smallest margin tried at which the rebuild was never cheaper than OANDA's own EUR_USD rate, on either side, in the saved year.
    parser.add_argument("--margin", type=float, default=0.75, help="safety margin per side, percent a year, for the schedule written out")
    parser.add_argument("--credit", action="store_true", help="keep credits in the schedule written out")
    parser.add_argument("--refresh", action="store_true", help="download the central-bank series again")
    args = parser.parse_args()

    out = Path(args.out)
    sources = download(out, args.refresh)
    rates = overnight_rates(out)
    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "method": "long = -(quote overnight - base overnight) - fee - margin; short = +(quote overnight - base overnight) - fee - margin; percent a year, negative a charge",
        "fee_per_side": args.fee,
        "sources": {name: {key: item[key] for key in ("what", "url", "fetched_utc", "sha256")} for name, item in sources.items()},
        "overnight_rates": {"first": str(rates.index.min().date()), "last": str(rates.index.max().date())},
        "tests": {name: test_against(actual, rates, args.fee) for name, actual in saved_years(out).items()},
        "schedule": {"margin_per_side": args.margin, "credits_kept": bool(args.credit), "proxy": {"long": PROXY_LONG, "short": PROXY_SHORT}},
    }
    schedule = rebuilt(rates, args.fee, args.margin, credit=args.credit)
    report["schedule"]["mean_rate_by_year_2011_2023"] = by_year(schedule)
    report["schedule"]["mean_rate_by_year_no_margin_with_credit"] = by_year(rebuilt(rates, args.fee, 0.0, credit=True))
    target_dir = out / "rebuilt"
    target_dir.mkdir(parents=True, exist_ok=True)
    table = schedule.round(4).join(rates.round(4).add_suffix("_overnight"))
    table.index.name = "date_new_york"
    table.to_csv(target_dir / "financing_schedule.csv")
    (target_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"overnight rates {report['overnight_rates']['first']} to {report['overnight_rates']['last']}; schedule and report written to {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
