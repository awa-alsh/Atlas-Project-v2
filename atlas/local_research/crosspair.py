"""The same idea on another pair, unchanged (ATLAS_MASTER_SPEC.md V1.5.8).

Withdrawn by V2.0.2: EUR_USD is the only pair that is simulated, so there is
no other pair to carry an idea to and `run_crosspair` refuses GBP_USD and
EUR_GBP. The module is kept because `sources` is how the closest and passed
variants are listed, and because the run of 9 December 2026 on GBP_USD is part
of the record (`research/screen/crosspair_gbp_usd.json`); its variants stay in
the count of everything screened.

Pre-2024 candles only.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from atlas.atlas_core.instruments import assert_simulated_instrument
from atlas.local_research.autoscreen import VARIANT_FIELDS, _rebuild, closest_so_far, run_idea, variant_of
from atlas.local_research.book import passed_variants
from atlas.local_research.evaluate import DiscoveryContext, make_candidate
from atlas.local_research.screen import DEFAULT_DIR, LOG_NAME, SCREEN_FOLDS, screened_hashes

UTC = timezone.utc
HOME = "EUR_USD"


def on_pair(variant: dict, instrument: str) -> dict:
    """The same variant for another pair: every setting kept."""
    return make_candidate(
        variant["family"],
        variant["timeframe"],
        {name: int(value) for name, value in variant["params"].items()},
        variant.get("calendar") or None,
        stop_pips=int(variant["stop_pips"]),
        reward_risk=str(variant["reward_risk"]),
        hold=int(variant["hold"]),
        direction=variant.get("direction", "both"),
        instrument=instrument,
        range_stop=int(variant.get("range_stop", 0) or 0),
    )


def sources(out_dir: Path, count: int) -> list:
    """What to carry over: everything that passed on the home pair, then the closest ideas' best versions."""
    found = []
    seen = set()
    for row in passed_variants(out_dir):
        if row.get("instrument", HOME) == HOME:
            found.append({"name": row.get("idea"), "home_t": row.get("t"), "home_r_per_month": row.get("r_per_month"), "passed_at_home": True, "variant": variant_of(row)})
    for row in closest_so_far(out_dir, count):
        found.append({"name": row["name"], "home_t": row["t"], "home_r_per_month": None, "passed_at_home": False, "variant": row["variant"]})
    unique = []
    for item in found:
        key = on_pair(item["variant"], HOME)["candidate_hash"]
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def run_crosspair(parquet_root: Path | None, *, instrument: str = "GBP_USD", out_dir: Path = DEFAULT_DIR, count: int = 10, context: DiscoveryContext | None = None, say=None) -> dict:
    """Screen the home pair's closest and passed variants on `instrument`, unchanged.

    Refused for a support pair (spec V2.0.2), which today is every pair but the home pair.
    """
    assert_simulated_instrument(instrument)
    say = say if say is not None else (lambda line: print(line, flush=True))
    out_dir = Path(out_dir)
    carried = sources(out_dir, count)
    known = screened_hashes(out_dir / LOG_NAME)
    pairs = [(item, on_pair(item["variant"], instrument)) for item in carried]
    fresh = [(item, candidate) for item, candidate in pairs if candidate["candidate_hash"] not in known]
    if not fresh:
        say(f"nothing new to carry to {instrument}")
        return {"instrument": instrument, "carried": 0, "rows": []}
    if context is None:
        timeframes = sorted({candidate["timeframe"] for _, candidate in fresh})
        context = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=timeframes, folds=SCREEN_FOLDS, instrument=instrument)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"crosspair_{instrument.lower()}_{stamp}"
    reason = f"The closest and passed EUR_USD variants run on {instrument} with every setting unchanged. A real effect has a fair chance of showing on both; a lucky fit has none."
    record = run_idea(context, out_dir, -1, "crosspair", name, reason, [candidate for _, candidate in fresh], say, label=name)
    report = json.loads((out_dir / record["report"]).read_text(encoding="utf-8"))
    by_hash = {row["candidate_hash"]: row for row in report["variants"]}
    rows = []
    for item, candidate in fresh:
        row = by_hash[candidate["candidate_hash"]]
        rows.append(
            {
                "idea": item["name"],
                "home_t": item["home_t"],
                "passed_at_home": item["passed_at_home"],
                "t": row["t"],
                "score": row["score"],
                "r_per_month": row["r_per_month"],
                "trades_per_month": row["trades_per_month"],
                "periods": {key: period["score"] for key, period in row["periods"].items()},
                "positive_in_every_period": bool(len(row["periods"]) == len(context.folds) and all(period["score"] is not None and period["score"] > 0 for period in row["periods"].values())),
                "passed": row["passed"],
                "why_not": row["why_not"],
                "settings": variant_of(row),
            }
        )
    body = {"instrument": instrument, "generated_utc": datetime.now(UTC).isoformat(), "carried": len(rows), "luck_hurdle_t": report["luck_hurdle_t"], "rows": rows}
    target = out_dir / f"crosspair_{instrument.lower()}.json"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, target)
    return body
