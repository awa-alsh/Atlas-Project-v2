"""Validation scores for variants that passed the idea screen (ATLAS_MASTER_SPEC.md V1.5.7).

A separate process from the idea loop. The loop never imports this module and
never reads what it writes, so a validation result cannot steer what is
proposed or what passes. A variant is validated once (V1.5.2), and every
opening of 2024-or-later candles is logged by the scorer.

The validation tapes are loaded only when a variant has actually passed the
screen, so while nothing has passed this process reads nothing from 2024 on.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from atlas.validation.scoring import DEFAULT_DIR as VALIDATION_DIR
from atlas.validation.scoring import ValidationScorer

UTC = timezone.utc
STOP_FILE = "STOP_VALIDATE"
RESULTS_NAME = "validated.json"
INDEX_NAME = "auto_index.jsonl"
# Files in the screen folder that are not idea reports.
NOT_REPORTS = {RESULTS_NAME}


def _say(line: str) -> None:
    print(f"{datetime.now(UTC).strftime('%H:%M:%S')}Z {line}", flush=True)


def _report_rows(path: Path) -> list:
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(body, dict) or not body.get("passed"):
        return []
    return [{**row, "idea": body.get("idea"), "reason": body.get("reason")} for row in body.get("variants") or [] if row.get("passed")]


def passed_variants(screen_dir: Path) -> list:
    """Every variant that passed the screen, once each: from ideas run by hand and from the loop's index."""
    screen_dir = Path(screen_dir)
    rows = []
    if screen_dir.exists():
        for path in sorted(screen_dir.glob("*.json")):
            if path.name not in NOT_REPORTS:
                rows.extend(_report_rows(path))
    index = screen_dir / INDEX_NAME
    if index.exists():
        for line in index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("passed"):
                rows.extend(_report_rows(screen_dir / record["report"]))
    unique = {}
    for row in rows:
        unique.setdefault(row["candidate_hash"], row)
    return list(unique.values())


def load_results(screen_dir: Path) -> dict:
    path = Path(screen_dir) / RESULTS_NAME
    if not path.exists():
        return {}
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return {item["candidate_hash"]: item for item in body.get("results") or []}


def validate_passed(screen_dir: Path, make_scorer, say=_say) -> int:
    """Validate every passed variant that has no result yet. Returns how many were new.

    `make_scorer(timeframes, instrument)` builds the scorer for one pair; it is called only when there is something to validate.
    """
    screen_dir = Path(screen_dir)
    results = load_results(screen_dir)
    fresh = [row for row in passed_variants(screen_dir) if row["candidate_hash"] not in results]
    if not fresh:
        return 0
    scorers = {}
    for instrument in sorted({row.get("instrument", "EUR_USD") for row in fresh}):
        scorers[instrument] = make_scorer(sorted({row["timeframe"] for row in fresh if row.get("instrument", "EUR_USD") == instrument}), instrument)
    scorer = None
    for row in fresh:
        scorer = scorers[row.get("instrument", "EUR_USD")]
        record = scorer.score(row)
        results[row["candidate_hash"]] = {
            **record,
            "instrument": row.get("instrument", "EUR_USD"),
            "idea": row.get("idea"),
            "reason": row.get("reason"),
            "params": row["params"],
            "calendar": row["calendar"],
            "exit": f"{row['stop_pips']}p stop, {row['reward_risk']}:1, {row['hold']}m, {row['direction']}",
            "screen_t": row["t"],
            "screen_score": row["score"],
            "screen_periods": {name: period["score"] for name, period in row["periods"].items()},
        }
        shown = "no score" if record["validation_score"] is None else f"{record['validation_score']:+.4f}"
        say(f"validated {row.get('idea')} {row['timeframe']} {row['family']}: screen t {row['t']:.2f}, validation {shown}, {record['status']}")
    body = {"generated_utc": datetime.now(UTC).isoformat(), "validated_so_far": sum(item.validated() for item in scorers.values()), "results": list(results.values())}
    target = screen_dir / RESULTS_NAME
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, target)
    return len(fresh)


def snapshot_scorer(parquet_root: Path, validation_dir: Path = VALIDATION_DIR):
    return lambda timeframes, instrument="EUR_USD": ValidationScorer.from_snapshot(Path(parquet_root), timeframes, out_dir=validation_dir, instrument=instrument)


def watch(parquet_root: Path, screen_dir: Path, *, poll_seconds: float = 30, validation_dir: Path = VALIDATION_DIR) -> None:
    """Validate newly passed variants until `STOP_VALIDATE` appears in the screen folder."""
    screen_dir = Path(screen_dir)
    stop = screen_dir / STOP_FILE
    _say("watching for variants that pass the screen; nothing from 2024 on is read until one does")
    while not stop.exists():
        try:
            validate_passed(screen_dir, snapshot_scorer(parquet_root, validation_dir))
        except Exception:
            _say("validation step failed:")
            traceback.print_exc()
        wake = time.monotonic() + float(poll_seconds)
        while time.monotonic() < wake and not stop.exists():
            time.sleep(1)
    _say("validation watch stopped by the stop file")
