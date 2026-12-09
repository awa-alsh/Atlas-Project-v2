"""Refresh what the report page shows beside the scores (ATLAS_MASTER_SPEC.md V1.5.5).

For the best qualified model of each slice this process keeps two things current:

1. the validation score on 2024 onward. The ledger is polled every few seconds
   and a model is validated as soon as it becomes the best of its slice. Each
   model is validated once;
2. the discovery checks: replay, 1.5x and 2x cost stress, the 2011-2016 replay
   and the luck benchmark. These are slow and run on a longer interval.

It runs in its own process and writes one JSON file next to the ledger. The
search does not read it, so nothing here can steer the search. No account is
simulated (the account figure of V1.5.3 was withdrawn by the owner).
"""

from __future__ import annotations

import gc
import json
import os
import sqlite3
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from atlas.atlas_core.instruments import RESEARCH_TIMEFRAMES
from atlas.atlas_core.version import DISCOVERY_SCORE_WARNING
from atlas.local_research.dashboard import shortlist_path
from atlas.local_research.ledger import SCOPE_SLICE_QUALIFIED
from atlas.local_research.report import ReportBuilder, multiple_testing, scored_counts, shortlist_row
from atlas.validation.scoring import DEFAULT_DIR, PASSED, ValidationScorer

UTC = timezone.utc
STOP_FILE = "STOP_REFRESH"
POLL_SECONDS = 20


def _say(line: str) -> None:
    print(f"{datetime.now(UTC).strftime('%H:%M:%S')}Z {line}", flush=True)


def best_qualified_by_slice(ledger_path: Path) -> list[dict]:
    """Stored payload of the best qualified model of every slice. The ledger is opened without write access."""
    conn = sqlite3.connect(f"file:{Path(ledger_path).resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT t.fold_metrics_json FROM best_so_far b JOIN trials t ON t.candidate_hash = b.candidate_hash
            WHERE b.scope=? AND t.status='COMPLETE' ORDER BY b.score DESC
            """,
            (SCOPE_SLICE_QUALIFIED,),
        ).fetchall()
    finally:
        conn.close()
    return [json.loads(row[0]) for row in rows]


def _write(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, path)


def light_row(item: dict) -> dict:
    """Shortlist row of a model whose slow checks have not run yet. Ledger values only."""
    returns = [value for fold in item.get("folds") or [] for value in fold.get("monthly_returns") or []]
    return {
        "slice": item["slice"],
        "candidate_hash": item["candidate_hash"],
        "timeframe": item["timeframe"],
        "family": item["family"],
        "params": item["params"],
        "exit": f"{item['stop_pips']}p stop, {item['reward_risk']}:1, {item['hold']}m, {item['direction']}",
        "score": item["score"],
        "qualified": item["qualified"],
        "meets_target": item.get("meets_target"),
        "max_drawdown": item["max_drawdown"],
        "closed_trades": item["closed_trades"],
        "positive_months": f"{sum(1 for value in returns if value is not None and value > 0)}/{len(returns)}",
        "m1_unresolved": (item.get("m1") or {}).get("unresolved"),
        "checks_pending": True,
    }


def validation_fields(result: dict) -> dict:
    return {
        "validation_score": result["validation_score"],
        "validation_status": result["status"],
        "validation_months": f"{result['positive_months']}/{result['months']}",
        "validation_trades": result["closed_trades"],
        "validation_drawdown": result["max_drawdown"],
    }


def shortlist_rows(stored: list[dict], checked: dict, scores: dict) -> list[dict]:
    """One row per slice's best model: its checks when they have run, its validation result when it has one."""
    rows = []
    for item in stored:
        key = item["candidate_hash"]
        row = dict(checked.get(key) or light_row(item))
        if key in scores:
            row.update(validation_fields(scores[key]))
        rows.append(row)
    return rows


def write_shortlist(ledger_path: Path, stored: list[dict], checked: dict, scorer: ValidationScorer | None) -> None:
    body = {"warning": DISCOVERY_SCORE_WARNING, "ledger": str(ledger_path), "generated_utc": datetime.now(UTC).isoformat()}
    if scorer is not None:
        body["validation"] = {"window_start": scorer.identity["window_start"], "window_end": scorer.identity["window_end"], "validated_so_far": scorer.validated()}
    body["rows"] = shortlist_rows(stored, checked, scorer.scores if scorer is not None else {})
    _write(shortlist_path(ledger_path), body)


def validate_new(scorer: ValidationScorer, ledger_path: Path, stored: list[dict], checked: dict, say=_say) -> int:
    """Validate every slice's best model that has no validation result yet. Returns how many were new."""
    fresh = [item for item in stored if item["candidate_hash"] not in scorer.scores]
    for item in fresh:
        result = scorer.score(item)
        score = "no score" if result["validation_score"] is None else f"{result['validation_score']:+.4f}"
        say(f"validated {item['slice']} {item['timeframe']} {item['family']}: discovery {item['score']:+.4f}, validation {score}, {result['status']}; {scorer.validated()} validated so far")
    if fresh:
        write_shortlist(ledger_path, stored, checked, scorer)
    return len(fresh)


def check_candidates(parquet_root: Path, ledger_path: Path, items: list[dict], *, stress: bool = True, history: bool = True) -> dict:
    """The slow discovery checks for the given models. Pre-2024 candles only."""
    if not items:
        return {}
    builder = ReportBuilder(parquet_root, sorted({item["timeframe"] for item in items}), stress=stress, history=history)
    rows = {}
    for item in items:
        report = builder.build(item, keep_trades=False)
        in_slice, total = scored_counts(ledger_path, item["slice"])
        pooled = [value for fold in report["replay"]["folds"] for value in fold["monthly_returns"]]
        report["multiple_testing"] = multiple_testing(in_slice, total, pooled)
        rows[item["candidate_hash"]] = shortlist_row(report)
    del builder
    gc.collect()
    return rows


def refresh_once(
    parquet_root: Path,
    ledger_path: Path,
    *,
    validation_dir: Path = DEFAULT_DIR,
    stress: bool = True,
    history: bool = True,
    say=None,
    scorer: ValidationScorer | None = None,
    checked: dict | None = None,
) -> dict:
    """One full pass: validation first, then the slow checks. Detail is in the file it writes.

    `scorer` and `checked` let a long-running caller keep the validation tapes
    and the finished checks between passes.
    """
    say = say if say is not None else _say
    ledger_path = Path(ledger_path)
    started = time.monotonic()
    stored = best_qualified_by_slice(ledger_path)
    if not stored:
        write_shortlist(ledger_path, [], {}, scorer)
        say("no qualified model yet; nothing to check")
        return {"models": 0}
    checked = {} if checked is None else checked
    if scorer is None:
        scorer = ValidationScorer.from_snapshot(parquet_root, sorted({item["timeframe"] for item in stored}), out_dir=validation_dir)

    # 1. Validation. The only step that reads 2024 or later, and it logs that it did.
    validate_new(scorer, ledger_path, stored, checked, say)

    # 2. Slow discovery checks for models that do not have them yet.
    todo = [item for item in stored if item["candidate_hash"] not in checked]
    checked.update(check_candidates(parquet_root, ledger_path, todo, stress=stress, history=history))
    live = {item["candidate_hash"] for item in stored}
    for key in [key for key in checked if key not in live]:
        del checked[key]
    write_shortlist(ledger_path, stored, checked, scorer)
    elapsed = time.monotonic() - started
    passed = sum(1 for item in stored if scorer.scores[item["candidate_hash"]]["status"] == PASSED)
    say(f"discovery checks done for {len(todo)} new models in {elapsed:.0f} s; {passed} of {len(stored)} current models passed validation")
    return {"models": len(stored), "validated_so_far": scorer.validated(), "passed": passed, "seconds": round(elapsed, 1)}


def refresh_forever(
    parquet_root: Path,
    ledger_path: Path,
    *,
    every_minutes: float = 60,
    poll_seconds: float = POLL_SECONDS,
    validation_dir: Path = DEFAULT_DIR,
    stress: bool = True,
    history: bool = True,
) -> None:
    """Validate new slice leaders every `poll_seconds`; run the full pass every `every_minutes`.

    Stops when `STOP_REFRESH` appears next to the ledger. A failed step is printed and the loop goes on.
    """
    ledger_path = Path(ledger_path)
    stop = ledger_path.parent / STOP_FILE
    scorer = None
    checked: dict = {}
    next_full = 0.0
    while not stop.exists():
        full = time.monotonic() >= next_full
        try:
            if scorer is None:
                # Every research timeframe, so a new leader on any of them can be validated at once.
                scorer = ValidationScorer.from_snapshot(parquet_root, RESEARCH_TIMEFRAMES, out_dir=validation_dir)
                _say(f"validation tapes loaded; window {scorer.identity['window_start'][:10]} to {scorer.identity['window_end'][:10]}")
            if full:
                next_full = time.monotonic() + float(every_minutes) * 60
                refresh_once(parquet_root, ledger_path, validation_dir=validation_dir, stress=stress, history=history, scorer=scorer, checked=checked)
            else:
                validate_new(scorer, ledger_path, best_qualified_by_slice(ledger_path), checked)
        except Exception:
            _say("refresh step failed:")
            traceback.print_exc()
        gc.collect()
        wake = time.monotonic() + float(poll_seconds)
        while time.monotonic() < wake and not stop.exists():
            time.sleep(1)
    _say("refresh stopped by the stop file")
