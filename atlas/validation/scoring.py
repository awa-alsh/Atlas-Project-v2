"""Validation score on 2024 onward (ATLAS_MASTER_SPEC.md V1.5.2).

A validation score is the discovery score formula applied to years the search
never picked on: 1 January 2024 to the end of the last complete calendar month
in the snapshot. Same simulator, same cost model, same eligible-month rule, same
trade floor, one continuous run from 10,000 USD.

Rules this module keeps:

- The search never imports it, and the discovery loaders still refuse 2024.
  Only this module opens a candle file from 2024 on.
- Every such opening, and every candidate validated, is appended to
  `research/validation/access_log.jsonl`.
- A candidate is validated once. The stored result is returned after that.
- Nothing here feeds back into the search. A validation number is a report,
  never a rank.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from atlas.atlas_core.instruments import assert_research_timeframe
from atlas.atlas_core.metrics import INSUFFICIENT_EVIDENCE, OBJECTIVE_ID
from atlas.atlas_core.policy import DISCOVERY_CONFIG, validation_financing
from atlas.atlas_core.splits import DISCOVERY_END, VALIDATION_START, Fold
from atlas.atlas_core.stops import price_ticks
from atlas.atlas_core.version import EVALUATOR_VERSION
from atlas.local_research.discovery import attach_cross_market, read_candle_files
from atlas.local_research.evaluate import DiscoveryContext, candidate_from_payload

UTC = timezone.utc
PASSED = "PASSED"
FAILED = "FAILED"
NOT_ENOUGH_TRADES = "NOT_ENOUGH_TRADES"
DEFAULT_DIR = Path("research") / "validation"
ACCESS_LOG = "access_log.jsonl"
SCORES_FILE = "validation_scores.json"
# First year loaded for each timeframe, so that 3,000 completed bars precede 2024.
WARMUP_START_YEAR = {"M5": 2023, "M15": 2023, "M30": 2023, "H1": 2023, "H4": 2021, "D": None}


def log_access(log_path: Path | None, record: dict) -> None:
    """Append one line to the access log. Every look at 2024-or-later data leaves a line."""
    if log_path is None:
        return
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"utc": datetime.now(UTC).isoformat(), **record}) + "\n")


def _year_files(parquet_root: Path, instrument: str, granularity: str, start_year: int | None):
    base = Path(parquet_root) / instrument / granularity
    if not base.exists():
        raise FileNotFoundError(f"no {instrument} {granularity} candles under {base}")
    files = []
    years = []
    for year_dir in sorted(path for path in base.iterdir() if path.is_dir() and path.name.isdigit()):
        year = int(year_dir.name)
        if start_year is not None and year < start_year:
            continue
        found = sorted(year_dir.rglob("*.parquet"))
        if found:
            files.extend(found)
            years.append(year)
    if not files:
        raise FileNotFoundError(f"no candle files for {instrument} {granularity} from {start_year}")
    return files, years


def load_validation_tape(parquet_root: Path, instrument: str, granularity: str, *, start_year: int | None, log_path: Path | None) -> pd.DataFrame:
    """Completed candles from `start_year` to the newest file, 2024 and later included. Logged."""
    if granularity == "M1":
        raise ValueError("M1 is not a strategy tape; use load_validation_m1 for stop verification")
    files, years = _year_files(parquet_root, instrument, granularity, start_year)
    log_access(log_path, {"event": "open_candles", "instrument": instrument, "granularity": granularity, "years_from_2024": [year for year in years if year >= VALIDATION_START.year], "files": len(files)})
    return read_candle_files(files)


def load_validation_m1(parquet_root: Path, *, start_year: int, log_path: Path | None, instrument: str = "EUR_USD"):
    """One pair's M1 open times, bid lows and ask highs for stop verification on the validation years. Logged."""
    files, years = _year_files(parquet_root, instrument, "M1", start_year)
    log_access(log_path, {"event": "open_candles", "instrument": instrument, "granularity": "M1", "years_from_2024": [year for year in years if year >= VALIDATION_START.year], "files": len(files)})
    frame = ds.dataset([str(path) for path in files], format="parquet").to_table(columns=["open_time_utc", "bid_l", "ask_h"]).to_pandas()
    times = pd.to_datetime(frame["open_time_utc"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    bid_l = pd.to_numeric(frame["bid_l"], errors="coerce").to_numpy(dtype="float64")
    ask_h = pd.to_numeric(frame["ask_h"], errors="coerce").to_numpy(dtype="float64")
    good = np.isfinite(bid_l) & np.isfinite(ask_h)
    times, bid_l, ask_h = times[good], bid_l[good], ask_h[good]
    order = np.argsort(times, kind="mergesort")
    return times[order], price_ticks(bid_l[order]), price_ticks(ask_h[order])


def validation_window_end(frame: pd.DataFrame) -> datetime:
    """Last second of the last complete calendar month on a tape.

    The month that holds the newest bar is treated as incomplete, so every
    month in the window is a whole month.
    """
    last = pd.Timestamp(frame["close_time"].max()).to_pydatetime().astimezone(UTC)
    end = datetime(last.year, last.month, 1, tzinfo=UTC) - timedelta(seconds=1)
    if end < VALIDATION_START:
        raise ValueError("the snapshot holds no complete month from 2024 on")
    return end


def validation_fold(end: datetime) -> Fold:
    return Fold("v2024_on", DISCOVERY_END, VALIDATION_START, end)


def validation_context(parquet_root: Path, timeframes, *, log_path: Path | None, instrument: str = "EUR_USD", financing=None) -> DiscoveryContext:
    """One pair's tapes for the validation window. The window is one fold, simulated as one continuous run.

    `financing` is the schedule to charge; left out, it is the project's own
    schedule with its rows from 2024 on (spec V2.0.4).
    """
    from atlas.atlas_core.features import triangle_residual
    from atlas.atlas_core.instruments import assert_simulated_instrument

    assert_simulated_instrument(instrument)
    partner = {"EUR_USD": "GBP_USD", "GBP_USD": "EUR_USD"}[instrument]
    parquet_root = Path(parquet_root)
    timeframes = tuple(dict.fromkeys(("M5", *[assert_research_timeframe(name) for name in timeframes])))
    execution = load_validation_tape(parquet_root, instrument, "M5", start_year=WARMUP_START_YEAR["M5"], log_path=log_path)
    end = validation_window_end(execution)
    signal_frames = {}
    for timeframe in timeframes:
        start_year = WARMUP_START_YEAR[timeframe]
        base = execution if timeframe == "M5" else load_validation_tape(parquet_root, instrument, timeframe, start_year=start_year, log_path=log_path)
        try:
            gbp = load_validation_tape(parquet_root, partner, timeframe, start_year=start_year, log_path=log_path)
            eur_gbp = load_validation_tape(parquet_root, "EUR_GBP", timeframe, start_year=start_year, log_path=log_path)
        except FileNotFoundError:
            signal_frames[timeframe] = base
        else:
            frame = attach_cross_market(base, gbp, eur_gbp)
            if instrument == "GBP_USD":
                # The same sign convention as the discovery context of this pair.
                own_mid = (frame["bid_c"].astype(float) + frame["ask_c"].astype(float)) / 2
                frame["triangle_residual"] = -triangle_residual(frame["gu_mid"].to_numpy(dtype=float), own_mid.to_numpy(), frame["eg_mid"].to_numpy(dtype=float))
            signal_frames[timeframe] = frame
    try:
        m1 = load_validation_m1(parquet_root, start_year=WARMUP_START_YEAR["M5"], log_path=log_path, instrument=instrument)
    except FileNotFoundError:
        m1 = None
    # The same financing schedule as discovery, with its rows from 2024 on. Only this process loads those rows.
    if financing is None:
        financing = validation_financing()
    return DiscoveryContext(signal_frames, execution, m1=m1, folds=(validation_fold(end),), config=DISCOVERY_CONFIG, instrument=instrument, financing=financing)


def validation_status(result: dict) -> str:
    """PASSED, FAILED or NOT_ENOUGH_TRADES for one evaluated candidate (spec V1.5.2)."""
    reasons = result.get("reasons") or []
    if "ruin" in reasons:
        return FAILED
    if result.get("status") == INSUFFICIENT_EVIDENCE or result.get("score") is None:
        return NOT_ENOUGH_TRADES
    unresolved = (result.get("m1") or {}).get("unresolved")
    if result["score"] > 0 and unresolved == 0:
        return PASSED
    return FAILED


class ValidationScorer:
    """Validates a candidate once and remembers the result."""

    def __init__(self, context: DiscoveryContext, out_dir: Path = DEFAULT_DIR):
        if len(context.folds) != 1 or context.folds[0].test_start < VALIDATION_START:
            raise ValueError("a validation context is one fold that starts at or after 1 January 2024")
        self.context = context
        self.out_dir = Path(out_dir)
        self.log_path = self.out_dir / ACCESS_LOG
        fold = context.folds[0]
        self.identity = {
            "objective": OBJECTIVE_ID,
            "cost_model": context.cost_model,
            "evaluator": EVALUATOR_VERSION,
            "window_start": fold.test_start.isoformat(),
            "window_end": fold.test_end.isoformat(),
        }
        # EUR_USD keeps the identity and the file it has had since V1.5.2. Another pair has its own.
        if context.instrument != "EUR_USD":
            self.identity["instrument"] = context.instrument
        self.scores: dict[str, dict] = {}
        self._load()

    @classmethod
    def from_snapshot(cls, parquet_root: Path, timeframes, *, out_dir: Path = DEFAULT_DIR, instrument: str = "EUR_USD", financing=None) -> "ValidationScorer":
        out_dir = Path(out_dir)
        context = validation_context(parquet_root, timeframes, log_path=out_dir / ACCESS_LOG, instrument=instrument, financing=financing)
        return cls(context, out_dir)

    @property
    def path(self) -> Path:
        if self.context.instrument == "EUR_USD":
            return self.out_dir / SCORES_FILE
        return self.out_dir / f"validation_scores_{self.context.instrument}.json"

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            body = json.loads(self.path.read_text(encoding="utf-8"))
        except ValueError:
            body = {}
        if body.get("identity") == self.identity:
            self.scores = dict(body.get("scores") or {})
            return
        # Results from another window, cost model or evaluator are kept, not mixed in.
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.path.replace(self.path.with_name(f"validation_scores.before_{stamp}.json"))

    def _save(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps({"identity": self.identity, "scores": self.scores}, indent=1), encoding="utf-8")
        os.replace(temporary, self.path)

    def validated(self) -> int:
        """How many candidates have been validated so far. Reports state this number."""
        return len(self.scores)

    def score(self, payload: dict) -> dict:
        """Validation result of a stored candidate. Computed on the first call only."""
        key = payload["candidate_hash"]
        if key in self.scores:
            return self.scores[key]
        candidate = candidate_from_payload(payload)
        if candidate["candidate_hash"] != key:
            raise ValueError("stored payload does not rebuild to its own candidate hash")
        result = self.context.evaluate(candidate)
        fold = result["folds"][0] if result["folds"] else {}
        returns = fold.get("monthly_returns") or []
        status = validation_status(result)
        record = {
            "candidate_hash": key,
            "slice": result["slice"],
            "timeframe": result["timeframe"],
            "family": result["family"],
            "window_start": self.identity["window_start"],
            "window_end": self.identity["window_end"],
            "discovery_score": payload.get("score"),
            "validation_score": result["score"] if status != NOT_ENOUGH_TRADES else None,
            "status": status,
            "months": len(returns),
            "positive_months": sum(1 for value in returns if value is not None and value > 0),
            "monthly_returns": dict(zip(fold.get("eligible_months") or [], returns)),
            "closed_trades": result["closed_trades"],
            "trades_by_year": fold.get("trades_by_year"),
            "trade_floor_by_year": fold.get("trade_floor_by_year"),
            "max_drawdown": result["max_drawdown"],
            "m1_unresolved": (result.get("m1") or {}).get("unresolved"),
            "reasons": result["reasons"],
            "validated_utc": datetime.now(UTC).isoformat(),
        }
        self.scores[key] = record
        self._save()
        log_access(self.log_path, {"event": "validate", "candidate_hash": key, "slice": record["slice"], "status": status, "validation_score": record["validation_score"], "validated_so_far": len(self.scores)})
        return record
