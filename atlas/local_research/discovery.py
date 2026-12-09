"""Discovery data access and the fixed M5 baselines.

Only candle files at or before 2023 are opened. 2024 and 2025 partitions are
never listed, read or sized. M1 is not a strategy timeframe; it is loaded only
as EUR_USD bid lows and ask highs for stop verification.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from atlas.atlas_core.splits import DEFAULT_FOLDS, DISCOVERY_END, VALIDATION_START
from atlas.atlas_core.stops import price_ticks
from atlas.atlas_core.timealign import ns
from atlas.atlas_core.version import DISCOVERY_SCORE_WARNING, EVALUATOR_VERSION, NO_QUALIFIED_MODEL
from atlas.validation.selector import select_candidate

UTC = timezone.utc
PRICE_COLUMNS = ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c")

# A fixed first grid. Parameters are not chosen from 2024 or 2025.
BASELINES = (
    ("momentum", {"lookback": 12, "threshold_pips": 2}),
    ("momentum", {"lookback": 48, "threshold_pips": 5}),
    ("ma_trend", {"fast": 12, "slow": 48}),
    ("ma_trend", {"fast": 24, "slow": 96}),
    ("breakout", {"lookback": 24}),
    ("breakout", {"lookback": 48}),
    ("mean_reversion", {"lookback": 24, "z": 2}),
    ("rsi", {"period": 14, "low": 30, "high": 70}),
    ("vol_bands", {"period": 20, "k": 2}),
)


def discovery_files(parquet_root: Path, instrument: str, granularity: str, start_year: int | None = None) -> list[Path]:
    """List candle files at or before 2023. Later year folders are not opened."""
    base = Path(parquet_root) / instrument / granularity
    if not base.exists():
        raise FileNotFoundError(f"no {instrument} {granularity} candles under {base}")
    chosen = []
    for year_dir in sorted(path for path in base.iterdir() if path.is_dir()):
        if not year_dir.name.isdigit():
            continue
        year = int(year_dir.name)
        if year >= VALIDATION_START.year:
            continue
        if start_year is not None and year < start_year:
            continue
        chosen.extend(sorted(year_dir.rglob("*.parquet")))
    if not chosen:
        raise FileNotFoundError(f"no discovery files for {instrument} {granularity}")
    return chosen


def read_candle_files(files) -> pd.DataFrame:
    """Completed candles of the given files with numeric prices, oldest first.

    This reads whatever it is given. Which years may be opened is decided by
    the caller: `discovery_files` for discovery, the validation loader for 2024 on.
    """
    columns = ["open_time_utc", "close_time_utc", "complete", *PRICE_COLUMNS]
    frame = ds.dataset([str(path) for path in files], format="parquet").to_table(columns=columns).to_pandas()
    frame = frame[frame["complete"].fillna(True)]
    frame = frame.rename(columns={"open_time_utc": "open_time", "close_time_utc": "close_time"})
    for column in PRICE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=list(PRICE_COLUMNS))
    return frame.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)


def load_discovery_tape(
    parquet_root: Path,
    instrument: str = "EUR_USD",
    granularity: str = "M5",
    start_year: int | None = None,
) -> pd.DataFrame:
    """Completed pre-2024 candles of a research timeframe, oldest first."""
    if granularity == "M1":
        raise ValueError("M1 cannot be loaded as a discovery strategy tape")
    files = discovery_files(parquet_root, instrument, granularity, start_year)
    frame = read_candle_files(files)
    frame = frame[frame["close_time"] <= pd.Timestamp(DISCOVERY_END)].reset_index(drop=True)
    if frame.empty or frame["close_time"].max() >= pd.Timestamp(VALIDATION_START):
        raise ValueError("discovery tape is empty or contains a 2024 timestamp")
    return frame


def load_m1_stop_index(parquet_root: Path, start_year: int | None = None, instrument: str = "EUR_USD"):
    """M1 open times (ns), bid lows and ask highs (integer price ticks) of one pair.

    Used only to verify stops. Years from 2024 on are not opened.
    """
    files = discovery_files(parquet_root, instrument, "M1", start_year)
    table = ds.dataset([str(path) for path in files], format="parquet").to_table(columns=["open_time_utc", "bid_l", "ask_h"])
    frame = table.to_pandas()
    times = pd.to_datetime(frame["open_time_utc"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    bid_l = pd.to_numeric(frame["bid_l"], errors="coerce").to_numpy(dtype="float64")
    ask_h = pd.to_numeric(frame["ask_h"], errors="coerce").to_numpy(dtype="float64")
    good = np.isfinite(bid_l) & np.isfinite(ask_h) & (times < ns(VALIDATION_START))
    times, bid_l, ask_h = times[good], bid_l[good], ask_h[good]
    order = np.argsort(times, kind="mergesort")
    return times[order], price_ticks(bid_l[order]), price_ticks(ask_h[order])


def attach_cross_market(tape: pd.DataFrame, gbp: pd.DataFrame, eur_gbp: pd.DataFrame, tolerance: pd.Timedelta | None = None) -> pd.DataFrame:
    """Add GBP_USD and EUR_GBP columns as of each EUR_USD bar close. Later bars are not used.

    `gu_mid` and `eg_mid` are completed mid closes, (bid + ask) / 2, as the
    triangle definition in section 9.2 requires. `gu_low` and `gu_high` are bid
    extremes for the SMT comparison. A value older than `tolerance` (two bars by
    default) is left missing rather than carried forward.
    """
    from atlas.atlas_core.features import triangle_residual

    base = tape.sort_values("close_time").reset_index(drop=True)
    if tolerance is None:
        tolerance = 2 * (base["close_time"] - base["open_time"]).median()
    for name, other in (("gu", gbp), ("eg", eur_gbp)):
        right = other.sort_values("close_time")[["close_time", "bid_c", "ask_c", "bid_h", "bid_l"]].copy()
        right[f"{name}_mid"] = (right["bid_c"].astype(float) + right["ask_c"].astype(float)) / 2
        right = right.rename(columns={"bid_h": f"{name}_high", "bid_l": f"{name}_low"}).drop(columns=["bid_c", "ask_c"])
        base = pd.merge_asof(base, right, on="close_time", direction="backward", tolerance=pd.Timedelta(tolerance))
    eu_mid = (base["bid_c"].astype(float) + base["ask_c"].astype(float)) / 2
    base["triangle_residual"] = triangle_residual(
        eu_mid.to_numpy(), base["gu_mid"].to_numpy(dtype=float), base["eg_mid"].to_numpy(dtype=float)
    )
    return base


def discovery_data_hash(parquet_root: Path, timeframes=("M5", "M15", "M30", "H1", "H4", "D")) -> str:
    """Hash of the names and sizes of every pre-2024 file the search can read."""
    from atlas.hashing import sha256_text

    parquet_root = Path(parquet_root)
    wanted = [(instrument, timeframe) for instrument in ("EUR_USD", "GBP_USD", "EUR_GBP") for timeframe in timeframes]
    wanted.append(("EUR_USD", "M1"))
    lines = []
    for instrument, timeframe in wanted:
        try:
            files = discovery_files(parquet_root, instrument, timeframe)
        except FileNotFoundError:
            continue
        lines.extend(f"{path.relative_to(parquet_root).as_posix()}:{path.stat().st_size}" for path in files)
    return sha256_text("\n".join(sorted(lines)))


def _slice_fold(tape: pd.DataFrame, test_start: datetime, test_end: datetime, tail_days: int = 3) -> pd.DataFrame:
    """Bars of one test window, with 20 days before it and `tail_days` after it.

    Orders are only decided inside the window. The tail lets a position opened
    on the last day run to its own exit. The tape never reaches 2024.
    """
    start = pd.Timestamp(test_start - timedelta(days=20))
    end = pd.Timestamp(test_end + timedelta(days=tail_days))
    part = tape[(tape["open_time"] >= start) & (tape["open_time"] <= end)].reset_index(drop=True)
    return part


def run_m5_baselines(snapshot: Path, *, trials: int | None = None, out_dir: Path | None = None) -> dict:
    """Score the fixed all-hours M5 baselines with the same evaluation as the search.

    Each baseline runs through `DiscoveryContext.evaluate`, so it gets the single
    discovery score, the written gates and the M1 stop check. Nothing is tuned.
    """
    from atlas.local_research.evaluate import DiscoveryContext, make_candidate
    from atlas.atlas_core.metrics import OBJECTIVE_ID

    snapshot = Path(snapshot)
    parquet_root = snapshot / "parquet" if (snapshot / "parquet").exists() else snapshot
    out_dir = Path(out_dir) if out_dir is not None else Path("research") / "discovery"
    out_dir.mkdir(parents=True, exist_ok=True)
    context = DiscoveryContext.from_snapshot(parquet_root, timeframes=("M5",))
    candidates = list(BASELINES if trials is None else BASELINES[:trials])
    rows = []
    for family, params in candidates:
        candidate = make_candidate(family, "M5", params, None, stop_pips=10, reward_risk="1.5", hold=240)
        payload = context.evaluate(candidate)
        payload["strategy_id"] = payload["candidate_hash"]
        rows.append(payload)
        print(
            f"{family} {params} status={payload['status']} score={payload['score']} "
            f"dd={payload['max_drawdown']} trades={payload['closed_trades']}",
            flush=True,
        )
    choice = select_candidate(
        [
            {
                "qualified": row["qualified"],
                "selection_score": row["selection_score"],
                "max_drawdown": row["max_drawdown"],
                "strategy_id": row["strategy_id"],
            }
            for row in rows
        ]
    )
    report = {
        "milestone": "G",
        "evaluator_version": EVALUATOR_VERSION,
        "objective": OBJECTIVE_ID,
        "cost_model": context.cost_model,
        "timeframe": "M5",
        "instrument": "EUR_USD",
        "discovery_end": DISCOVERY_END.isoformat(),
        "folds": [fold.fold_id for fold in DEFAULT_FOLDS],
        "hypotheses": len(candidates),
        "warning": DISCOVERY_SCORE_WARNING,
        "selection": {
            "status": choice.status,
            "strategy_id": choice.strategy_id,
            "rank": choice.rank,
            "max_drawdown": choice.max_drawdown,
        },
        "candidates": rows,
        "token_if_none": NO_QUALIFIED_MODEL,
        "generated_utc": datetime.now(UTC).isoformat(),
    }
    (out_dir / "m5_baseline_report_v15.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
