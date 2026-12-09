"""Full simulator output for one candidate, and a shortlist across slices.

Everything in a report is produced by `atlas.execution.simulate`:

- the replay of the candidate on the three discovery test windows (the score,
  drawdown, trade counts, years, financing and the M1 stop check);
- cost attribution, by re-simulating with one cost removed at a time;
- the 1.5x and 2x cost stress (wider quotes plus scaled slippage and financing);
- the same book with the 8% entry halt switched on;
- a bootstrap interval of the eligible-month returns;
- the 2011-2016 history, which the local search never scored. It is a
  diagnostic. It is not part of the score and it is not a gate.

The report also states how many scored hypotheses the candidate was chosen
from, and how large the best of that many books with no edge is expected to be.

Only pre-2024 candles are read.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

from atlas.atlas_core.metrics import SCORE_TARGET, block_bootstrap_geometric, expected_max_sharpe
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.version import DISCOVERY_SCORE_WARNING
from atlas.execution import SimConfig, widen_quotes
from atlas.local_research.evaluate import DiscoveryContext, candidate_from_payload

UTC = timezone.utc

# Earlier history in the same shape as the test windows: two years, two years, two years.
HISTORY_FOLDS = (
    Fold("h2011_2012", datetime(2010, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2011, 1, 1, tzinfo=UTC), datetime(2012, 12, 31, 23, 59, 59, tzinfo=UTC)),
    Fold("h2013_2014", datetime(2012, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2013, 1, 1, tzinfo=UTC), datetime(2014, 12, 31, 23, 59, 59, tzinfo=UTC)),
    Fold("h2015_2016", datetime(2014, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2015, 1, 1, tzinfo=UTC), datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC)),
)
HISTORY_NOTE = "Diagnostic on 2011-2016, which the local search never scored. Not part of the score. Not a gate."


def mid_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    """The same tape with bid and ask both set to the mid. Used only to show what the spread costs."""
    out = frame.copy()
    for field in ("o", "h", "l", "c"):
        mid = (frame[f"bid_{field}"].astype(float) + frame[f"ask_{field}"].astype(float)) / 2
        out[f"bid_{field}"] = mid
        out[f"ask_{field}"] = mid
    return out


def monthly_sharpe(returns) -> float | None:
    """Mean over standard deviation of the eligible-month returns."""
    values = [float(value) for value in returns if value is not None]
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    spread = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
    return None if spread == 0 else mean / spread


def multiple_testing(scored_in_slice: int, scored_total: int, returns) -> dict:
    """How many hypotheses the candidate was chosen from, and the size of a lucky best.

    `noise_best_sharpe` is the expected largest monthly Sharpe ratio among
    `scored_in_slice` independent books with no edge, each seen for the same
    number of months: sqrt(2 ln N) / sqrt(months). A candidate whose own monthly
    Sharpe is not clearly above it cannot be told apart from the luckiest of the
    books that were tried.
    """
    values = [value for value in returns if value is not None]
    months = len(values)
    noise = None if scored_in_slice < 2 or months < 2 else expected_max_sharpe(int(scored_in_slice)) / math.sqrt(months)
    own = monthly_sharpe(values)
    return {
        "scored_hypotheses_in_slice": int(scored_in_slice),
        "scored_hypotheses_total": int(scored_total),
        "eligible_months": months,
        "candidate_sharpe_per_month": own,
        "noise_best_sharpe": noise,
        "above_noise_best": None if own is None or noise is None else bool(own > noise),
    }


def scored_counts(ledger_path: Path, slice_key: str) -> tuple[int, int]:
    """Scored hypotheses in one slice and in the whole ledger. The ledger is opened without write access."""
    import sqlite3

    conn = sqlite3.connect(f"file:{Path(ledger_path).resolve().as_posix()}?mode=ro", uri=True)
    try:
        in_slice = conn.execute("SELECT COUNT(*) FROM trials WHERE status='COMPLETE' AND score IS NOT NULL AND slice_key=?", (slice_key,)).fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM trials WHERE status='COMPLETE' AND score IS NOT NULL").fetchone()[0]
    finally:
        conn.close()
    return int(in_slice), int(total)


def _brief(payload: dict) -> dict:
    return {
        "score": payload["score"],
        "status": payload["status"],
        "max_drawdown": payload["max_drawdown"],
        "closed_trades": payload["closed_trades"],
        "fold_geometric_monthly": {fold["fold_id"]: fold["geometric_monthly"] for fold in payload["folds"]},
        "fold_trades": {fold["fold_id"]: fold["closed_trades"] for fold in payload["folds"]},
        "reasons": payload["reasons"],
    }


class ReportBuilder:
    """Loads the tapes once and reports any number of candidates on them."""

    def __init__(self, parquet_root: Path, timeframes, *, stress: bool = True, history: bool = True):
        timeframes = tuple(dict.fromkeys(("M5", *timeframes)))
        self.context = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=timeframes)
        config = self.context.config
        self.without_slippage = self.context.variant(config=replace(config, slippage_pips=Decimal("0")))
        # The schedule is taken off the tapes and the constant rates set to zero: no financing at all.
        self.without_financing = self.context.variant(config=replace(config, financing_long_annual=Decimal("0"), financing_short_annual=Decimal("0")), drop_financing=True)
        self.at_mid = self.context.variant(transform=mid_quotes)
        self.halted = self.context.variant(config=replace(config, max_drawdown=SimConfig().max_drawdown))
        self.stressed = {}
        if stress:
            for label, factor in (("1.5x", Decimal("1.5")), ("2x", Decimal("2"))):
                self.stressed[label] = self.context.variant(
                    config=replace(config, cost_multiplier=factor),
                    transform=lambda frame, factor=factor: widen_quotes(frame, factor),
                )
        self.history = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=timeframes, folds=HISTORY_FOLDS) if history else None

    def build(self, payload: dict, *, keep_trades: bool = True) -> dict:
        """Replay a stored candidate and attach cost, stress and history diagnostics."""
        candidate = candidate_from_payload(payload)
        replay = self.context.evaluate(candidate, keep_trades=True)
        trades = replay.pop("trades")
        report = {
            "warning": DISCOVERY_SCORE_WARNING,
            "candidate": candidate,
            "replay": replay,
            "replay_matches_ledger": None
            if "score" not in payload
            else bool(payload.get("score") == replay["score"] and payload.get("closed_trades") == replay["closed_trades"] and payload.get("max_drawdown") == replay["max_drawdown"]),
            "meets_target": bool(replay["qualified"] and replay["score"] is not None and replay["score"] >= SCORE_TARGET),
        }
        pooled = [value for fold in replay["folds"] for value in fold["monthly_returns"]]
        report["eligible_month_returns"] = {fold["fold_id"]: dict(zip(fold["eligible_months"], fold["monthly_returns"])) for fold in replay["folds"]}
        report["positive_months"] = sum(1 for value in pooled if value is not None and value > 0)
        report["months"] = len(pooled)
        report["bootstrap_monthly"] = block_bootstrap_geometric(pooled, block=1, draws=2000, seed=0)

        config = self.context.config
        units = sum(fold["units_traded"] for fold in replay["folds"])
        report["costs"] = {
            "financing_usd": str(sum(Decimal(fold["financing"]) for fold in replay["folds"])),
            "fees_usd": str(sum(Decimal(fold["fees"]) for fold in replay["folds"])),
            "slippage_pips_per_fill": str(config.slippage_pips),
            "units_traded": units,
            # 0.1 pip against the trade on the entry and on the exit of every unit.
            "slippage_usd": str(Decimal(units) * 2 * config.slippage_pips * config.pip_size),
            "score_without_slippage": self.without_slippage.evaluate(candidate)["score"],
            "score_without_financing": self.without_financing.evaluate(candidate)["score"],
            "score_at_mid_quotes": self.at_mid.evaluate(candidate)["score"],
        }
        halted = self.halted.evaluate(candidate)
        report["with_8pct_entry_halt"] = {
            **_brief(halted),
            "same_as_unhalted": bool(halted["score"] == replay["score"] and halted["closed_trades"] == replay["closed_trades"]),
        }
        if self.stressed:
            report["stress"] = {}
            for label, context in self.stressed.items():
                brief = _brief(context.evaluate(candidate))
                values = brief["fold_geometric_monthly"].values()
                brief["every_fold_positive"] = bool(len(brief["fold_geometric_monthly"]) == len(context.folds) and all(value is not None and value > 0 for value in values))
                report["stress"][label] = brief
            report["stress_pass_1_5x"] = report["stress"]["1.5x"]["every_fold_positive"]
        if self.history is not None:
            report["history_2011_2016"] = {**_brief(self.history.evaluate(candidate)), "note": HISTORY_NOTE}
        if keep_trades:
            report["trades"] = trades
        return report


def candidate_report(parquet_root: Path, payload: dict, *, stress: bool = True, history: bool = True) -> dict:
    """One candidate, with the tapes loaded just for it."""
    return ReportBuilder(parquet_root, (payload["timeframe"],), stress=stress, history=history).build(payload)


def shortlist_row(report: dict) -> dict:
    """The few numbers of a report that decide whether a candidate is worth freezing."""
    replay = report["replay"]
    row = {
        "slice": replay["slice"],
        "candidate_hash": replay["candidate_hash"],
        "timeframe": replay["timeframe"],
        "family": replay["family"],
        "params": replay["params"],
        "exit": f"{replay['stop_pips']}p stop, {replay['reward_risk']}:1, {replay['hold']}m, {replay['direction']}",
        "score": replay["score"],
        "qualified": replay["qualified"],
        "meets_target": report["meets_target"],
        "max_drawdown": replay["max_drawdown"],
        "closed_trades": replay["closed_trades"],
        "positive_months": f"{report['positive_months']}/{report['months']}",
        "m1_unresolved": (replay["m1"] or {}).get("unresolved"),
        "replay_matches_ledger": report["replay_matches_ledger"],
    }
    if "multiple_testing" in report:
        row["scored_in_slice"] = report["multiple_testing"]["scored_hypotheses_in_slice"]
        row["sharpe_per_month"] = report["multiple_testing"]["candidate_sharpe_per_month"]
        row["noise_best_sharpe"] = report["multiple_testing"]["noise_best_sharpe"]
        row["above_noise_best"] = report["multiple_testing"]["above_noise_best"]
    if "stress" in report:
        row["score_at_1_5x_costs"] = report["stress"]["1.5x"]["score"]
        row["stress_pass_1_5x"] = report["stress_pass_1_5x"]
    if "history_2011_2016" in report:
        row["history_score_2011_2016"] = report["history_2011_2016"]["score"]
        row["history_folds_positive"] = sum(1 for value in report["history_2011_2016"]["fold_geometric_monthly"].values() if value is not None and value > 0)
    return row
