"""Does a search space hold anything that lasts? Read from a discovery ledger.

For every trial the search made without tuning (coverage and exploration), the
result per trade in the first two test windows (2017-2020) is set beside the
result per trade in the third (2021-2023). If the space holds a real edge, the
early winners are still ahead later. If the early winners end up level with the
average trial, the search is climbing noise and more of it finds nothing.

Refined trials are left out: the search picked them on the whole 2017-2023
score, so they cannot show whether an early result lasts.

Read-only. Pre-2024 results only.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.policy import DISCOVERY_CONFIG

# Rough cost of one round trip in pips: the usual spread plus 0.1 pip slippage each way.
# Used only to show a result per trade with costs added back. It is an estimate.
COST_PIPS = 1.5
MIN_EARLIER_TRADES = 40
MIN_LATER_TRADES = 30
GROUPS = (("top 1%", 0.99, 1.01), ("top 10%", 0.90, 1.01), ("middle 80%", 0.10, 0.90), ("bottom 10%", -0.01, 0.10))


def load_unselected(ledger_path: Path) -> pd.DataFrame:
    """One row per untuned, scored trial: result per trade (in multiples of the risk) earlier and later."""
    risk = float(DISCOVERY_CONFIG.risk_fraction)
    conn = sqlite3.connect(f"file:{Path(ledger_path).resolve().as_posix()}?mode=ro", uri=True)
    rows = []
    try:
        query = "SELECT slice_key, fold_metrics_json FROM trials WHERE status='COMPLETE' AND score IS NOT NULL AND origin IN ('coverage','explore')"
        for slice_key, body in conn.execute(query):
            payload = json.loads(body)
            folds = payload.get("folds") or []
            if len(folds) != 3:
                continue
            earlier_trades = folds[0]["closed_trades"] + folds[1]["closed_trades"]
            later_trades = folds[2]["closed_trades"]
            if earlier_trades < MIN_EARLIER_TRADES or later_trades < MIN_LATER_TRADES:
                continue
            earlier = [value for fold in folds[:2] for value in fold["monthly_returns"]]
            later = list(folds[2]["monthly_returns"])
            if any(value is None for value in earlier + later):
                continue
            cost = COST_PIPS / payload["stop_pips"]
            net_earlier = sum(earlier) / earlier_trades / risk
            net_later = sum(later) / later_trades / risk
            rows.append((slice_key, slice_key.split(":")[0], payload["timeframe"], payload["stop_pips"], cost, net_earlier, net_later, net_earlier + cost, net_later + cost))
    finally:
        conn.close()
    return pd.DataFrame(rows, columns=["slice", "kind", "timeframe", "stop_pips", "cost", "net_earlier", "net_later", "gross_earlier", "gross_later"])


def persistence_table(frame: pd.DataFrame) -> dict:
    """Trials ranked inside their slice by the earlier result before costs, and what each group did later."""
    out = {}
    for kind, part in frame.groupby("kind"):
        if len(part) < 100:
            continue
        rank = part.groupby("slice")["gross_earlier"].rank(pct=True)
        later_rank = part.groupby("slice")["gross_later"].rank(pct=True)
        groups = {}
        for label, low, high in GROUPS:
            sub = part[(rank >= low) & (rank < high)]
            if len(sub) == 0:
                continue
            groups[label] = {
                "trials": int(len(sub)),
                "earlier_before_costs": float(sub["gross_earlier"].mean()),
                "later_before_costs": float(sub["gross_later"].mean()),
                "later_after_costs": float(sub["net_later"].mean()),
                "share_profitable_later": float((sub["net_later"] > 0).mean()),
            }
        out[kind] = {
            "trials": int(len(part)),
            "average_cost_per_trade": float(part["cost"].mean()),
            "rank_correlation": float(np.corrcoef(rank, later_rank)[0, 1]),
            "groups": groups,
        }
    by_stop = frame.groupby("stop_pips").agg(trials=("net_later", "size"), cost=("cost", "mean"), later_after_costs=("net_later", "mean"), share_profitable_later=("net_later", lambda values: float((values > 0).mean())))
    out["by_stop_pips"] = {int(stop): {key: float(value) for key, value in row.items()} for stop, row in by_stop.iterrows()}
    return out


def persistence_report(ledger_path: Path) -> dict:
    frame = load_unselected(ledger_path)
    return {
        "ledger": str(ledger_path),
        "unit": "result per trade in multiples of the amount risked (R); earlier = 2017-2020, later = 2021-2023",
        "cost_estimate_pips": COST_PIPS,
        "trials": int(len(frame)),
        **persistence_table(frame),
    }


def describe(report: dict) -> list:
    """The report as a few plain lines."""
    lines = [f"{report['trials']} untuned trials with enough trades. R = result per trade in multiples of the risk."]
    for kind in ("month", "weekday", "general", "session", "hour"):
        block = report.get(kind)
        if not block:
            continue
        lines.append(f"{kind} models ({block['trials']} trials, cost about {block['average_cost_per_trade']:.3f}R a trade):")
        for label, group in block["groups"].items():
            lines.append(
                f"  {label:11} by 2017-2020: {group['earlier_before_costs']:+.3f}R then -> 2021-2023 {group['later_before_costs']:+.3f}R before costs, "
                f"{group['later_after_costs']:+.3f}R after; {group['share_profitable_later'] * 100:.1f}% profitable later"
            )
    return lines
