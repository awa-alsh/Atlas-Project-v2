"""Aggregate M1 independently per price series and compare with native candles.

Native candles stay authoritative when higher_tf_policy is native. Aggregation
is a reconciliation tool. Bid highs are never crossed with ask lows.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd

POLICY_NATIVE = "native"
POLICY_M1 = "m1_aggregated"


def aggregate(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    work = frame.copy()
    work["open_time_utc"] = pd.to_datetime(work["open_time_utc"], utc=True)
    work = work.sort_values("open_time_utc")
    if target == "H1":
        bucket = work["open_time_utc"].dt.floor("1h")
    elif target == "M5":
        bucket = work["open_time_utc"].dt.floor("5min")
    elif target == "M15":
        bucket = work["open_time_utc"].dt.floor("15min")
    elif target == "M30":
        bucket = work["open_time_utc"].dt.floor("30min")
    else:
        raise ValueError(f"aggregation target {target} is not in the fixed intraday map")
    rows = []
    for stamp, group in work.groupby(bucket, sort=True):
        row = {
            "instrument": group["instrument"].iloc[0],
            "granularity": target,
            "open_time_utc": stamp,
            "close_time_utc": group["close_time_utc"].iloc[-1],
            "complete": bool(group["complete"].all()) if "complete" in group else True,
            "volume": int(pd.to_numeric(group["volume"]).sum()) if "volume" in group else 0,
            "source": "m1_aggregated",
        }
        for side in ("bid", "ask", "mid"):
            row[f"{side}_o"] = group[f"{side}_o"].iloc[0]
            row[f"{side}_h"] = str(max(Decimal(str(v)) for v in group[f"{side}_h"]))
            row[f"{side}_l"] = str(min(Decimal(str(v)) for v in group[f"{side}_l"]))
            row[f"{side}_c"] = group[f"{side}_c"].iloc[-1]
        rows.append(row)
    return pd.DataFrame(rows)


def reconcile(native: pd.DataFrame, aggregated: pd.DataFrame) -> dict:
    if native.empty or aggregated.empty:
        return {"compared": 0, "mismatches": 0, "max_abs_close_diff": None, "policy": POLICY_NATIVE}
    left = native.copy()
    right = aggregated.copy()
    left["open_time_utc"] = pd.to_datetime(left["open_time_utc"], utc=True)
    right["open_time_utc"] = pd.to_datetime(right["open_time_utc"], utc=True)
    merged = left.merge(right, on="open_time_utc", suffixes=("_native", "_agg"))
    if merged.empty:
        return {"compared": 0, "mismatches": 0, "max_abs_close_diff": None, "policy": POLICY_NATIVE}
    diffs = (merged["bid_c_native"].map(lambda v: Decimal(str(v))) - merged["bid_c_agg"].map(lambda v: Decimal(str(v)))).abs()
    mismatches = int((diffs > 0).sum())
    return {
        "compared": int(len(merged)),
        "mismatches": mismatches,
        "max_abs_close_diff": str(max(diffs)),
        "policy": POLICY_NATIVE,
        "note": "native candles are kept; aggregation is diagnostic unless policy is m1_aggregated",
    }
