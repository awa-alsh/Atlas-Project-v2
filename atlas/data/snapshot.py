"""Coverage reports and the discovery/validation/holdout snapshot loader."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from atlas.atlas_core.splits import HOLDOUT_START, VALIDATION_START, HoldoutLocked, LeakageError, assert_discovery_path
from atlas.atlas_core.timealign import UTC
from atlas.data.store import read_manifest, verify_partition
from atlas.data.validate import classify_gaps, spread_quantiles
from atlas.hashing import content_hash


def coverage_report(clean: pd.DataFrame, quarantine_count: int, granularity: str) -> dict:
    gaps = classify_gaps(clean, granularity) if granularity in {"M1", "M5", "M15", "M30", "H1", "H4"} else pd.DataFrame(columns=["kind"])
    gap_counts = {} if gaps.empty else gaps["kind"].value_counts().to_dict()
    return {
        "rows": int(len(clean)),
        "start": None if clean.empty else str(clean["open_time_utc"].min()),
        "end": None if clean.empty else str(clean["open_time_utc"].max()),
        "quarantine": int(quarantine_count),
        "gaps": {str(k): int(v) for k, v in gap_counts.items()},
        "spread": spread_quantiles(clean),
    }


def dataset_hash(manifest: dict) -> str:
    body = {
        "schema_version": manifest.get("schema_version"),
        "partitions": sorted(manifest.get("partitions", []), key=lambda item: item.get("path", "")),
    }
    return content_hash(body)


def _year_of(path: Path) -> int | None:
    parts = path.parts
    for part in parts:
        if len(part) == 4 and part.isdigit():
            return int(part)
    return None


def load_snapshot(root: Path, mode: str, *, reader=pd.read_parquet, explicit_unlock: bool = False, access_log: Path | None = None):
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = read_manifest(manifest_path)
    frames = []
    opened = []
    if mode == "holdout" and not explicit_unlock:
        raise HoldoutLocked("holdout requires --explicit-unlock and is not opened by discovery")
    for record in manifest.get("partitions", []):
        path = root / record["path"]
        year = _year_of(path)
        if mode == "discovery":
            if year is not None and year >= VALIDATION_START.year:
                continue
            assert_discovery_path(path)
        elif mode == "validation":
            if year != 2024:
                continue
        elif mode == "holdout":
            if year is None or year < HOLDOUT_START.year:
                continue
        else:
            raise ValueError(f"unknown mode {mode}")
        if not verify_partition(root, record):
            raise LeakageError(f"partition checksum mismatch for {record['path']}")
        opened.append(str(path))
        frames.append(reader(path))
    if mode == "holdout":
        log_path = access_log or (root / "holdout_access.jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"mode": "holdout", "paths": opened, "manifest_hash": dataset_hash(manifest)}) + "\n")
    if not frames:
        return pd.DataFrame(), manifest, opened
    return pd.concat(frames, ignore_index=True), manifest, opened
