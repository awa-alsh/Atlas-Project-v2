"""Atomic snapshot storage. Frozen snapshots are never mutated in place."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd

from atlas.hashing import canonical_json, sha256_bytes, sha256_text

SCHEMA_VERSION = "1.1"


class FrozenSnapshotError(RuntimeError):
    pass


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(min(2.0, 0.25 * (attempt + 1)))


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_parquet(path: Path, frame: pd.DataFrame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False)
    digest = sha256_bytes(temporary.read_bytes())
    os.replace(temporary, path)
    return digest


def read_manifest(path: Path) -> dict:
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "frozen": False, "partitions": [], "instruments": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: dict) -> str:
    if manifest.get("frozen") and path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current.get("frozen") and canonical_json(current) != canonical_json(manifest):
            raise FrozenSnapshotError("frozen snapshot manifest cannot change")
    text = canonical_json(manifest)
    atomic_write_text(path, text)
    return sha256_text(text)


def freeze_manifest(path: Path) -> dict:
    manifest = read_manifest(path)
    manifest["frozen"] = True
    text = canonical_json(manifest)
    atomic_write_text(path, text)
    return manifest


def assert_unfrozen(manifest: dict) -> None:
    if manifest.get("frozen"):
        raise FrozenSnapshotError("refusing to write a frozen snapshot")


def partition_path(root: Path, instrument: str, granularity: str, open_time) -> Path:
    stamp = open_time
    return root / instrument / granularity / f"{stamp.year:04d}" / f"{stamp.month:02d}" / "candles.parquet"


def upsert_partition(root: Path, manifest: dict, frame: pd.DataFrame) -> dict:
    assert_unfrozen(manifest)
    if frame.empty:
        return manifest
    frame = frame.copy()
    frame["open_time_utc"] = pd.to_datetime(frame["open_time_utc"], utc=True)
    frame["_year"] = frame["open_time_utc"].dt.year
    frame["_month"] = frame["open_time_utc"].dt.month
    for (instrument, granularity, year, month), group in frame.groupby(
        ["instrument", "granularity", "_year", "_month"],
        sort=True,
    ):
        group = group.drop(columns=["_year", "_month"])
        path = root / instrument / granularity / f"{int(year):04d}" / f"{int(month):02d}" / "candles.parquet"
        if path.exists():
            existing = pd.read_parquet(path)
            group = pd.concat([existing, group], ignore_index=True)
            group["open_time_utc"] = pd.to_datetime(group["open_time_utc"], utc=True)
            group = group.drop_duplicates(["instrument", "granularity", "open_time_utc"], keep="last")
            group = group.sort_values("open_time_utc")
        digest = write_parquet(path, group)
        relative = str(path.relative_to(root)).replace("\\", "/")
        partitions = [item for item in manifest["partitions"] if item["path"] != relative]
        partitions.append(
            {
                "path": relative,
                "sha256": digest,
                "rows": int(len(group)),
                "instrument": instrument,
                "granularity": granularity,
                "start": group["open_time_utc"].iloc[0].isoformat(),
                "end": group["open_time_utc"].iloc[-1].isoformat(),
            }
        )
        manifest["partitions"] = partitions
        slot = manifest["instruments"].setdefault(instrument, {}).setdefault(granularity, {})
        slot["last_open"] = group["open_time_utc"].iloc[-1].isoformat()
        slot["rows"] = int(sum(item["rows"] for item in partitions if item["instrument"] == instrument and item["granularity"] == granularity))
    return manifest


def verify_partition(root: Path, record: dict) -> bool:
    path = root / record["path"]
    if not path.exists():
        return False
    return sha256_bytes(path.read_bytes()) == record["sha256"]
