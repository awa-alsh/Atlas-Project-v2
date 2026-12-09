"""Download orchestration. One instrument failing does not roll back the others."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from atlas.data.oanda import iter_candle_pages
from atlas.data.store import assert_unfrozen, atomic_write_bytes, read_manifest, upsert_partition, write_manifest
from atlas.data.validate import parse_candle_page, validate_frame
from atlas.hashing import sha256_bytes
from atlas.atlas_core.timealign import ensure_utc, parse_oanda_time


def compare_sample(stored_row: dict, api_candle: dict) -> list[str]:
    mismatches = []
    if parse_oanda_time(api_candle["time"]) != ensure_utc(stored_row["open_time_utc"]):
        mismatches.append("open_time")
    for side in ("bid", "ask", "mid"):
        block = api_candle.get(side) or {}
        for field in ("o", "h", "l", "c"):
            left = str(stored_row.get(f"{side}_{field}"))
            right = str(block.get(field))
            if left != right:
                mismatches.append(f"{side}_{field}")
    return mismatches


def download_instruments(
    client,
    root: Path,
    instruments: list[str],
    granularities: list[str],
    start,
    end,
    *,
    page_limit: int = 5000,
    max_pages: int | None = None,
) -> dict:
    root = Path(root)
    manifest = read_manifest(root / "manifest.json")
    assert_unfrozen(manifest)
    errors = {}
    for instrument in instruments:
        for granularity in granularities:
            key = f"{instrument}:{granularity}"
            try:
                manifest = _one(
                    client, root, manifest, instrument, granularity, start, end, page_limit, max_pages
                )
            except Exception as exc:
                errors[key] = f"{exc.__class__.__name__}: {exc}"
                print(f"ERROR {key} {errors[key]}", flush=True)
            write_manifest(root / "manifest.json", manifest)
    write_manifest(root / "manifest.json", manifest)
    return {"errors": errors, "manifest": manifest}


def _one(client, root, manifest, instrument, granularity, start, end, page_limit, max_pages):
    slot = manifest.get("instruments", {}).get(instrument, {}).get(granularity, {})
    cursor = start
    include_first = True
    if slot.get("last_open"):
        cursor = parse_oanda_time(slot["last_open"]) if isinstance(slot["last_open"], str) and slot["last_open"].endswith("Z") else ensure_utc(pd.Timestamp(slot["last_open"]).to_pydatetime())
        include_first = False
    pages = iter_candle_pages(
        client, instrument, granularity, cursor, end, page_limit=page_limit
    )
    # Resume drops the boundary candle. The generator's first page includes it,
    # so filter here when resuming.
    count = 0
    for page in pages:
        if max_pages is not None and count >= max_pages:
            break
        candles = page["candles"]
        if not include_first:
            candles = [c for c in candles if parse_oanda_time(c["time"]) > cursor]
            include_first = True
        if not candles:
            count += 1
            continue
        body = json.dumps({"instrument": instrument, "granularity": granularity, "candles": candles}, separators=(",", ":")).encode()
        raw_path = root / "raw" / instrument / granularity / f"{page['from'].strftime('%Y%m%dT%H%M%S')}.json"
        for attempt in range(6):
            try:
                atomic_write_bytes(raw_path, body)
                meta = {"sha256": sha256_bytes(body), "request": page["request"], "rows": len(candles)}
                atomic_write_bytes(raw_path.with_suffix(".meta.json"), json.dumps(meta).encode())
                parsed = parse_candle_page({"instrument": instrument, "granularity": granularity, "candles": candles})
                clean, bad, _report = validate_frame(parsed)
                if not clean.empty:
                    clean = clean[clean["complete"]].reset_index(drop=True) if "complete" in clean else clean
                manifest = upsert_partition(root / "parquet", manifest, clean)
                if not bad.empty:
                    qpath = root / "quarantine" / instrument / granularity / raw_path.name
                    qpath.parent.mkdir(parents=True, exist_ok=True)
                    bad.to_parquet(qpath.with_suffix(".parquet"), index=False)
                write_manifest(root / "manifest.json", manifest)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                print(f"{instrument} {granularity} file lock, retry {attempt + 1}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        count += 1
        print(
            f"{instrument} {granularity} page {count} candles {len(clean)} quarantined {len(bad)} through {page['last'].isoformat()}",
            flush=True,
        )
    return manifest
