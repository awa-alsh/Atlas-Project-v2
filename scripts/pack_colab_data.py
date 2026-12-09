"""Pack the candles a Colab training run reads into one small zip (spec V2.0.19).

    .\\.venv\\Scripts\\python.exe scripts\\pack_colab_data.py

It writes `dist/atlas_colab_data.zip`. Upload it to `MyDrive/atlas/` on Google
Drive. The notebook copies it to Colab's own disk and unpacks it straight into
the cache the training run reads.

What goes in: the H1, H4 and daily bars of EUR_USD, GBP_USD and EUR_GBP and the
M5 bars of EUR_USD, every year up to 2023 that the discovery loader lists, which
is what `atlas research learn` reads with its default plan. The monthly files of
a year are joined into one file, so the zip has about two hundred files instead
of thousands. Nothing from 2024 on, no M1, no other timeframe.

Before the zip is renamed into place the script reads every packed series back
through the discovery loader and refuses to finish unless the candles are
exactly the ones read from the original files.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.local_research.discovery import discovery_files, read_candle_files  # noqa: E402

PAIRS = ("EUR_USD", "GBP_USD", "EUR_GBP")
SERIES = tuple((pair, timeframe) for pair in PAIRS for timeframe in ("H1", "H4", "D")) + (("EUR_USD", "M5"),)
DEFAULT_SOURCE = Path("data") / "snapshot" / "parquet"
DEFAULT_OUT = Path("dist") / "atlas_colab_data.zip"


def year_files(parquet_root: Path, instrument: str, timeframe: str) -> dict:
    """The discovery loader's files of a series, grouped by year folder."""
    base = Path(parquet_root) / instrument / timeframe
    years: dict = {}
    for path in discovery_files(parquet_root, instrument, timeframe):
        years.setdefault(int(path.relative_to(base).parts[0]), []).append(path)
    return years


def joined(files) -> bytes:
    table = pa.concat_tables([pq.read_table(path) for path in files], promote_options="default")
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="zstd")
    return buffer.getvalue()


def entry_name(instrument: str, timeframe: str, year: int) -> str:
    name = f"parquet/{instrument}/{timeframe}/{year}/candles.parquet"
    if year >= 2024 or timeframe == "M1":
        raise ValueError(f"{name} must not leave this computer")
    return name


def check(source: Path, archive: Path, series=SERIES) -> None:
    """Every packed series reads back through the discovery loader as the original files do."""
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(folder)
        packed = Path(folder) / "parquet"
        for instrument, timeframe in series:
            original = read_candle_files(discovery_files(source, instrument, timeframe))
            copy = read_candle_files(discovery_files(packed, instrument, timeframe))
            if not original.equals(copy):
                raise ValueError(f"{instrument} {timeframe} does not read back as the original candles")


def pack(source: Path, out: Path, series=SERIES, say=print) -> dict:
    source, out = Path(source), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    digest = hashlib.sha256()
    names = []
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as zipped:
        for instrument, timeframe in series:
            years = year_files(source, instrument, timeframe)
            for year in sorted(years):
                name = entry_name(instrument, timeframe, year)
                payload = joined(years[year])
                digest.update(name.encode("utf-8") + b"\n" + payload)
                zipped.writestr(name, payload)
                names.append(name)
            say(f"{instrument} {timeframe}: {len(years)} years from {sum(map(len, years.values()))} files")
        stamp = datetime.now(timezone.utc).isoformat()[:19]
        zipped.writestr("DATA.txt", f"Atlas candles for Colab\npacked {stamp} UTC\n{len(names)} files, hash {digest.hexdigest()[:16]}\n"
                        + "".join(f"{instrument} {timeframe}\n" for instrument, timeframe in series))
    try:
        check(source, temporary, series)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, out)
    return {"out": str(out), "files": len(names), "bytes": out.stat().st_size, "hash": digest.hexdigest()[:16]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack the candles a Colab training run reads into one zip.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    info = pack(args.source, args.out)
    print(f"{info['out']}: {info['files']} files, {info['bytes'] / 1e6:.1f} MB, hash {info['hash']}; read back and matched")
    print("Upload it to MyDrive/atlas/ on Google Drive. atlas_colab_snapshot.zip is no longer needed there.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
