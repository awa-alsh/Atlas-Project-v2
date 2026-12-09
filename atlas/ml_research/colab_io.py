"""Colab file transfer. The notebook calls these functions and does not reimplement them."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from atlas.hashing import sha256_bytes, sha256_text

RESEARCH_INSTRUMENTS = ("EUR_USD", "GBP_USD", "EUR_GBP")
RESEARCH_GRANULARITIES = ("M5", "M15", "M30", "H1", "H4", "D", "W")


def discovery_year(path: Path) -> bool:
    for part in path.parts:
        if len(part) == 4 and part.isdigit() and int(part) >= 2024:
            return False
    return True


def iter_discovery_sources(parquet_root: Path):
    root = Path(parquet_root)
    for instrument in RESEARCH_INSTRUMENTS:
        for granularity in RESEARCH_GRANULARITIES:
            base = root / instrument / granularity
            if not base.exists():
                continue
            for file in base.rglob("*.parquet"):
                if discovery_year(file) and "M1" not in file.parts:
                    yield file


def cache_manifest(files: list[Path], root: Path) -> str:
    lines = [f"{path.relative_to(root).as_posix()}:{path.stat().st_size}" for path in files]
    return sha256_text("\n".join(sorted(lines)))


def prepare_discovery_cache(source_parquet: Path, dest_root: Path) -> dict:
    """Copy only pre-2024 M5-and-higher candles onto local disk. M1 and later years stay behind."""
    source_parquet = Path(source_parquet)
    dest_parquet = Path(dest_root) / "parquet"
    copied = []
    seen = 0
    for source in iter_discovery_sources(source_parquet):
        seen += 1
        if seen == 1 or seen % 500 == 0:
            print(f"cache {seen} {source.name}", flush=True)
        relative = source.relative_to(source_parquet)
        target = dest_parquet / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            shutil.copy2(source, target)
        copied.append(target)
    if not copied:
        raise FileNotFoundError(f"no pre-2024 M5-or-higher candles under {source_parquet}")
    digest = cache_manifest(copied, dest_parquet)
    (Path(dest_root) / "discovery_hash.txt").write_text(digest + "\n", encoding="utf-8")
    return {"files": len(copied), "hash": digest, "dest": str(dest_parquet)}


def verify_hash(dest_root: Path, expected: str | None = None) -> str:
    dest_root = Path(dest_root)
    files = [path for path in (dest_root / "parquet").rglob("*.parquet") if discovery_year(path)]
    digest = cache_manifest(files, dest_root / "parquet")
    recorded = (dest_root / "discovery_hash.txt").read_text(encoding="utf-8").strip()
    if digest != recorded:
        raise ValueError("discovery cache hash does not match the files on disk")
    if expected is not None and expected.strip() != digest:
        raise ValueError("discovery cache hash does not match the Drive record")
    return digest


def publish_tree(source: Path, dest: Path) -> dict:
    """Copy results to Drive with a checksum beside each file. A crash leaves a .tmp, not a half file."""
    source = Path(source)
    dest = Path(dest)
    count = 0
    for file in sorted(path for path in source.rglob("*") if path.is_file()):
        relative = file.relative_to(source)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = file.read_bytes()
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, target)
        target.with_name(target.name + ".sha256").write_text(sha256_bytes(payload) + "\n", encoding="utf-8")
        count += 1
    return {"files": count, "dest": str(dest)}


def copy_with_progress(source: Path, dest: Path, *, chunk_mb: int = 8, every_seconds: float = 1.0, report=None) -> dict:
    """Copy one file in chunks and report progress while it runs.

    Reading a large zip from the Drive mount can take minutes. The copy is done
    here, in the notebook's own process, so a line is printed for the first
    chunk, then about once a second, then at the end. The file is written to a
    temporary name and renamed only when every byte has arrived.
    """
    import time

    source = Path(source)
    dest = Path(dest)
    say = report if report is not None else (lambda line: print(line, flush=True))
    total = source.stat().st_size
    say(f"copy starting: {source.name} is {total / 1e6:.1f} MB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + ".part")
    chunk = max(1, int(chunk_mb)) * 1024 * 1024
    done = 0
    started = time.monotonic()
    last = None
    with open(source, "rb") as reader, open(temporary, "wb") as writer:
        while True:
            block = reader.read(chunk)
            if not block:
                break
            writer.write(block)
            done += len(block)
            now = time.monotonic()
            if last is None or now - last >= every_seconds or done == total:
                last = now
                elapsed = max(now - started, 1e-9)
                share = 100.0 if total == 0 else 100.0 * done / total
                say(f"copy {done / 1e6:.1f} / {total / 1e6:.1f} MB ({share:.0f}%) at {done / 1e6 / elapsed:.1f} MB/s")
    if done != total:
        temporary.unlink(missing_ok=True)
        raise IOError(f"copied {done} of {total} bytes from {source}")
    os.replace(temporary, dest)
    say(f"copy finished in {time.monotonic() - started:.0f} s")
    return {"bytes": done, "dest": str(dest)}


def unzip_with_progress(archive: Path, dest: Path, *, every: int = 200, report=None) -> dict:
    """Extract a zip and report the file count as it goes. Paths that leave `dest` are refused."""
    import zipfile

    say = report if report is not None else (lambda line: print(line, flush=True))
    dest = Path(dest)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zipped:
        names = [name for name in zipped.namelist() if not name.endswith("/")]
        total = len(names)
        say(f"unzip starting: {total} files")
        for index, name in enumerate(names, start=1):
            target = (dest / name).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"zip entry leaves the destination: {name}")
            zipped.extract(name, dest)
            if index == 1 or index % every == 0 or index == total:
                say(f"unzip {index}/{total}")
    return {"files": total, "dest": str(dest)}


# Packages the Colab image ships with and that its GPU stack is built against.
# The launcher must leave them exactly as they are.
PROTECTED_PACKAGES = ("torch", "pandas", "numba", "pyarrow", "numpy")


def protected_versions() -> dict:
    from importlib import metadata

    found = {}
    for name in PROTECTED_PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def write_constraints(path: Path, versions: dict | None = None) -> Path:
    """Pin every protected package to the version already installed."""
    versions = versions if versions is not None else protected_versions()
    lines = [f"{name}=={version}" for name, version in sorted(versions.items()) if version]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def forbidden_requirements(requirements: Path) -> list[str]:
    """Names in a requirements file that would install a protected package."""
    import re

    bad = []
    for raw in Path(requirements).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name = re.split(r"[\s<>=!~\[;@]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
        if name in PROTECTED_PACKAGES:
            bad.append(name)
    return bad


def install_requirements(requirements: Path = Path("requirements/colab.txt"), constraints: Path = Path("/content/atlas_constraints.txt"), runner=None) -> dict:
    """Install the boosters without touching Torch, pandas, numba, pyarrow or numpy.

    The installed versions of the protected packages are written to a pip
    constraints file first, so pip fails instead of replacing one. They are read
    again afterwards and any change raises.
    """
    import subprocess
    import sys

    bad = forbidden_requirements(requirements)
    if bad:
        raise ValueError(f"{requirements} must not list {', '.join(bad)}; Colab's own build stays in place")
    before = protected_versions()
    write_constraints(constraints, before)
    command = [sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements), "-c", str(constraints)]
    run = runner if runner is not None else (lambda cmd: subprocess.run(cmd, check=True))
    run(command)
    after = protected_versions()
    if after != before:
        changed = {name: (before[name], after[name]) for name in before if before[name] != after[name]}
        raise RuntimeError(f"a protected package changed during install: {changed}")
    return {"protected": before, "command": command}


def gpu_status() -> dict:
    try:
        import torch
    except Exception as exc:
        return {"torch": False, "cuda": False, "reason": exc.__class__.__name__}
    return {"torch": True, "cuda": bool(torch.cuda.is_available()), "version": torch.__version__}
