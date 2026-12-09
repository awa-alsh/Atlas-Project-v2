"""Pack the code Colab needs into one zip (spec V2.0.18).

    .\\.venv\\Scripts\\python.exe scripts\\pack_colab.py

It writes `dist/atlas_colab_code.zip`. Upload that one file to `MyDrive/atlas/`
on Google Drive, beside `atlas_colab_data.zip`, and run the notebook. The
notebook unpacks it on Colab's own disk each time it starts, so Colab always
runs the code that was packed and never an older copy left on Drive.

What goes in, and nothing else:

- the `atlas` package (Python files only);
- `requirements/`, for the boosters Colab does not ship;
- `notebooks/colab_launcher.ipynb`;
- `docs/milestones/foundation_result.json`, without which `atlas research` refuses to start;
- `data/financing/rebuilt/financing_schedule.csv`, so that a training run can show what each relationship costs;
- `VERSION.txt`: when it was packed and under which spec and evaluator version.

No candles, no `.env`, no credential, nothing from `research/`. Pack it again
after any change to the code or the spec version.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

FOLDERS = (("atlas", "**/*.py"), ("requirements", "*.txt"), ("notebooks", "colab_launcher.ipynb"))
FILES = ("docs/milestones/foundation_result.json", "data/financing/rebuilt/financing_schedule.csv")
DEFAULT_OUT = Path("dist") / "atlas_colab_code.zip"


def packed_names(root: Path) -> list:
    """Paths relative to `root`, forward slashes, of everything that goes into the zip."""
    root = Path(root)
    names = []
    for folder, pattern in FOLDERS:
        for path in sorted((root / folder).glob(pattern)):
            if path.is_file() and "__pycache__" not in path.parts:
                names.append(path.relative_to(root).as_posix())
    missing = [name for name in FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"cannot pack without {', '.join(missing)}")
    names += list(FILES)
    for name in names:
        low = name.lower()
        if low.startswith(("research/", "data/snapshot")) or "/.env" in "/" + low or low.endswith((".sqlite", ".parquet", ".zip")):
            raise ValueError(f"{name} must not leave this computer")
    return names


def _version(root: Path) -> dict:
    path = Path(root) / "atlas" / "atlas_core" / "version.py"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    found = {name: (re.search(rf'{name}\s*=\s*"([^"]+)"', text) or [None, "unknown"])[1] for name in ("SPEC_VERSION", "EVALUATOR_VERSION")}
    return {"spec": found["SPEC_VERSION"], "evaluator": found["EVALUATOR_VERSION"]}


def pack(root: Path, out: Path) -> dict:
    root, out = Path(root).resolve(), Path(out)
    names = packed_names(root)
    digest = hashlib.sha256()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as zipped:
        for name in names:
            payload = (root / name).read_bytes()
            digest.update(name.encode("utf-8") + b"\n" + payload.replace(b"\r\n", b"\n"))
            zipped.writestr(name, payload)
        version = _version(root)
        stamp = datetime.now(timezone.utc).isoformat()[:19]
        zipped.writestr("VERSION.txt", f"Atlas code for Colab\npacked {stamp} UTC\nspec {version['spec']}, evaluator {version['evaluator']}\n{len(names)} files, hash {digest.hexdigest()[:16]}\n")
    os.replace(temporary, out)
    return {"out": str(out), "files": len(names) + 1, "bytes": out.stat().st_size, "spec": version["spec"], "hash": digest.hexdigest()[:16]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack the code Colab needs into one zip.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    info = pack(Path(__file__).resolve().parents[1], args.out)
    print(f"{info['out']}: {info['files']} files, {info['bytes'] / 1e6:.1f} MB, spec {info['spec']}, hash {info['hash']}")
    print("Upload it to MyDrive/atlas/ on Google Drive, replacing the old one, then run notebooks/colab_launcher.ipynb in Colab.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
