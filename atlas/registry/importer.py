"""Artifact import. Checksums must match. Prior artifacts are not overwritten."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from atlas.hashing import sha256_bytes


class ArtifactError(ValueError):
    pass


def resolve_under(root: Path, relative: str) -> Path:
    root = Path(root).resolve()
    if Path(relative).is_absolute():
        raise ArtifactError("absolute path rejected")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ArtifactError("path traversal rejected") from exc
    return candidate


def import_artifact(source: Path, registry: Path) -> Path:
    source = Path(source).resolve()
    registry = Path(registry).resolve()
    if not str(source).startswith(str(source.anchor)) or ".." in source.parts:
        raise ArtifactError("path traversal rejected")
    try:
        source.relative_to(source.anchor)
    except ValueError as exc:
        raise ArtifactError("path traversal rejected") from exc
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.1":
        raise ArtifactError("schema mismatch")
    if manifest.get("execution_instrument") not in (None, "EUR_USD"):
        raise ArtifactError("only EUR_USD execution artifacts are accepted")
    for name, digest in manifest.get("files", {}).items():
        target = (source / name).resolve()
        if not str(target).startswith(str(source)):
            raise ArtifactError("path traversal rejected")
        if sha256_bytes(target.read_bytes()) != digest:
            raise ArtifactError(f"checksum mismatch for {name}")
    destination = registry / manifest["strategy_id"]
    if destination.exists():
        raise ArtifactError("duplicate strategy id; refusing to overwrite")
    shutil.copytree(source, destination)
    return destination
