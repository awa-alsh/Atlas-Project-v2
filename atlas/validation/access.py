"""One-shot validation and holdout receipts."""

from __future__ import annotations

import json
from pathlib import Path

from atlas.hashing import canonical_json, sha256_text


class AlreadyConsumed(RuntimeError):
    pass


def consume_once(receipt: Path, payload: dict) -> dict:
    receipt = Path(receipt)
    if receipt.exists():
        raise AlreadyConsumed("this evaluation was already consumed; refusing to iterate")
    body = dict(payload)
    body["receipt_hash"] = sha256_text(canonical_json(payload))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(body, sort_keys=True), encoding="utf-8")
    return body
